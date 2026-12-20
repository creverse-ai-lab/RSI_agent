"""Asynchronous Azure Responses calls with a shared request and concurrency budget."""
import asyncio
import hashlib
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from contextvars import ContextVar
from pathlib import Path

from .reliability import semantic_spec
from .usage import cost_bounds, list_cost, meter, reasoning_count, token_counts

MODEL = "gpt-6.1-sol"
PROMPT_DIR = Path(__file__).parent / "prompts"
# Every role request starts with this line. A cached request marks its end, so the two request shapes share it.
INPUT_LEAD = "Return one JSON object.\n"
ROLES = frozenset(["TASK", "CONTROL", "R9_reference", "DIAGNOSTIC_JUDGE", "PLAN_REVIEW", "STEP_REWARD", "META", "IMPORT", "AXIS_REVIEW", "WEIGHTS", "POLICY"] + [f"R{i}" for i in range(1, 11)])


# A run parameter decides whether the roles that plan and write pipeline prompts receive this one sentence.
PROMPT_FORMS = ("free", "preserve")
PROMPT_FORM_ROLES = ("R6", "R7")
PRESERVE_PROMPT_FORM = ("Keep the form of every existing prompt as intact as possible: preserve its wording, order, "
                        "structure and formatting, and change only the smallest span of text that the repair requires.")
# A run parameter that locks the pipeline's design. The code enforces it; this sentence keeps the roles from
# spending requests on changes the code would reject.
PIPELINE_FORMS = ("free", "preserve")
PRESERVE_PIPELINE_FORM = ("The pipeline structure is locked: do not add, remove, reorder or rewire steps, and do not change "
                          "a step's op, sources, when, each, samples or revise_on_rejection. Repair only inside existing steps, by changing a "
                          "step's arg or examples. Do not choose the restructure route.")


# v2 sends an audit each repeated value once. The marker appears only where a field equals another field exactly.
R8_REFERENCES = ('Inside experiment and step_context, {"same_as": "<path>"} stands for the value stored at that path of this '
                 "payload. The two values are identical, so read the value there.")


def _text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def without_repeats(payload):
    """Return an R8 payload whose exact repeats point to the copy that is kept. The input is not changed."""
    def shared(row, key, kept, path):
        marker = {"same_as": path}
        same = key in row and _text(row[key]) == _text(kept) and len(_text(kept)) > len(_text(marker))
        return {**row, key: marker} if same else row

    # Calibration cases may leave out any of these fields.
    if "experiment" in payload:
        experiment, contract = payload["experiment"], payload.get("intervention", {})
        for key in contract:
            experiment = shared(experiment, key, contract[key], f"intervention.{key}")
        for item in payload.get("checklist", []):
            if "repair_plan" in item:
                experiment = shared(experiment, "reviewed_plan", item["repair_plan"],
                                    f"checklist[id={item['id']}].repair_plan")
        payload = {**payload, "experiment": experiment}
    if "step_context" in payload and "baseline_pipeline" in payload:
        payload = {**payload, "step_context": shared(payload["step_context"], "step_before_pipeline",
                                                     payload["baseline_pipeline"], "baseline_pipeline")}
    return payload


# The optimizer's own editable layer: notes adopted by the outer loop (rsi.meta) after a measured comparison.
# Only the roles that diagnose, judge feasibility, route and design take notes; graders and audits never do.
STRATEGY_ROLES = ("R3", "R5", "R6", "R7")
STRATEGY_FILE = PROMPT_DIR.parent / "strategy.json"
MAX_NOTES_PER_ROLE = 3
MAX_NOTE_CHARS = 400
STRATEGY_HEADER = ("Strategy notes adopted after measured comparisons on earlier optimization runs. Apply each one where "
                   "its condition holds; every instruction above takes precedence when they conflict.")


def check_strategy(data):
    if (not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] < 0
            or not isinstance(data.get("notes"), dict) or set(data["notes"]) - set(STRATEGY_ROLES)):
        raise ValueError(f"strategy needs a version and notes for roles among: {', '.join(STRATEGY_ROLES)}")
    seen = set()
    for rows in data["notes"].values():
        if not isinstance(rows, list) or len(rows) > MAX_NOTES_PER_ROLE:
            raise ValueError(f"a role takes at most {MAX_NOTES_PER_ROLE} strategy notes")
        for row in rows:
            text = row.get("text") if isinstance(row, dict) else None
            if (not isinstance(text, str) or not text.strip() or len(text) > MAX_NOTE_CHARS or "\n" in text
                    or not isinstance(row.get("id"), str) or row["id"] in seen):
                raise ValueError(f"a strategy note needs a unique id and one line of at most {MAX_NOTE_CHARS} characters")
            seen.add(row["id"])
    return data


def load_strategy(path=None):
    path = STRATEGY_FILE if path is None else Path(path)
    if not path.is_file():
        return {"version": 0, "notes": {}}
    return check_strategy(json.loads(path.read_text(encoding="utf-8")))


class BudgetExceeded(RuntimeError):
    """No attempted requests remain in this run."""


request_reserve = ContextVar("request_reserve", default=0)


class RoleResult(dict):
    """Only the JSON content is iterable/serializable; metadata stays out of prompts."""

    def __init__(self, content, usage, attempts):
        super().__init__(content)
        self.usage = {
            "calls": attempts,
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        }


def _config(env_file):
    config = {name: os.getenv(name, "") for name in
              ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY")}
    path = Path(env_file) if env_file is not None else Path(__file__).resolve().parents[1] / ".env"
    if env_file is not None or path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.strip().removeprefix("export ").partition("=")
            key = key.strip()
            if sep and key in config and not config[key]:
                config[key] = value.strip().strip(chr(34) + chr(39))
    if not all(config.values()):
        raise ValueError("AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY are required")
    url = urllib.parse.urlsplit(config["AZURE_OPENAI_ENDPOINT"])
    path = url.path.rstrip("/")
    if (url.scheme != "https" or not url.hostname or url.username is not None or url.query
            or url.fragment or (path not in {"", "/openai/v1", "/openai/v1/responses"}
                                and not path.startswith("/api/projects/"))):
        raise ValueError("Invalid Azure resource or Foundry HTTPS endpoint")
    return f"https://{url.netloc}/openai/v1/responses", config["AZURE_OPENAI_API_KEY"]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _post(endpoint, key, payload, timeout):
    req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json", "api-key": key})
    with urllib.request.build_opener(_NoRedirect).open(req, timeout=timeout) as response:
        return json.load(response)


def _error_body(err):
    try:
        body = json.loads(err.read(16384))
    except (ValueError, OSError, AttributeError):
        return {}
    return body if isinstance(body, dict) else {}


def _http_message(err, secret, body):
    """Expose bounded Azure diagnostics; omit URLs, credentials and arbitrary body text."""
    details = []
    error = body.get("error")
    for field in ("code", "param", "message"):
        value = error.get(field) if isinstance(error, dict) else None
        if isinstance(value, str) and value:
            value = re.sub(r"https?://\S+", "[url]", value.replace(secret, "[redacted]"), flags=re.IGNORECASE)
            value = re.sub(r"(?i)(bearer|api[-_ ]?key|token|secret)\s*[:=]\s*\S+",
                           r"\1=[redacted]", value)
            details.append(f"{field}={' '.join(value.split())[:240]}")
    return " ".join([f"Azure HTTP {err.code}", *details])


class IncompleteResponse(RuntimeError, ValueError):
    """No usable reply arrived. Callers that tell a failed request from a rejected reply see a RuntimeError, as
    for a failed request; callers that ask once more after an unusable reply still see a ValueError."""


def _content(body, model):
    try:
        returned = body.get("model", "")
        if returned != model and not returned.startswith(model + "-"):
            raise IncompleteResponse("Azure returned an unexpected model")
        if body.get("status") != "completed":
            raise IncompleteResponse("Azure response did not complete")
        chunks = [part for message in body.get("output", []) if message.get("type") == "message"
                  for part in message.get("content", [])]
        if any(part.get("type") == "refusal" for part in chunks):
            raise IncompleteResponse("Azure did not return role content")
        raw = "".join(part["text"] for part in chunks if part.get("type") == "output_text")
    except (AttributeError, TypeError, KeyError):
        raise IncompleteResponse("Azure returned a malformed response") from None
    try:
        result = json.loads(raw)
    except ValueError:
        raise IncompleteResponse("Azure role output is not valid JSON") from None
    if not isinstance(result, dict):
        raise IncompleteResponse("Azure role output must be a JSON object")
    return result


def call_parameters(values, default_model):
    if not isinstance(values, dict) or values.keys() - {"model", "reasoning_effort", "max_output_tokens"}:
        raise ValueError("Expected model, reasoning_effort and/or max_output_tokens")
    model = values.get("model", default_model)
    effort = values.get("reasoning_effort", "low")
    limit = values.get("max_output_tokens", 6000)
    if not isinstance(model, str) or not model.strip() or model != model.strip():
        raise ValueError("Expected a nonempty Azure deployment name")
    if effort not in ("none", "minimal", "low", "medium", "high", "xhigh"):
        raise ValueError("Invalid reasoning_effort")
    if type(limit) is not int or limit <= 0:
        raise ValueError("max_output_tokens must be a positive integer")
    return {"model": model, "reasoning_effort": effort, "max_output_tokens": limit}


def step_parameters(values):
    if not isinstance(values, dict) or set(values) != {"model", "reasoning_effort", "max_output_tokens"}:
        raise ValueError("LLM step parameters require model, reasoning_effort and max_output_tokens")
    return call_parameters(values, None)


class AzureModel:
    def __init__(self, *, env_file=None, concurrency=4, max_calls=1000, model=MODEL, timeout=180,
                 on_attempt=None, on_usage=None, role_parameters=None, on_metered_usage=None,
                 on_profile_attempt=None, model_tariffs=None, prompt_form="free", strategy=None,
                 pipeline_form="free", v2_planning=False):
        if type(concurrency) is not int or concurrency < 1:
            raise ValueError("concurrency must be a positive integer")
        if type(max_calls) is not int or max_calls < 0:
            raise ValueError("max_calls must be a nonnegative integer")
        self._endpoint, self._key = _config(env_file)
        self.model = model
        self.default_parameters = call_parameters({}, model)
        self.role_parameters = {}
        if role_parameters is not None:
            if not isinstance(role_parameters, dict) or role_parameters.keys() - ROLES:
                raise ValueError("Unknown RSI role in parameter profile")
            self.role_parameters = {role: call_parameters(values, model) for role, values in role_parameters.items()}
        self.max_calls = max_calls
        self.timeout = timeout
        self.on_profile_attempt = on_profile_attempt
        self.model_tariffs = model_tariffs or {}
        self.on_attempt = on_attempt
        self.on_usage = on_usage
        self.on_metered_usage = on_metered_usage
        self._slots = asyncio.Semaphore(concurrency)
        self._attempts = Counter()
        self._priced = []  # One row per measured request, with the rates of its model.
        self._input_tokens = self._output_tokens = self._cached_input_tokens = self._cache_write_tokens = 0
        self._attempts_with_usage = self._attempts_with_cache_breakdown = self._attempts_with_cache_writes = 0
        self._elapsed = 0.0
        # Freeze role prompts at run start so parallel calls share the same versions.
        self.prompts = {role: (PROMPT_DIR / f"{role}.md").read_text(encoding="utf-8")
                        for role in sorted(ROLES)}
        self.joint_instructions = {role: (PROMPT_DIR / f"JOINT_{role}.md").read_text(encoding="utf-8")
                                   for role in ("R8", "PLAN_REVIEW")}
        # v2 states the format of a repair plan more exactly; v1 requests keep their instructions.
        self.planning_instructions = (PROMPT_DIR / "V2_R6.md").read_text(encoding="utf-8") if v2_planning else None
        self.transfer_instructions = (PROMPT_DIR / "POLICY_TRANSFER.md").read_text(encoding="utf-8")
        self.strategy = load_strategy() if strategy is None else check_strategy(strategy)
        for role, rows in self.strategy["notes"].items():
            if rows:
                notes = "\n".join("- " + row["text"].strip() for row in rows)
                self.prompts[role] = self.prompts[role].rstrip("\n") + "\n\n" + STRATEGY_HEADER + "\n" + notes + "\n"
        self._shared_prompts = self.prompts
        self.prompt_form, self.pipeline_form = prompt_form, pipeline_form
        self.prompts = self._form_prompts(prompt_form, pipeline_form)

    def _form_prompts(self, prompt_form, pipeline_form):
        """The role prompts for a project with these two settings."""
        prompts = dict(self._shared_prompts)
        for name, form, forms, sentence in (("prompt_form", prompt_form, PROMPT_FORMS, PRESERVE_PROMPT_FORM),
                                            ("pipeline_form", pipeline_form, PIPELINE_FORMS, PRESERVE_PIPELINE_FORM)):
            if form not in forms:
                raise ValueError(f"{name} must be one of: {', '.join(forms)}")
            if form == "preserve":
                for role in PROMPT_FORM_ROLES:
                    prompts[role] = prompts[role].rstrip("\n") + "\n\n" + sentence + "\n"
        return prompts

    def role_search_identity(self):
        """Everything that decides what a role search sends and how it is priced. The endpoint is hashed; the key is left out."""
        return {"prompts": self._shared_prompts, "prompt_form": self.prompt_form, "pipeline_form": self.pipeline_form,
                "joint_instructions": self.joint_instructions, "planning_instructions": self.planning_instructions,
                "transfer_instructions": self.transfer_instructions, "role_parameters": self.role_parameters,
                "default_parameters": self.default_parameters, "model_tariffs": self.model_tariffs,
                "endpoint": hashlib.sha256(self._endpoint.encode()).hexdigest()}

    @property
    def remaining(self):
        return self.max_calls - sum(self._attempts.values())

    @property
    def stats(self):
        unmeasured = sum(self._attempts.values()) - self._attempts_with_usage
        # Present only with tariffs; None when a request was not measured or its price is unknown. The measured cost
        # leaves the unmeasured requests out.
        cost = {"estimated_cost_range_usd": None if unmeasured else cost_bounds(self._priced, {}),
                "measured_cost_range_usd": cost_bounds(self._priced, {}, measured=True)} if self.model_tariffs else {}
        return {"attempts": sum(self._attempts.values()), "by_role": dict(self._attempts),
                "input_tokens": self._input_tokens, "output_tokens": self._output_tokens,
                "cached_input_tokens": self._cached_input_tokens, "cache_write_tokens": self._cache_write_tokens,
                "attempts_without_cache_write_breakdown": sum(self._attempts.values()) - self._attempts_with_cache_writes,
                "attempts_without_usage": unmeasured, **cost,
                "attempts_without_cache_breakdown": sum(self._attempts.values()) - self._attempts_with_cache_breakdown,
                "elapsed_seconds": round(self._elapsed, 4)}

    def _record_usage(self, ticket, usage, model):
        cache_minimum = 1024 if model.startswith("gpt-6-astra") else 1
        inputs, cached, writes, outputs = token_counts(usage, cache_minimum=cache_minimum)
        self._input_tokens += inputs or 0
        self._cached_input_tokens += cached or 0
        self._cache_write_tokens += writes or 0
        self._output_tokens += outputs or 0
        self._attempts_with_usage += inputs is not None and outputs is not None
        self._attempts_with_cache_breakdown += cached is not None
        self._attempts_with_cache_writes += writes is not None
        if self.on_metered_usage is not None:
            self.on_metered_usage(ticket, inputs, cached, writes, outputs, reasoning_count(usage))
        if self.on_usage is not None:
            self.on_usage(ticket, inputs, cached, writes, outputs)

        tariff = self.model_tariffs.get(model, {})
        row = meter(inputs, cached, writes, outputs, reasoning_count(usage),
                    threshold=tariff.get("long_context_above_input_tokens"))
        self._priced.append({**row, "rates": tariff.get("rates")})
        return row

    async def task_with_parameters(self, payload, parameters):
        return await self._call("TASK", payload, step_parameters(parameters))

    async def validation_call(self, role, payload, profile, *, forms=None):
        """One request with this profile. `forms` holds the (prompt, pipeline) form of a project other than the run's."""
        if role not in ROLES:
            raise ValueError("Unknown validation role")
        return await self._call(role, payload, step_parameters(profile), attempt_limit=1,
                                prompts=self._form_prompts(*forms) if forms else None)

    async def measure_role_profile(self, role, profile, payload):
        """One calibration observation against the production role prompt and shared ledger."""
        if role not in ROLES or role == "TASK":
            raise ValueError("Role calibration requires an RSI role")
        result = await self.validation_call(role, payload, profile)
        bounds = result.usage["estimated_cost_range_usd"]
        return result, {"cost_usd_upper": bounds["max"] if bounds is not None else None,
                        "cost_usd_list": result.usage["list_cost_usd"]}

    async def __call__(self, role, payload):
        if role not in ROLES:
            raise ValueError("Unknown RSI role")
        return await self._call(role, payload, self.role_parameters.get(role, self.default_parameters))

    async def _call(self, role, payload, params, *, attempt_limit=3, prompts=None):
        if isinstance(payload.get("spec"), dict):
            # Modes receive their own evidence explicitly; other prompts need only the grading contract.
            payload = {**payload, "spec": semantic_spec(payload["spec"])}
        instructions = (prompts or self.prompts)[role]
        if ((role == "R8" and "composition_scope" in payload)
                or (role == "PLAN_REVIEW" and any("composition_scope" in row for row in payload.get("items", ())))):
            instructions += "\n" + self.joint_instructions[role]
        if role == "POLICY" and "transfer" in payload:
            instructions += "\n" + self.transfer_instructions
        if self.planning_instructions and role == "R6" and payload.get("mode") in ("plan_confirmed_items", "replan_blocked_item"):
            instructions += "\n" + self.planning_instructions
            if payload["mode"] == "plan_confirmed_items" and payload.get("checklist"):
                plan = {"step": "<existing step id>", "action": "<specific action>",
                        "expected_behavior": "<observation>", "falsifier": "<counterexample>"}
                shape = {item["id"]: plan for item in payload["checklist"]}
                payload = {**payload, "required_response_shape": {"repair_plans": shape}}
        # The optimized pipeline must see the same text here as in production, so TASK requests keep their format.
        compact = self.planning_instructions is not None and role != "TASK"
        if compact and role == "R8":
            shorter = without_repeats(payload)
            if shorter != payload:
                payload, instructions = shorter, instructions + "\n" + R8_REFERENCES
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":") if compact else None)
        request = {
            "model": params["model"], "store": False, "reasoning": {"effort": params["reasoning_effort"]},
            "max_output_tokens": params["max_output_tokens"], "instructions": instructions,
            "input": INPUT_LEAD + text,
            "text": {"format": {"type": "json_object"}},
        }
        if role != "TASK" and "cache_write" in (self.model_tariffs.get(params["model"], {}).get("rates") or {}):
            # Only the instructions repeat, so only they are written to the cache. A model that bills cache writes
            # accepts these options; older models reject them, so their requests keep the plain shape.
            request["prompt_cache_options"] = {"mode": "explicit"}
            request["input"] = [{"role": "user", "content": [
                {"type": "input_text", "text": INPUT_LEAD, "prompt_cache_breakpoint": {"mode": "explicit"}},
                {"type": "input_text", "text": text}]}]
        return await self.request(role, request, attempt_limit=attempt_limit)

    async def request(self, role, request, *, attempt_limit=3):
        """Dispatch a prepared Responses request using this run's shared budget."""
        model = request["model"]
        ledger = []
        for attempt in range(1, attempt_limit + 1):
            async with self._slots:
                if self.remaining <= request_reserve.get():
                    raise BudgetExceeded("Azure request budget exhausted")
                ticket = None
                if self.on_profile_attempt is not None:
                    ticket = self.on_profile_attempt(role, {
                        "model": model, "reasoning_effort": request.get("reasoning", {}).get("effort"),
                        "max_output_tokens": request.get("max_output_tokens"),
                    })
                elif self.on_attempt is not None:
                    ticket = self.on_attempt(role)
                ledger.append(meter())
                self._attempts[role] += 1
                started = time.monotonic()
                try:
                    body = await asyncio.to_thread(_post, self._endpoint, self._key,
                                                   request, self.timeout)
                except urllib.error.HTTPError as err:
                    failure = _error_body(err)
                    if failure.get("usage"):
                        ledger[-1] = self._record_usage(ticket, failure["usage"], model)
                    elif err.code == 429:
                        # A rate-limited request is rejected before processing and is not billed.
                        ledger[-1] = self._record_usage(ticket, {
                            "input_tokens": 0, "output_tokens": 0,
                            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                            "output_tokens_details": {"reasoning_tokens": 0}}, model)
                    if err.code not in {429, 500, 502, 503, 504} or attempt == attempt_limit:
                        raise RuntimeError(_http_message(err, self._key, failure)) from None
                    wait = err.headers.get("Retry-After", "")
                    delay = min(int(wait), 60) if wait.isascii() and wait.isdigit() else 2 ** attempt
                # urllib wraps what fails while connecting in URLError; a failure while reading the answer
                # (ssl.SSLError, a reset or a timeout) arrives as the raw OSError. _post raises no other OSError.
                except (OSError, http.client.HTTPException):
                    if attempt == attempt_limit:
                        raise RuntimeError(f"Azure connection failed after {attempt_limit} attempt(s)") from None
                    delay = 2 ** attempt
                except ValueError:
                    raise IncompleteResponse("Azure returned a body that is not JSON") from None
                else:
                    usage = (body.get("usage") if isinstance(body, dict) else None) or {}
                    ledger[-1] = self._record_usage(ticket, usage, model)
                    totals = {k: sum(row[k] for row in ledger) for k in ("input_tokens", "output_tokens")}
                    result = RoleResult(_content(body, model), totals, attempt)
                    if role == "TASK" or attempt_limit == 1:
                        rates = self.model_tariffs.get(model, {}).get("rates")
                        result.usage["estimated_cost_range_usd"] = cost_bounds(ledger, rates)
                        result.usage["list_cost_usd"] = list_cost(ledger, rates)
                    return result
                finally:
                    self._elapsed += time.monotonic() - started
            if self.remaining <= request_reserve.get():
                raise BudgetExceeded("Azure request budget exhausted")
            await asyncio.sleep(delay)
