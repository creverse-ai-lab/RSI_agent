"""Asynchronous Azure Responses calls with a shared request and concurrency budget."""
import asyncio
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from .reliability import semantic_spec

MODEL = "gpt-6.1-sol"
PROMPT_DIR = Path(__file__).parent / "prompts"
ROLES = frozenset(["TASK", "CONTROL", "R7_compose", "R9_reference", "DIAGNOSTIC_JUDGE"] + [f"R{i}" for i in range(1, 11)])


class BudgetExceeded(RuntimeError):
    """No attempted requests remain in this run."""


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


def _http_message(err, secret):
    """Expose bounded Azure diagnostics; omit URLs, credentials and arbitrary body text."""
    details = []
    try:
        body = json.loads(err.read(16384))
        error = body.get("error", {}) if isinstance(body, dict) else {}
        for field in ("code", "param", "message"):
            value = error.get(field) if isinstance(error, dict) else None
            if isinstance(value, str) and value:
                value = re.sub(r"https?://\S+", "[url]", value.replace(secret, "[redacted]"),
                               flags=re.IGNORECASE)
                value = re.sub(r"(?i)(bearer|api[-_ ]?key|token|secret)\s*[:=]\s*\S+",
                               r"\1=[redacted]", value)
                details.append(f"{field}={' '.join(value.split())[:240]}")
    except (ValueError, OSError, AttributeError):
        pass
    return " ".join([f"Azure HTTP {err.code}", *details])


def _content(body, model):
    returned = body.get("model", "")
    if returned != model and not returned.startswith(model + "-"):
        raise ValueError("Azure returned an unexpected model")
    if body.get("status") != "completed":
        raise ValueError("Azure response did not complete")
    chunks = [part for message in body.get("output", []) if message.get("type") == "message"
              for part in message.get("content", [])]
    if any(part.get("type") == "refusal" for part in chunks):
        raise ValueError("Azure did not return role content")
    raw = "".join(part["text"] for part in chunks if part.get("type") == "output_text")
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError("Azure role output must be a JSON object")
    return result


class AzureModel:
    def __init__(self, *, env_file=None, concurrency=4, max_calls=1000, model=MODEL, timeout=180,
                 on_attempt=None):
        if type(concurrency) is not int or concurrency < 1:
            raise ValueError("concurrency must be a positive integer")
        if type(max_calls) is not int or max_calls < 0:
            raise ValueError("max_calls must be a nonnegative integer")
        self._endpoint, self._key = _config(env_file)
        self.model = model
        self.max_calls = max_calls
        self.timeout = timeout
        self.on_attempt = on_attempt
        self._slots = asyncio.Semaphore(concurrency)
        self._attempts = Counter()
        self._input_tokens = self._output_tokens = 0
        self._elapsed = 0.0
        # Freeze role prompts at run start so parallel calls share the same versions.
        self.prompts = {role: (PROMPT_DIR / f"{role}.md").read_text(encoding="utf-8")
                        for role in sorted(ROLES)}

    @property
    def remaining(self):
        return self.max_calls - sum(self._attempts.values())

    @property
    def stats(self):
        return {"attempts": sum(self._attempts.values()), "by_role": dict(self._attempts),
                "input_tokens": self._input_tokens, "output_tokens": self._output_tokens,
                "elapsed_seconds": round(self._elapsed, 4)}

    async def __call__(self, role, payload):
        if role not in ROLES:
            raise ValueError("Unknown RSI role")
        if isinstance(payload.get("spec"), dict):
            # Modes receive their own evidence explicitly; other prompts need only the grading contract.
            payload = {**payload, "spec": semantic_spec(payload["spec"])}
        request = {
            "model": self.model, "store": False, "reasoning": {"effort": "low"},
            "max_output_tokens": 6000, "instructions": self.prompts[role],
            "input": "Return one JSON object.\n" + json.dumps(payload, ensure_ascii=False, allow_nan=False),
            "text": {"format": {"type": "json_object"}},
        }
        return await self.request(role, request)

    async def request(self, role, request):
        """Dispatch a prepared Responses request using this run's shared budget."""
        for attempt in range(1, 4):
            async with self._slots:
                if self.remaining <= 0:
                    raise BudgetExceeded("Azure request budget exhausted")
                if self.on_attempt is not None:
                    self.on_attempt(role)
                self._attempts[role] += 1
                started = time.monotonic()
                try:
                    body = await asyncio.to_thread(_post, self._endpoint, self._key,
                                                   request, self.timeout)
                except urllib.error.HTTPError as err:
                    if err.code not in {429, 500, 502, 503, 504} or attempt == 3:
                        raise RuntimeError(_http_message(err, self._key)) from None
                    wait = err.headers.get("Retry-After", "")
                    delay = min(int(wait), 60) if wait.isdigit() else 2 ** attempt
                except (TimeoutError, ConnectionError, http.client.HTTPException, urllib.error.URLError):
                    if attempt == 3:
                        raise RuntimeError("Azure connection failed after three attempts") from None
                    delay = 2 ** attempt
                else:
                    usage = body.get("usage") or {}
                    self._input_tokens += usage.get("input_tokens", 0)
                    self._output_tokens += usage.get("output_tokens", 0)
                    return RoleResult(_content(body, self.model), usage, attempt)
                finally:
                    self._elapsed += time.monotonic() - started
            if self.remaining <= 0:
                raise BudgetExceeded("Azure request budget exhausted")
            await asyncio.sleep(delay)
