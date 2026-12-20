"use strict";
(async function () {
  const $ = (id) => document.getElementById(id);
  const error = $("form-error");
  const start = $("start");
  const OPS = {
    llm: ["모델 호출", "모델에게 줄 지시문"],
    select: ["필드 꺼내기", "꺼낼 필드 이름"],
    strip: ["앞뒤 공백 제거", "비워 둡니다"],
    join: ["문자열 잇기", "사이에 넣을 구분자"],
    replace: ["문자열 바꾸기", '["찾을 문자열", "바꿀 문자열"]'],
    expr: ["JMESPath 식", "JMESPath 식"],
    code: ["Python 코드", "def run(값):\n    return 값"],
  };
  const SPLITS = [
    ["design", "설계 사례 (골든)", "정답이 확정된 본보기입니다. 평가 기준을 만들고 예시로 붙이는 데 씁니다. 기대값이 필요합니다."],
    ["dev", "개발 사례 (실패 사례 포함)", "지금 파이프라인이 틀리는 입력과 잘 되는 입력을 함께 넣습니다. 진단과 후보 선택에 씁니다. 1건 이상."],
    ["final", "최종 확인 사례", "후보 선택에는 쓰지 않고 마지막 확인에만 씁니다. 개발 사례와 겹치지 않는 입력으로 1건 이상."],
  ];
  const STEP_FIELDS = ["id", "op", "sources", "arg", "when", "each", "samples"];
  const CASE_FIELDS = ["id", "input", "expected", "review"];
  const TOP_FIELDS = ["project", "guide", "metric", "pipeline", "design", "dev", "final", "case_slots_per_round"];
  const kept = new WeakMap();   // fields a loaded example carried that the form has no input for
  let keptTop = {};

  // A value box holds text. JSON is recognised; anything else is the string as typed.
  function parseValue(text) {
    try { return JSON.parse(text); } catch (_) { return text; }
  }
  function showValue(value) {
    if (typeof value !== "string") return JSON.stringify(value, null, 2);
    let ambiguous = value === "" || value !== value.trim();
    if (!ambiguous) { try { JSON.parse(value); ambiguous = true; } catch (_) { /* plain text */ } }
    return ambiguous ? JSON.stringify(value) : value;
  }
  function labeled(text, control, cls) {
    return el("div", {class: cls}, el("label", {text}), control);
  }
  function box(tag, attrs, value) {
    const node = el(tag, attrs);
    if (value !== undefined && value !== null) node.value = value;
    return node;
  }
  function grow(area) {
    area.rows = Math.min(12, Math.max(Number(area.dataset.rows || 1), area.value.split("\n").length));
  }
  function area(attrs, value) {
    const node = box("textarea", attrs, value);
    node.dataset.rows = attrs.rows || 1;
    node.addEventListener("input", () => grow(node));
    grow(node);
    return node;
  }
  function remover(node, after) {
    return el("button", {type: "button", class: "remove", text: "삭제", "aria-label": "삭제",
      onclick: () => { node.remove(); after(); }});
  }

  // ---- pipeline steps
  function renumber() {
    document.querySelectorAll("#steps .step .order").forEach((node, index) => { node.textContent = index + 1; });
  }
  function addStep(step) {
    step = step || {id: "", op: "llm", sources: ["input"], arg: ""};
    const extra = Object.fromEntries(Object.entries(step).filter(([key]) => !STEP_FIELDS.includes(key)));
    const op = el("select", {"data-f": "op"}, Object.entries(OPS).map(([value, [label]]) =>
      el("option", {value, text: `${value} · ${label}`})));
    op.value = step.op;
    const arg = area({"data-f": "arg", class: "mono", rows: 2}, step.arg);
    const hint = () => { arg.placeholder = OPS[op.value][1]; };
    op.addEventListener("change", hint);
    hint();
    const when = step.when || {};
    const note = el("p", {class: "note"});
    const node = el("div", {class: "step"},
      el("div", {class: "line"}, el("div", {class: "order"}),
        labeled("단계 ID", box("input", {type: "text", "data-f": "id", placeholder: "예: draft"}, step.id)),
        labeled("연산", op),
        labeled("출처 (쉼표로 구분)", box("input", {type: "text", "data-f": "sources", placeholder: "input"}, (step.sources || []).join(", "))),
        null),
      labeled("내용", arg, "arg"),
      el("details", {}, el("summary", {text: "실행 조건 (선택)"}),
        el("div", {class: "advanced"},
          labeled("조건: 볼 값 (단계 ID)", box("input", {type: "text", "data-f": "when-on"}, when.on)),
          labeled("조건: JMESPath 식", box("input", {type: "text", "data-f": "when-test", class: "mono"}, when.test)),
          labeled("조건이 아닐 때 내보낼 값 (단계 ID)", box("input", {type: "text", "data-f": "when-else"}, when.else)),
          labeled("원소마다 적용할 출처", box("input", {type: "text", "data-f": "each"}, step.each)),
          labeled("반복 호출 수 (2~5)", box("input", {type: "number", min: 2, max: 5, "data-f": "samples"}, step.samples))),
        note));
    node.querySelector(".line").append(remover(node, renumber));
    if (step.when || step.each || step.samples) node.querySelector("details").open = true;
    const names = Object.keys(extra);
    if (names.length) {
      kept.set(node, extra);
      note.append(`예시에서 가져온 항목을 그대로 유지합니다: ${names.join(", ")} `,
        el("button", {type: "button", class: "link", text: "지우기", onclick: () => { kept.delete(node); note.replaceChildren(); }}));
    }
    $("steps").append(node);
    renumber();
  }
  function readStep(node, index) {
    const get = (name) => node.querySelector(`[data-f="${name}"]`).value;
    const step = {id: get("id").trim(), op: get("op"),
      sources: get("sources").split(",").map((part) => part.trim()).filter(Boolean), arg: get("arg")};
    if (!step.id) throw new Error(`${index + 1}번 단계의 ID를 입력하세요.`);
    const when = {on: get("when-on").trim(), test: get("when-test").trim(), else: get("when-else").trim()};
    if (when.on || when.test || when.else) step.when = when;
    if (get("each").trim()) step.each = get("each").trim();
    if (get("samples") !== "") step.samples = Number(get("samples"));
    return {...step, ...(kept.get(node) || {})};
  }

  // ---- read an existing pipeline from its source code
  const code = $("code-file");
  $("code-upload").addEventListener("click", () => code.click());
  code.addEventListener("change", async () => {
    const chosen = [...code.files];
    const [busy, result, problemBox] = [$("code-busy"), $("code-result"), $("code-error")];
    problemBox.textContent = "";
    result.replaceChildren();
    if (!chosen.length) return;
    $("code-upload").disabled = true;
    busy.textContent = "읽는 중입니다. 길면 1분쯤 걸립니다.";
    try {
      const files = await Promise.all(chosen.map(async (file) => ({name: file.name, text: await file.text()})));
      const data = await api("/api/pipeline/import", {files});
      if (!data.pipeline) throw new Error("파이프라인을 찾지 못했습니다. " + data.reason);
      $("steps").replaceChildren();
      $("no-pipeline").checked = false;
      for (const step of data.pipeline.steps) addStep(step);
      togglePipeline();
      const list = (title, rows) => rows.length ? [el("strong", {text: title}), el("ul", {}, rows.map((row) => el("li", {text: row})))] : [];
      result.replaceChildren(
        el("p", {}, el("strong", {text: `단계 ${data.pipeline.steps.length}개를 읽어 왔습니다. `}), data.reason),
        ...list("입력으로 넣어야 하는 값", data.input_fields.map((row) => `${row.name}: ${row.description}`)),
        ...list("옮기지 못한 부분 (원래 동작과 달라집니다)", data.unsupported.map((row) => `${row.what} (${row.where}) → ${row.effect}`)),
        ...list("확인할 점", data.notes));
      $("preview").open = false;
    } catch (problem) {
      problemBox.textContent = problem.message;
    }
    busy.textContent = "";
    $("code-upload").disabled = false;
    code.value = "";
  });

  // ---- evaluation cases
  for (const [split, title, description] of SPLITS) {
    const list = el("div", {class: "list", "data-split": split});
    $("cases").append(el("div", {class: "group"},
      el("div", {class: "title"}, el("strong", {text: title}), el("span", {class: "sub", text: description})),
      list, el("button", {type: "button", text: "사례 추가", onclick: () => addCase(split)})));
  }

  // ---- the case file: download the format, fill it in, upload it
  const upload = $("case-file");
  $("case-upload").addEventListener("click", () => upload.click());
  upload.addEventListener("change", async () => {
    const file = upload.files[0];
    const note = $("case-note");
    $("case-error").textContent = "";
    note.textContent = "";
    if (!file) return;
    try {
      if (file.size > 5000000) throw new Error("5MB보다 큰 파일은 올릴 수 없습니다.");
      const bytes = new Uint8Array(await file.arrayBuffer());
      let binary = "";
      for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
      const cases = await api("/api/cases/parse", {name: file.name, data: btoa(binary)});
      for (const [split] of SPLITS) {
        document.querySelector(`#cases [data-split="${split}"]`).replaceChildren();
        for (const row of cases[split]) addCase(split, row);
      }
      // Held-out validation cases have no form section: they ride in keptTop, and a file without them clears old ones.
      const validation = cases.design_validation || [];
      if (validation.length) keptTop.design_validation = validation; else delete keptTop.design_validation;
      showKept();
      note.textContent = `${file.name}: ` + SPLITS.map(([split, title]) => `${title.split(" (")[0]} ${cases[split].length}건`)
        .concat(validation.length ? [`설계 검증 ${validation.length}건`] : []).join(", ") + "을 불러왔습니다.";
      $("preview").open = false;
    } catch (problem) {
      note.textContent = "";
      $("case-error").textContent = `${file.name}: ${problem.message}`;
    }
    upload.value = "";
  });

  function addCase(split, data) {
    data = data || {id: "", input: ""};
    const extra = Object.fromEntries(Object.entries(data).filter(([key]) => !CASE_FIELDS.includes(key)
      || (key === "review" && typeof data.review !== "string")));
    const node = el("div", {class: "case"},
      labeled("사례 ID", box("input", {type: "text", "data-f": "id"}, data.id)),
      labeled("입력", area({"data-f": "input", class: "mono", rows: 2}, data.input === "" && !data.id ? "" : showValue(data.input))),
      labeled("기대값 (정답)", area({"data-f": "expected", class: "mono", rows: 2}, "expected" in data ? showValue(data.expected) : "")),
      labeled("검수 의견 · 실패 사유 (선택)", area({"data-f": "review", rows: 1,
        placeholder: "사람이 본 문제나 수정 요청을 문장으로 적습니다."}, typeof data.review === "string" ? data.review : ""), "review"));
    node.append(remover(node, () => {}));
    if (Object.keys(extra).length) kept.set(node, extra);
    document.querySelector(`#cases [data-split="${split}"]`).append(node);
  }
  function readCases(split, title) {
    return [...document.querySelectorAll(`#cases [data-split="${split}"] .case`)].map((node, index) => {
      const get = (name) => node.querySelector(`[data-f="${name}"]`).value;
      const id = get("id").trim();
      if (!id) throw new Error(`${title} ${index + 1}번의 사례 ID를 입력하세요.`);
      if (get("input") === "") throw new Error(`${title} '${id}'의 입력을 넣으세요.`);
      const row = {id, input: parseValue(get("input"))};
      if (get("expected") !== "") row.expected = parseValue(get("expected"));
      if (get("review").trim() !== "") row.review = get("review");
      return {...row, ...(kept.get(node) || {})};
    });
  }

  // ---- whole form <-> manifest
  function showKept() {
    const names = Object.keys(keptTop);
    $("kept").classList.toggle("hidden", !names.length);
    $("kept").replaceChildren(...(names.length ? [`예시에서 가져온 기타 설정을 그대로 유지합니다: ${names.join(", ")} `,
      el("button", {type: "button", class: "link", text: "지우기", onclick: () => { keptTop = {}; showKept(); }})] : []));
  }
  function togglePipeline() {
    const none = $("no-pipeline").checked;
    $("steps").classList.toggle("hidden", none);
    $("add-step").classList.toggle("hidden", none);
  }
  $("no-pipeline").addEventListener("change", togglePipeline);
  $("add-step").addEventListener("click", () => addStep());

  function fill(manifest) {
    $("project").value = manifest.project || "";
    $("guide").value = manifest.guide || "";
    $("metric").value = manifest.metric || "semantic";
    $("slots").value = manifest.case_slots_per_round || "";
    $("steps").replaceChildren();
    $("no-pipeline").checked = !manifest.pipeline;
    for (const step of (manifest.pipeline || {}).steps || []) addStep(step);
    togglePipeline();
    for (const [split] of SPLITS) {
      document.querySelector(`#cases [data-split="${split}"]`).replaceChildren();
      for (const row of manifest[split] || []) addCase(split, row);
    }
    keptTop = Object.fromEntries(Object.entries(manifest).filter(([key]) => !TOP_FIELDS.includes(key)));
    showKept();
    $("preview").open = false;
  }
  function collect() {
    const manifest = {project: $("project").value.trim(), guide: $("guide").value, metric: $("metric").value};
    if (!manifest.project) throw new Error("프로젝트 이름을 입력하세요.");
    if ($("slots").value !== "") manifest.case_slots_per_round = Number($("slots").value);
    if (!$("no-pipeline").checked) {
      const steps = [...document.querySelectorAll("#steps .step")].map(readStep);
      if (!steps.length) throw new Error("파이프라인 단계를 하나 이상 넣거나 '현재 파이프라인 없음'을 선택하세요.");
      manifest.pipeline = {steps};
    }
    for (const [split, title] of SPLITS) manifest[split] = readCases(split, title);
    return {...manifest, ...keptTop};
  }
  $("preview").addEventListener("toggle", () => {
    if (!$("preview").open) return;
    try { $("preview-text").textContent = JSON.stringify(collect(), null, 2); }
    catch (problem) { $("preview-text").textContent = problem.message; }
  });

  // ---- examples, defaults, past runs
  const {examples, defaults} = await api("/api/examples");
  $("model").value = defaults.model;
  $("max_calls").value = defaults.max_calls;
  $("rounds").value = defaults.rounds;
  $("patience").value = defaults.patience;
  for (const name of examples) $("example").append(el("option", {value: name, text: name}));
  $("example").addEventListener("change", async () => {
    if ($("example").value) fill(await api("/api/examples/" + encodeURIComponent($("example").value)));
  });
  fill({metric: "semantic", pipeline: {steps: [{id: "", op: "llm", sources: ["input"], arg: ""}]},
    dev: [{id: "", input: ""}], final: [{id: "", input: ""}]});

  // One project at a time: the list is that project's versions. Another project is a deliberate switch.
  async function loadRuns(name) {
    const query = name ? "?project=" + encodeURIComponent(name) : "";
    const {projects, project, runs} = await api("/api/runs" + query);
    $("runs-title").textContent = project ? `${project} 버전 이력` : "버전 이력";
    $("project-picker").classList.toggle("hidden", projects.length < 2);
    $("project-filter").replaceChildren(...projects.map((item) => el("option", {value: item, text: item})));
    if (project) $("project-filter").value = project;
    document.querySelector("#runs tbody").replaceChildren(...runs.map((run) => el("tr", {},
      el("td", {class: "num", text: "v" + run.version}),
      el("td", {}, statusChip(run.status, run.blocked)),
      el("td", {class: "num", text: run.scores ? fmt(run.scores.initial, 3) : "–"}),
      el("td", {class: "num", text: run.scores ? fmt(run.scores.final, 3) : "–"}),
      el("td", {class: "muted", text: stamp(run.started_at)}),
      el("td", {}, el("a", {href: "/run/" + run.id, text: "결과 보기"})),
      el("td", {}, el("button", {type: "button", class: "link", text: "이 버전의 입력 불러오기", onclick: async () => {
        fill(await api(`/api/run/${run.id}/manifest`));
        window.scrollTo({top: 0, behavior: "smooth"});
      }})))));
    $("runs-empty").classList.toggle("hidden", runs.length > 0);
  }
  $("project-filter").addEventListener("change", () => loadRuns($("project-filter").value));
  loadRuns();

  // ---- start a run and follow it
  const job = {panel: $("job"), state: $("job-state"), bar: $("job-bar"), text: $("job-text"),
    error: $("job-error"), link: $("job-link")};
  const ORDER = Object.keys(PHASES);

  async function poll(id, limit) {
    const status = await api("/api/job/" + id);
    const label = {running: ["실행 중", ""], done: ["완료", "good"], failed: ["실패", "critical"]}[status.state];
    job.state.className = "chip " + label[1];
    job.state.lastChild.textContent = label[0];
    const phase = status.phase ? (PHASES[status.phase] || status.phase) : "시작하는 중";
    const used = status.requests === undefined ? "" : ` · 요청 ${status.requests}/${limit}회`;
    const rounds = status.rounds ? ` · ${status.rounds}회차 완료` : "";
    job.text.textContent = status.existing ? `${status.project} · 같은 입력과 옵션의 기존 실행을 열었습니다. 새로 실행하지 않았습니다.`
      : `${status.project} · ${phase}${rounds}${used} · ${Math.round(status.elapsed_seconds)}초 경과`;
    const position = status.state === "done" ? 1 : Math.max(0.03, (ORDER.indexOf(status.phase) + 1) / ORDER.length);
    job.bar.style.width = Math.round(position * 100) + "%";
    job.error.textContent = status.state === "failed" ? (status.error || "실행이 실패했습니다.") : "";
    const result = "/run/" + status.run_id + (status.existing ? "?existing=1" : "");
    if (status.run_id && status.state !== "running") {
      job.link.href = result;
      job.link.classList.remove("hidden");
    }
    if (status.state === "running") return setTimeout(() => poll(id, limit).catch(showError), 2000);
    start.disabled = false;
    loadRuns(status.project);
    if (status.state === "done" && status.run_id) location.href = result;
  }
  function showError(problem) {
    error.textContent = problem.message;
    start.disabled = false;
  }

  start.addEventListener("click", async () => {
    error.textContent = "";
    let manifest;
    try { manifest = collect(); } catch (problem) { return showError(problem); }
    const options = {rounds: Number($("rounds").value), patience: Number($("patience").value), max_calls: Number($("max_calls").value),
      model: $("model").value.trim(), prompt_form: $("prompt_form").value, pipeline_form: $("pipeline_form").value};
    start.disabled = true;
    try {
      const {job_id: id} = await api("/api/run", {manifest, options});
      job.panel.classList.remove("hidden");
      job.link.classList.add("hidden");
      poll(id, options.max_calls).catch(showError);
    } catch (problem) {
      showError(problem);
    }
  });
})();
