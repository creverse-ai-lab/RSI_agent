"use strict";
(async function () {
  const manifest = document.getElementById("manifest");
  const error = document.getElementById("form-error");
  const start = document.getElementById("start");

  const {examples, defaults} = await api("/api/examples");
  document.getElementById("model").value = defaults.model;
  document.getElementById("max_calls").value = defaults.max_calls;
  const select = document.getElementById("example");
  for (const name of examples) select.append(el("option", {value: name, text: name}));
  select.addEventListener("change", async () => {
    if (select.value) manifest.value = JSON.stringify(await api("/api/examples/" + encodeURIComponent(select.value)), null, 2);
  });

  async function loadRuns() {
    const {runs} = await api("/api/runs");
    const body = document.querySelector("#runs tbody");
    body.replaceChildren(...runs.map((run) => el("tr", {},
      el("td", {text: run.project}), el("td", {class: "num", text: "v" + run.version}),
      el("td", {}, statusChip(run.status, run.blocked)),
      el("td", {class: "num", text: run.scores ? fmt(run.scores.initial, 3) : "–"}),
      el("td", {class: "num", text: run.scores ? fmt(run.scores.final, 3) : "–"}),
      el("td", {class: "muted", text: run.started_at ? run.started_at.replace("T", " ").replace("Z", "") : "–"}),
      el("td", {}, el("a", {href: "/run/" + run.id, text: "결과 보기"})))));
    document.getElementById("runs-empty").classList.toggle("hidden", runs.length > 0);
  }
  loadRuns();

  const job = {panel: document.getElementById("job"), state: document.getElementById("job-state"),
    bar: document.getElementById("job-bar"), text: document.getElementById("job-text"),
    error: document.getElementById("job-error"), link: document.getElementById("job-link")};
  const ORDER = Object.keys(PHASES);

  async function poll(id, limit) {
    const status = await api("/api/job/" + id);
    const label = {running: ["실행 중", ""], done: ["완료", "good"], failed: ["실패", "critical"]}[status.state];
    job.state.className = "chip " + label[1];
    job.state.lastChild.textContent = label[0];
    const phase = status.phase ? (PHASES[status.phase] || status.phase) : "시작하는 중";
    const used = status.requests === undefined ? "" : ` · 요청 ${status.requests}/${limit}회`;
    const rounds = status.rounds ? ` · ${status.rounds}회차 완료` : "";
    job.text.textContent = `${status.project} · ${phase}${rounds}${used} · ${Math.round(status.elapsed_seconds)}초 경과`;
    const position = status.state === "done" ? 1 : Math.max(0.03, (ORDER.indexOf(status.phase) + 1) / ORDER.length);
    job.bar.style.width = Math.round(position * 100) + "%";
    job.error.textContent = status.state === "failed" ? (status.error || "실행이 실패했습니다.") : "";
    if (status.run_id && status.state !== "running") {
      job.link.href = "/run/" + status.run_id;
      job.link.classList.remove("hidden");
    }
    if (status.state === "running") return setTimeout(() => poll(id, limit).catch(showError), 2000);
    start.disabled = false;
    loadRuns();
    if (status.state === "done" && status.run_id) location.href = "/run/" + status.run_id;
  }
  function showError(problem) {
    error.textContent = problem.message;
    start.disabled = false;
  }

  start.addEventListener("click", async () => {
    error.textContent = "";
    let data;
    try {
      data = JSON.parse(manifest.value);
    } catch (problem) {
      return showError(new Error("프로젝트 입력이 올바른 JSON이 아닙니다: " + problem.message));
    }
    const options = {rounds: Number(document.getElementById("rounds").value),
      max_calls: Number(document.getElementById("max_calls").value),
      model: document.getElementById("model").value.trim(), prompt_form: document.getElementById("prompt_form").value};
    start.disabled = true;
    try {
      const {job_id: id} = await api("/api/run", {manifest: data, options});
      job.panel.classList.remove("hidden");
      job.link.classList.add("hidden");
      poll(id, options.max_calls).catch(showError);
    } catch (problem) {
      showError(problem);
    }
  });
})();
