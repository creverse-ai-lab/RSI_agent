"use strict";
(async function () {
  const runId = location.pathname.split("/").pop();
  const content = document.getElementById("content");
  const tip = document.getElementById("tooltip");
  const SPLIT = {dev: "개발 사례", final: "최종 확인 사례"};

  // ---- tooltip: the same readout on hover and on keyboard focus
  function showTip(target, rows, event) {
    tip.replaceChildren(...rows.map((row) => el("div", {class: "line"},
      row.stroke ? el("span", {class: "stroke " + row.stroke}) : null,
      el("span", {class: "v", text: row.value}), el("span", {class: "k", text: row.label}))));
    tip.classList.remove("hidden");
    const box = target.getBoundingClientRect();
    const x = event && event.clientX ? event.clientX + 14 : box.left + box.width / 2;
    const y = event && event.clientY ? event.clientY + 14 : box.bottom + 6;
    tip.style.left = Math.min(x, window.innerWidth - tip.offsetWidth - 8) + "px";
    tip.style.top = Math.min(y, window.innerHeight - tip.offsetHeight - 8) + "px";
  }
  function hideTip() { tip.classList.add("hidden"); }
  function hover(node, rows) {
    node.addEventListener("pointermove", (event) => showTip(node, rows, event));
    node.addEventListener("pointerleave", hideTip);
    node.addEventListener("focus", () => showTip(node, rows));
    node.addEventListener("blur", hideTip);
    return node;
  }

  function card(title, subtitle, ...children) {
    return el("section", {class: "card"}, el("div", {class: "head"}, el("h2", {text: title}),
      subtitle ? el("span", {class: "sub", text: subtitle}) : null), ...children);
  }
  // A chart and its table twin; the button swaps them.
  function withTable(chart, table) {
    const wrap = el("div", {class: "table-wrap hidden"}, table);
    const button = el("button", {class: "link", text: "표로 보기"});
    button.addEventListener("click", () => {
      const tabular = wrap.classList.toggle("hidden");
      chart.classList.toggle("hidden", !tabular);
      button.textContent = tabular ? "표로 보기" : "차트로 보기";
    });
    return el("div", {}, el("div", {}, button), chart, wrap);
  }
  function delta(row) {
    if (row.delta === null || row.delta === undefined) return el("span", {class: "delta flat", text: "–"});
    // A change too small to show at this row's precision is no change to the reader.
    if (Number(Math.abs(row.delta).toFixed(row.digits)) === 0) return el("span", {class: "delta flat", text: "변화 없음"});
    const good = (row.delta > 0) === (row.better === "up");
    const sign = row.delta > 0 ? "▲ +" : "▼ −";
    return el("span", {class: "delta " + (good ? "good" : "bad"),
      text: `${sign}${fmt(Math.abs(row.delta), row.digits)}${row.unit} ${good ? "개선" : "악화"}`});
  }

  function tiles(report) {
    const split = report.comparison.some((row) => row.split === "final") ? "final" : "dev";
    const pick = (key) => report.comparison.find((row) => row.split === split && row.key === key);
    const score = pick("mean_score"), ready = pick("ready");
    const cost = report.cost, seconds = report.run.duration_seconds;
    const tile = (label, value, from, extra) => el("div", {class: "tile"}, el("div", {class: "label", text: label}),
      el("div", {class: "value", text: value}), from ? el("div", {class: "from", text: from}) : null, extra);
    const total = ready ? report.cases.filter((row) => row.split === split).length : 0;
    return el("div", {class: "grid tiles"},
      score ? tile(`${SPLIT[split]} 평균 점수`, fmt(score.final, 3), `최초 ${fmt(score.initial, 3)}`, delta(score)) : null,
      ready ? tile(`${SPLIT[split]} 배포 가능 판정`, `${fmt(ready.final)}/${total}건`, `최초 ${fmt(ready.initial)}건`, delta(ready)) : null,
      tile("수정에 쓴 요청과 토큰", `${fmt(cost.requests)}회`,
        `입력 ${compact(cost.input_tokens)} · 출력 ${compact(cost.output_tokens)} 토큰`),
      tile("수정 소요 시간", seconds === null ? "기록 없음" : seconds >= 90 ? `${(seconds / 60).toFixed(1)}분` : `${Math.round(seconds)}초`,
        `모델 ${report.run.model || "–"} · 최대 ${report.run.rounds_limit || "–"}회차`));
  }

  function comparison(report) {
    const body = el("tbody");
    for (const split of ["dev", "final"]) {
      const rows = report.comparison.filter((row) => row.split === split);
      if (!rows.length) continue;
      body.append(el("tr", {class: "group"}, el("td", {colspan: 4, text: SPLIT[split]})));
      for (const row of rows) {
        body.append(el("tr", {}, el("td", {text: row.label}),
          el("td", {class: "num", text: fmt(row.initial, row.digits) + (row.initial === null ? "" : row.unit)}),
          el("td", {class: "num", text: fmt(row.final, row.digits) + (row.final === null ? "" : row.unit)}),
          el("td", {}, delta(row))));
      }
    }
    return card("최초와 최종 비교", "같은 사례를 최초 파이프라인과 최종 파이프라인으로 실행한 결과",
      el("div", {class: "scroll"}, el("table", {}, el("thead", {}, el("tr", {}, el("th", {text: "지표"}),
        el("th", {class: "num", text: "최초"}), el("th", {class: "num", text: "최종"}), el("th", {text: "변화"}))), body)));
  }

  function caseTable(cases) {
    const label = {improved: "개선", same: "변화 없음", regressed: "악화", unknown: "채점 불가"};
    return el("div", {class: "scroll"}, el("table", {}, el("thead", {}, el("tr", {}, el("th", {text: "구분"}), el("th", {text: "사례"}),
      el("th", {class: "num", text: "최초 점수"}), el("th", {class: "num", text: "최종 점수"}), el("th", {text: "변화"}))),
      el("tbody", {}, cases.map((row) => el("tr", {}, el("td", {text: SPLIT[row.split]}), el("td", {text: row.id}),
        el("td", {class: "num", text: fmt(row.initial_score, 3)}), el("td", {class: "num", text: fmt(row.final_score, 3)}),
        el("td", {text: label[row.change]}))))));
  }

  // Before -> after per case: one hue, two shades, joined by a connector.
  function dumbbell(cases, width) {
    const left = Math.min(220, Math.max(120, width * 0.28)), right = 24, rowHeight = 28, top = 8;
    const scores = cases.flatMap((row) => [row.initial_score, row.final_score]).filter((v) => v !== null);
    const max = Math.max(1, ...scores);
    const x = (value) => left + (value / max) * (width - left - right);
    const rows = [];
    let lastSplit = null;
    for (const row of cases) {
      if (row.split !== lastSplit) rows.push({header: SPLIT[row.split]});
      lastSplit = row.split;
      rows.push(row);
    }
    const height = top + rows.length * rowHeight + 26;
    const chart = svg("svg", {width, height, role: "img", "aria-label": "사례별 최초 점수와 최종 점수"});
    for (const tick of [0, max / 2, max]) {
      chart.append(svg("line", {class: tick === 0 ? "axisline" : "gridline", x1: x(tick), x2: x(tick), y1: top, y2: height - 22}),
        svg("text", {class: "tick", x: x(tick), y: height - 6, "text-anchor": "middle", text: fmt(tick, 2)}));
    }
    rows.forEach((row, index) => {
      const y = top + index * rowHeight + rowHeight / 2;
      if (row.header) return chart.append(svg("text", {x: 0, y: y + 4, "font-weight": 600, text: row.header}));
      const name = row.id.length > 26 ? row.id.slice(0, 25) + "…" : row.id;
      chart.append(svg("text", {x: 8, y: y + 4, text: name}));
      const a = row.initial_score, b = row.final_score;
      if (a === null && b === null) chart.append(svg("text", {class: "tick", x: left + 6, y: y + 4, text: "채점 불가"}));
      if (a !== null && b !== null && a !== b) chart.append(svg("line", {class: "link-line", x1: x(a), x2: x(b), y1: y, y2: y}));
      if (a !== null) chart.append(svg("circle", {class: "mark-before ring", cx: x(a), cy: y, r: 5}));
      if (b !== null) chart.append(svg("circle", {class: "mark-after ring", cx: x(b), cy: y, r: 5}));
      const hit = svg("rect", {class: "hit", x: 0, y: y - rowHeight / 2, width, height: rowHeight, tabindex: 0,
        "aria-label": `${row.id}: 최초 ${fmt(a, 3)}, 최종 ${fmt(b, 3)}`});
      chart.append(hover(hit, [{value: row.id, label: SPLIT[row.split]}, {stroke: "stroke-before", value: fmt(a, 3), label: "최초"},
        {stroke: "stroke-after", value: fmt(b, 3), label: "최종"}]));
    });
    return chart;
  }

  function bars(rows, width) {
    const left = 130, right = 56, rowHeight = 26, thickness = 14;
    const max = Math.max(1, ...rows.map((row) => row.requests));
    const scale = (value) => (value / max) * (width - left - right);
    const chart = svg("svg", {width, height: rows.length * rowHeight + 8, role: "img", "aria-label": "역할별 요청 수"});
    chart.append(svg("line", {class: "axisline", x1: left, x2: left, y1: 0, y2: rows.length * rowHeight + 4}));
    rows.forEach((row, index) => {
      const y = index * rowHeight + 4, w = Math.max(scale(row.requests), 2);
      chart.append(svg("text", {x: left - 8, y: y + thickness - 2, "text-anchor": "end", text: row.role}),
        // Rounded at the data end, square at the baseline.
        svg("rect", {class: "mark-series", x: left, y, width: w, height: thickness, rx: Math.min(4, w / 2)}),
        svg("rect", {class: "mark-series", x: left, y, width: Math.min(4, w / 2), height: thickness}),
        svg("text", {class: "tick", x: left + w + 6, y: y + thickness - 2, text: fmt(row.requests)}));
      const hit = svg("rect", {class: "hit", x: 0, y: y - 4, width, height: rowHeight, tabindex: 0,
        "aria-label": `${row.role}: 요청 ${row.requests}회`});
      chart.append(hover(hit, [{value: row.role, label: "역할"}, {stroke: "stroke-series", value: fmt(row.requests) + "회", label: "요청"},
        {value: compact(row.input_tokens), label: "입력 토큰"}, {value: compact(row.output_tokens), label: "출력 토큰"}]));
    });
    return chart;
  }

  function responsive(draw) {
    const host = el("div", {});
    const render = () => host.replaceChildren(draw(Math.max(320, host.clientWidth || 720)));
    requestAnimationFrame(render);
    window.addEventListener("resize", render);
    return host;
  }

  function examples(report) {
    if (!report.examples.length) {
      return card("개선된 사례 예시", null, el("p", {class: "muted", text: "최초보다 점수가 오른 사례가 없습니다."}));
    }
    const block = (label, value) => el("div", {class: "row"}, el("h3", {text: label}), el("pre", {text: show(value)}));
    const cards = report.examples.map((row, index) => el("div", {class: "example" + (index >= 3 ? " hidden" : "")},
      el("div", {}, el("strong", {text: row.id}), " ", el("span", {class: "badge", text: SPLIT[row.split]}), " ",
        el("span", {class: "delta good", text: `점수 ${fmt(row.initial_score, 3)} → ${fmt(row.final_score, 3)}`})),
      block("입력", row.input), block("최초 출력", row.initial_output), block("최종 출력", row.final_output),
      row.has_expected ? block("기대값", row.expected) : null));
    const more = cards.length > 3 ? el("button", {class: "link", text: `나머지 ${cards.length - 3}건 더 보기`}) : null;
    if (more) more.addEventListener("click", () => { cards.forEach((node) => node.classList.remove("hidden")); more.remove(); });
    const improved = report.cases.filter((row) => row.change === "improved").length;
    return card("개선된 사례 예시", `점수가 오른 사례 ${improved}건 중 ${cards.length}건 · 최종 확인 사례 먼저`,
      el("div", {class: "grid examples"}, cards), more);
  }

  function pipeline(report) {
    if (!report.pipeline) return null;
    const label = {added: "추가", removed: "삭제", changed: "변경", same: "그대로"};
    const cell = (step, shape) => !step ? el("td", {class: "muted", text: "–"}) : el("td", {},
      el("span", {class: "badge", text: shape}), " ", el("span", {class: "muted", text: "← " + step.sources.join(", ")}),
      el("details", {}, el("summary", {text: "내용 보기"}), el("pre", {text: step.arg || "(빈 값)"})));
    return card("파이프라인 변화", report.pipeline.changed ? "단계 ID 기준으로 비교" : "최초 파이프라인이 그대로 유지됐습니다",
      el("div", {class: "scroll"}, el("table", {}, el("thead", {}, el("tr", {}, el("th", {text: "단계"}), el("th", {text: "변화"}),
        el("th", {text: "최초"}), el("th", {text: "최종"}))), el("tbody", {}, report.pipeline.steps.map((row) => el("tr", {},
          el("td", {text: row.id}), el("td", {}, el("span", {class: row.change === "same" ? "muted" : "yes", text: label[row.change]})),
          cell(row.before, row.before_shape), cell(row.after, row.after_shape)))))));
  }

  function targets(report) {
    if (!report.targets.length) {
      return card("수정 대상", null, el("p", {class: "muted", text: "진단에서 나온 수정 대상이 없습니다."}));
    }
    const verdict = {confirmed: "확인됨", rejected: "기각", unknown: "판단 불가", possible: "가능", impossible: "불가"};
    const rows = [...report.targets].sort((a, b) => Number(b.reflected) - Number(a.reflected) || a.round - b.round);
    const reflected = rows.filter((row) => row.reflected).length;
    return card("수정 대상", `전체 ${rows.length}건 중 ${reflected}건이 최종 파이프라인에 반영됐습니다`,
      el("div", {class: "scroll"}, el("table", {}, el("thead", {}, el("tr", {}, el("th", {class: "num", text: "회차"}), el("th", {text: "사례"}),
        el("th", {text: "수정 대상"}), el("th", {text: "단계"}), el("th", {text: "진단 판정"}), el("th", {text: "수정 여부"}),
        el("th", {text: "반영 여부"}), el("th", {text: "사유"}))), el("tbody", {}, rows.map((row) => el("tr", {},
          el("td", {class: "num", text: row.round + (row.phase ? ` (Phase ${row.phase})` : "")}), el("td", {class: "keep", text: row.case_id}),
          el("td", {class: "wide"}, el("div", {text: row.claim || row.id}),
            row.action ? el("details", {}, el("summary", {text: "수정 계획"}), el("pre", {text: row.action})) : null),
          el("td", {class: "keep", text: row.step || "–"}),
          el("td", {class: "keep", text: `${verdict[row.validity] || row.validity || "–"} · 실행 ${verdict[row.feasibility] || row.feasibility || "–"}`}),
          el("td", {class: "keep", text: row.modified_label}),
          el("td", {class: "keep"}, el("span", {class: row.reflected ? "yes" : "muted", text: row.reflected ? "✓ 반영" : "미반영"})),
          el("td", {class: "wide"}, el("span", {class: "reason", text: row.reason || "–"}))))))));
  }

  function flow(report) {
    const data = report.flow;
    const node = (title, lines, extra, changed) => el("div", {class: "node" + (changed ? " changed" : "")},
      el("div", {class: "title", text: title}), lines.map((line) => el("div", {class: "sub", text: line})), extra);
    const steps = (list) => el("div", {class: "steps", text: list.join(" → ") || "–"});
    const arrow = () => el("div", {class: "arrow", "aria-hidden": "true", text: "→"});
    const verdict = {selected: "✓ 선택", eligible: "채택 가능", regressed: "회귀로 탈락", withheld: "판정 보류",
      no_gain: "개선 없음", error: "채점 실패"};
    const parts = [node("최초 파이프라인", [], steps(data.initial_steps))];
    for (const round of data.rounds) {
      const candidates = round.candidates.map((row) => el("div", {class: "cand", title: row.reason},
        el("div", {}, el("strong", {text: row.source}), " · ", verdict[row.verdict] || row.verdict,
          row.mean_gain === null ? "" : ` · 평균 ${row.mean_gain >= 0 ? "+" : ""}${fmt(row.mean_gain, 3)}`),
        steps(row.steps)));
      parts.push(arrow(), node(`${round.round}회차${round.phase ? ` (Phase ${round.phase})` : ""} · ${round.outcome}`,
        [round.candidates.length ? `후보 ${round.candidates.length}개 비교` : "후보 없음"], candidates, round.changed));
    }
    const check = {complete: "완료", rubric_unresolved: "채점 기준 미확정", evidence_unavailable: "판정 증거 부족",
      evaluator_unverified: "평가자 불일치", budget_exhausted: "요청 한도 소진"};
    parts.push(arrow(), node("최종 검증", [check[data.final_check.status] || data.final_check.status || "아직 실행 전"], steps(data.final_steps)),
      arrow(), node("사람의 결정", [(STATUS[data.status] || [data.status])[0],
        ...report.release.decisions.map((row) => `${row.decided_at} ${row.decision}`)]));
    const versions = el("div", {class: "scroll"}, el("table", {}, el("thead", {}, el("tr", {}, el("th", {class: "num", text: "프로젝트 버전"}),
      el("th", {text: "상태"}), el("th", {text: "시작"}), el("th", {}))), el("tbody", {}, report.versions.map((row) => el("tr", {},
        el("td", {class: "num", text: "v" + row.version + (row.id === report.run.id ? " (현재)" : "")}), el("td", {}, statusChip(row.status)),
        el("td", {class: "muted", text: stamp(row.started_at)}),
        el("td", {}, row.id === report.run.id ? null : el("a", {href: "/run/" + row.id, text: "보기"})))))));
    return card("버전 흐름", "이 실행 안에서 파이프라인이 바뀐 과정과 프로젝트의 버전 이력",
      el("div", {class: "flow"}, parts), el("h3", {class: "gap", text: "프로젝트 버전 이력"}), versions);
  }

  function costCard(report) {
    const cost = report.cost;
    if (!cost.by_role.length) return null;
    const roleTable = el("div", {class: "scroll"}, el("table", {}, el("thead", {}, el("tr", {}, el("th", {text: "역할"}),
      el("th", {class: "num", text: "요청"}), el("th", {class: "num", text: "입력 토큰"}), el("th", {class: "num", text: "출력 토큰"}))),
      el("tbody", {}, cost.by_role.map((row) => el("tr", {}, el("td", {text: row.role}), el("td", {class: "num", text: fmt(row.requests)}),
        el("td", {class: "num", text: fmt(row.input_tokens)}), el("td", {class: "num", text: fmt(row.output_tokens)}))))));
    const phaseTable = el("div", {class: "scroll"}, el("table", {}, el("thead", {}, el("tr", {}, el("th", {text: "구간"}),
      el("th", {class: "num", text: "요청"}), el("th", {class: "num", text: "입력 토큰"}), el("th", {class: "num", text: "출력 토큰"}))),
      el("tbody", {}, cost.by_phase.map((row) => el("tr", {}, el("td", {text: row.phase}), el("td", {class: "num", text: fmt(row.requests)}),
        el("td", {class: "num", text: fmt(row.input_tokens)}), el("td", {class: "num", text: fmt(row.output_tokens)}))))));
    return card("수정 비용", "역할별 모델 요청 수 (많은 순)",
      withTable(responsive((width) => bars(cost.by_role, width)), roleTable), el("h3", {class: "gap", text: "구간별 사용량"}), phaseTable);
  }

  // Layer 2: why each phase stopped and what became of each proposed change of RSI's own code.
  function layer2(report) {
    const data = report.v2;
    if (!data) return null;
    const stop = {round_limit: "회차 상한", budget: "요청 한도", goal_reached: "목표 달성", no_improvement: "개선 없음",
      held: "판정 보류", nothing_to_change: "고칠 것 없음"};
    const status = {adopted: "채택", rejected: "기각", held: "보류", skipped: "건너뜀", rolled_back: "되돌림"};
    const versions = (map) => Object.entries(map || {}).map(([name, version]) => `${name} v${version}`).join(", ") || "–";
    const head = (...names) => el("thead", {}, el("tr", {}, names.map((name) => el("th", {text: name}))));
    const phases = el("div", {class: "scroll"}, el("table", {}, head("Phase", "회차", "멈춘 사유", "개발 평균 점수", "적용 정책"),
      el("tbody", {}, data.phases.map((row) => el("tr", {}, el("td", {class: "num", text: row.phase}),
        el("td", {class: "num", text: fmt(row.rounds)}), el("td", {text: stop[row.stop] || row.stop || "–"}),
        el("td", {class: "num", text: fmt(row.dev_mean_score, 3)}), el("td", {class: "keep", text: versions(row.policy_versions)}))))));
    const changes = data.changes.length ? el("div", {class: "scroll"}, el("table", {}, head("Phase", "모듈", "상태", "결과", "사유"),
      el("tbody", {}, data.changes.map((row) => el("tr", {}, el("td", {class: "num", text: row.phase}),
        el("td", {class: "keep", text: (row.module || "–") + (row.to_version === null || row.to_version === undefined ? "" : ` v${row.from_version} → v${row.to_version}`)}),
        el("td", {class: "keep", text: status[row.status] || row.status || "–"}), el("td", {class: "keep", text: row.outcome || "–"}),
        el("td", {class: "wide"}, el("span", {class: "reason", text: row.reason || "–"}))))))) :
      el("p", {class: "muted", text: "제안된 정책 변경이 없습니다."});
    return card("RSI 코드 수정 (Layer 2)", `현재 정책: ${versions(data.versions)}`, phases, el("h3", {class: "gap", text: "정책 변경"}), changes);
  }

  async function load() {
    const report = await api("/api/run/" + runId);
    document.title = `${report.run.project} v${report.run.version} · RSI 결과`;
    document.getElementById("title").textContent = `${report.run.project} · v${report.run.version}`;
    document.getElementById("status").replaceChildren(statusChip(report.run.status, report.release.blocked));
    document.getElementById("decide").classList.toggle("hidden", !report.release.can_decide);
    const notices = [];
    if (report.release.blocked) {
      notices.push(el("div", {class: "notice critical"}, el("strong", {text: "배포 보류 사유"}),
        el("ul", {}, report.release.reasons.map((reason) => el("li", {text: reason})))));
    }
    if (report.release.attention) {
      notices.push(el("div", {class: "notice"}, el("strong", {text: "사람의 확인 요청 "}), report.release.attention.reason));
    }
    if (new URLSearchParams(location.search).has("existing")) {
      notices.push(el("div", {class: "notice", text: "같은 입력과 옵션으로 이미 만든 실행이라 새로 실행하지 않고 이 실행을 열었습니다."}));
    }
    if (report.run.status === "running") {
      notices.push(el("div", {class: "notice", text: `아직 실행 중입니다 (${PHASES[report.run.phase] || report.run.phase || "시작"}). 끝난 구간까지만 표시합니다.`}));
    }
    document.getElementById("notices").replaceChildren(...notices);
    const scoreCard = report.cases.length ? card("사례별 점수 변화", null,
      el("div", {class: "legend"}, el("span", {}, el("span", {class: "key swatch-before"}), "최초"),
        el("span", {}, el("span", {class: "key swatch-after"}), "최종")),
      withTable(responsive((width) => dumbbell(report.cases, width)), caseTable(report.cases))) : null;
    content.replaceChildren(...[tiles(report), report.comparison.length ? comparison(report) : null, scoreCard, examples(report),
      pipeline(report), targets(report), flow(report), layer2(report), costCard(report)].filter(Boolean));
  }

  document.getElementById("decide").addEventListener("click", async (event) => {
    const decision = event.target.dataset.decision;
    if (!decision) return;
    const error = document.getElementById("decide-error");
    error.textContent = "";
    try {
      await api(`/api/run/${runId}/decide`, {decision});
      await load();
    } catch (problem) {
      error.textContent = problem.message;
    }
  });
  load().catch((problem) => content.replaceChildren(el("p", {class: "error", text: problem.message})));
})();
