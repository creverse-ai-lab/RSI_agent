"use strict";
// Every value shown comes from a run record or a model, so it is inserted as text, never as markup.
function el(tag, attrs, ...children) {
  const node = document.createElementNS(tag === "svg" || el.svg ? "http://www.w3.org/2000/svg" : "http://www.w3.org/1999/xhtml", tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "text") node.textContent = value;
    else if (key === "class") node.setAttribute("class", value);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return node;
}
function svg(tag, attrs, ...children) {
  el.svg = true;
  try { return el(tag, attrs, ...children); } finally { el.svg = false; }
}
const TOKEN = document.querySelector('meta[name="rsi-token"]').content;
async function api(path, body) {
  const options = body === undefined ? {} : {method: "POST", body: JSON.stringify(body),
    headers: {"Content-Type": "application/json", "X-RSI-Token": TOKEN}};
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}
function fmt(value, digits) {
  if (value === null || value === undefined) return "–";
  if (typeof value !== "number") return String(value);
  if (digits === 0 || Number.isInteger(value)) return Math.round(value).toLocaleString("ko-KR");
  return value.toLocaleString("ko-KR", {maximumFractionDigits: digits === undefined ? 3 : digits});
}
function compact(value) {
  if (value === null || value === undefined) return "–";
  if (value >= 1e6) return (value / 1e6).toFixed(1) + "M";
  if (value >= 1e4) return (value / 1e3).toFixed(1) + "K";
  return Math.round(value).toLocaleString("ko-KR");
}
function stamp(text) {
  return text ? text.replace("T", " ").replace("Z", "") : "–";
}
function show(value) {
  return typeof value === "string" ? value : JSON.stringify(value, null, 2);
}
const STATUS = {
  running: ["실행 중", ""], pending: ["승인 대기", "warning"], held: ["보류", "warning"], approved: ["승인됨", "good"],
  rejected: ["반려됨", "critical"], superseded: ["새 실행으로 대체됨", ""], search_failed: ["역할 탐색 실패", "critical"],
};
function statusChip(status, blocked) {
  const [label, tone] = STATUS[status] || [status, ""];
  const icon = {good: "✓ ", warning: "⏸ ", critical: "✕ "}[tone] || "";
  const chip = el("span", {class: "chip " + tone}, el("span", {class: "dot"}), icon + label);
  return blocked && status !== "approved"
    ? el("span", {}, chip, " ", el("span", {class: "chip critical"}, el("span", {class: "dot"}), "✕ 배포 보류 사유 있음")) : chip;
}
const PHASES = {specify: "평가 명세 작성", axis_review: "평가 축 검수", baseline: "기준 실행", learn_checks: "회귀 검사 학습", swarm: "사례 진단", compare: "후보 비교", compose: "수정 합성",
  redesign: "전체 재설계", few_shot: "예시 부착", step_search: "단계 지시문 탐색", audit_rubric: "채점 기준 점검",
  rescore: "재채점", verify_evaluator: "평가자 검증", select: "후보 선택", held_diagnostics: "보류 진단",
  finalize: "최종 검증", freeze_pool: "출력 동결", pool_select: "선별 점검", generate_controls: "대조 사례 생성",
  score_controls: "대조 사례 채점", pool_audit: "선별 감사", review: "검토 대기", rsi_model_search: "역할 모델 탐색"};
