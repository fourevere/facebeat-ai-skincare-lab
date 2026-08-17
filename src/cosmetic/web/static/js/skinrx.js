"use strict";

const SX_QUESTIONS = [
  { id: "Q0", key: "current_symptoms", title: "지금 피부에 심한 붓기·통증·진물 같은 증상이 있나요?", options: [["없음", "none"], ["가벼운 자극", "mild_irritation"], ["심한 증상", "severe"]], warn: "severe" },
  { id: "Q1", key: "reaction_history", title: "새 화장품 사용 뒤 따갑거나 붉어진 적이 있나요?", options: [["자주 있음", "frequent"], ["가끔 있음", "sometimes"], ["거의 없음", "rare"], ["모르겠음", "unknown"]] },
  { id: "Q2", key: "avoid_groups", title: "피하고 싶은 성분군을 모두 선택해 주세요.", multi: true, exclusive: ["none"], options: [["향료", "fragrance"], ["에탄올·변성알코올", "alcohol"], ["에센셜오일", "essential_oil"], ["AHA·BHA·PHA", "acid"], ["해당 없음", "none"]] },
  { id: "Q3", key: "safety_status", title: "안전을 위해 해당 상태를 모두 선택해 주세요.", multi: true, exclusive: ["none", "decline"], options: [["임신·준비·수유 중", "pregnant_or_nursing"], ["피부과 치료·시술 중", "under_dermatological_care"], ["해당 없음", "none"], ["답변하지 않음", "decline"]] },
  { id: "Q4", key: "routine_step", title: "어느 단계의 제품을 찾고 있나요?", options: [["전체 루틴", "all"], ["토너", "toner"], ["세럼", "serum"], ["보습제", "moisturizer"]] },
  { id: "Q5", key: "budget", title: "한 제품당 예산은 어느 정도인가요?", options: [["1만원 이하", "under_10000"], ["3만원 이하", "under_30000"], ["5만원 이하", "under_50000"], ["제한 없음", "no_limit"]] },
  { id: "Q6", key: "post_cleanse_feel", title: "세안 직후 피부는 어떻게 느껴지나요?", options: [["얼굴 전체가 당김", "whole_face_tight"], ["볼 부분이 당김", "cheeks_tight"], ["편안함", "comfortable"], ["모르겠음", "unknown"]] },
  { id: "Q7", key: "later_oiliness", title: "시간이 지난 뒤 유분은 어디에 생기나요?", options: [["거의 없음", "almost_none"], ["T존 위주", "t_zone"], ["얼굴 전체", "whole_face"], ["편안하거나 조금 생김", "comfortable_slight"], ["모르겠음", "unknown"]] },
];

let sxIndex = 0;
const sxAnswers = {};
const sx = (selector) => document.querySelector(selector);

function selected(question, value) {
  const answer = sxAnswers[question.key];
  return question.multi ? Array.isArray(answer) && answer.includes(value) : answer === value;
}

function choose(question, value, checked) {
  if (!question.multi) {
    sxAnswers[question.key] = value;
    return;
  }
  let values = Array.isArray(sxAnswers[question.key]) ? [...sxAnswers[question.key]] : [];
  if (checked) {
    values = question.exclusive.includes(value)
      ? [value]
      : [...values.filter((item) => !question.exclusive.includes(item)), value];
  } else {
    values = values.filter((item) => item !== value);
  }
  sxAnswers[question.key] = [...new Set(values)];
}

function renderSteps() {
  sx("#sx-steps").innerHTML = SX_QUESTIONS.map((_, index) => `<span class="sx-dot ${index < sxIndex ? "done" : ""} ${index === sxIndex ? "active" : ""}"></span>`).join("");
}

function renderFields() {
  sx("#sx-fields").innerHTML = SX_QUESTIONS.map((question) => {
    const answer = sxAnswers[question.key];
    const labels = question.options.filter(([, value]) => Array.isArray(answer) ? answer.includes(value) : answer === value).map(([label]) => label);
    return `<div class="sx-field"><span class="k">${question.id}:</span> <span class="sx-v ${labels.length ? "" : "empty"}">${labels.join(", ") || "미입력"}</span></div>`;
  }).join("");
}

function renderQuestion() {
  const question = SX_QUESTIONS[sxIndex];
  const type = question.multi ? "checkbox" : "radio";
  sx("#sx-qArea").innerHTML = `<p class="sx-eyebrow">${question.id} · SURVEY V2</p><h2 class="sx-title">${question.title}</h2><p class="sx-hint">${question.multi ? "하나 이상 선택해 주세요." : "한 항목을 선택해 주세요."}</p><div class="sx-opts">${question.options.map(([label, value]) => `<label class="sx-opt ${selected(question, value) ? "selected" : ""} ${question.warn === value ? "warnpick" : ""}"><input type="${type}" name="${question.key}" value="${value}" ${selected(question, value) ? "checked" : ""}><span>${label}</span></label>`).join("")}</div>`;
  sx("#sx-qArea").querySelectorAll("input").forEach((input) => input.addEventListener("change", () => {
    choose(question, input.value, input.checked);
    renderQuestion();
    renderFields();
  }));
  const severe = question.key === "current_symptoms" && sxAnswers.current_symptoms === "severe";
  const safety = question.key === "safety_status" && (sxAnswers.safety_status || []).some((value) => value !== "none");
  sx("#sx-alertArea").innerHTML = severe ? '<div class="sx-alert">심한 증상이 있으면 촬영과 제품 추천을 중단합니다.</div>' : safety ? '<div class="sx-alert">안전 응답은 제품 hard-filter에 적용되며 완화하지 않습니다.</div>' : "";
  renderSteps();
  sx("#sx-counter").textContent = `${sxIndex + 1} / ${SX_QUESTIONS.length}`;
  sx("#sx-prevBtn").disabled = sxIndex === 0;
  sx("#sx-nextBtn").disabled = question.multi ? !(sxAnswers[question.key] || []).length : !sxAnswers[question.key];
  sx("#sx-nextBtn").textContent = sxIndex === SX_QUESTIONS.length - 1 ? "촬영하고 분석하기" : "다음";
}

function buildSurveyPayload() {
  return {
    schema_version: "survey-response-2.0",
    current_symptoms: sxAnswers.current_symptoms,
    reaction_history: sxAnswers.reaction_history,
    avoid_groups: sxAnswers.avoid_groups,
    safety_status: sxAnswers.safety_status,
    routine_step: sxAnswers.routine_step,
    budget: sxAnswers.budget,
    post_cleanse_feel: sxAnswers.post_cleanse_feel,
    later_oiliness: sxAnswers.later_oiliness,
  };
}

sx("#sx-prevBtn").addEventListener("click", () => { if (sxIndex > 0) { sxIndex -= 1; renderQuestion(); } });
sx("#sx-nextBtn").addEventListener("click", () => {
  if (sxIndex < SX_QUESTIONS.length - 1) { sxIndex += 1; renderQuestion(); return; }
  if (!window.state.ready || !window.state.camera) { window.toast("Jetson 카메라 준비 상태를 먼저 확인해 주세요."); window.navigate("capture"); return; }
  window.startAnalysis(buildSurveyPayload());
});

window.buildSurveyPayload = buildSurveyPayload;
renderQuestion();
renderFields();
