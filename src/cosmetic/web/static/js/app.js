"use strict";

const state = { screen: "home", category: "beauty", result: null, followUp: null, ready: false, camera: false, busy: false };
const qs = (selector) => document.querySelector(selector);
const qsa = (selector) => Array.from(document.querySelectorAll(selector));
const NAV = {
  beauty: [{ id: "home", label: "홈" }, { id: "capture", label: "피부 분석" }, { id: "skin-rx", label: "안전 설문" }, { id: "result", label: "추천 결과" }],
  game: [{ id: "pet-home", label: "피부요정" }],
};

function escapeHtml(value) {
  const div = document.createElement("div");
  div.textContent = value == null ? "" : String(value);
  return div.innerHTML;
}

function safeUrl(value) {
  try {
    const url = new URL(value, window.location.origin);
    return ["http:", "https:"].includes(url.protocol) ? url.href : "#";
  } catch (_error) { return "#"; }
}

function toast(message) {
  const box = qs("#toast");
  box.textContent = message;
  box.classList.add("show");
  window.setTimeout(() => box.classList.remove("show"), 2200);
}

function renderNav() {
  const nav = qs("#main-nav");
  nav.innerHTML = NAV[state.category].map((item) => `<button type="button" data-nav="${item.id}">${item.label}</button>`).join("");
  nav.querySelectorAll("[data-nav]").forEach((button) => button.addEventListener("click", () => navigate(button.dataset.nav)));
}

function showScreen(screen) {
  state.screen = screen;
  qsa(".screen-page").forEach((page) => { page.hidden = page.dataset.screen !== screen; });
  qs("#app").className = `app screen-${screen}`;
  qsa("#main-nav [data-nav]").forEach((button) => button.classList.toggle("active", button.dataset.nav === screen));
  document.dispatchEvent(new CustomEvent("app:screenchange", { detail: { screen } }));
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function navigate(target) {
  if (target === "result" && !state.result) { toast("분석을 먼저 완료해 주세요."); return; }
  if (target === "pet-home") switchCategory("game", false);
  else if (["home", "capture", "skin-rx", "result"].includes(target)) switchCategory("beauty", false);
  showScreen(target);
}

function switchCategory(category, move = true) {
  state.category = category === "game" ? "game" : "beauty";
  qsa("[data-category]").forEach((button) => button.classList.toggle("active", button.dataset.category === state.category));
  renderNav();
  if (move) showScreen(state.category === "game" ? "pet-home" : "home");
}

function cameraStatus(message, kind = "") {
  const status = qs("#camera-status");
  status.textContent = message;
  status.className = `camera-status ${kind}`;
  qs("#camera-dot").classList.toggle("online", kind === "online");
  qs("#camera-button").disabled = !(state.ready && state.camera) || state.busy;
}

async function checkHealth() {
  try {
    const response = await fetch("/api/health", { cache: "no-store" });
    const body = await response.json();
    state.ready = response.ok && body.status === "ok" && body.runtime_ready === true;
    cameraStatus(state.ready && state.camera ? "Jetson·카메라 준비됨" : "카메라 스트림 확인 중", state.ready && state.camera ? "online" : "");
  } catch (_error) {
    state.ready = false;
    cameraStatus("Jetson 연결 오류", "error");
  }
}

const REASONS = {
  photo_capture_quality_below_threshold: "사진 품질이 기준보다 낮습니다.", blur: "사진이 흐립니다. 잠시 움직이지 마세요.",
  underexposed: "얼굴이 너무 어둡습니다.", overexposed: "얼굴이 너무 밝습니다.", face_too_small: "카메라에 조금 더 가까이 와 주세요.",
  face_not_centered: "얼굴을 가이드 중앙에 맞춰 주세요.", occluded: "얼굴을 가리는 물체를 치워 주세요.", unaligned: "정면 얼굴을 확인하지 못했습니다.",
  insufficient_frames: "분석할 프레임이 부족합니다.", severe_current_symptoms: "심한 증상 때문에 추천을 중단했습니다.",
  safety_answer_required: "안전 확인 응답이 필요합니다.", busy: "다른 분석을 처리하고 있습니다.",
};

function showMessage(result) {
  const copies = {
    retake: ["↻", "사진을 다시 찍어 주세요", "품질 기준을 통과하지 못했습니다"],
    blocked: ["!", "안전을 먼저 확인해 주세요", "지금은 제품을 추천하지 않습니다"],
    no_candidates: ["0", "조건을 유지했습니다", "추천 가능한 제품이 없습니다"],
    busy: ["…", "잠시 기다려 주세요", "다른 분석이 진행 중입니다"],
    error: ["!", "처리 중 문제가 생겼습니다", "분석을 완료하지 못했습니다"],
  };
  const copy = copies[result.status] || copies.error;
  qs("#message-icon").textContent = copy[0];
  qs("#message-kicker").textContent = copy[1];
  qs("#message-title").textContent = copy[2];
  qs("#message-body").textContent = result.message || "안내를 확인한 뒤 다시 시도해 주세요.";
  qs("#message-reasons").innerHTML = (result.reasons || result.warnings || []).map((reason) => `<li>${escapeHtml(REASONS[reason] || reason)}</li>`).join("");
  showScreen("message");
}

function metricCard(label, value) {
  const percent = Math.round(Number(value) * 100);
  return `<div class="metric-card"><div><b>${label}</b><span>모델 요약</span></div><strong>${percent}<small>/100</small></strong><div class="metric-track"><i class="good" style="width:${percent}%"></i></div></div>`;
}

function evidenceDetails(product) {
  const blocks = (product.evidence || []).map((item) => {
    const limits = (item.limitations || []).map((value) => `<li>${escapeHtml(value)}</li>`).join("");
    const sources = (item.source_urls || []).map((url) => `<li><a href="${safeUrl(url)}" target="_blank" rel="noopener noreferrer">근거 원문</a></li>`).join("");
    return `<details><summary>${escapeHtml(item.ingredient_name)} 근거 상세</summary><p>${escapeHtml(item.summary_ko)}</p><ul>${limits}${sources}</ul></details>`;
  });
  return blocks.join("");
}

function productCard(product) {
  const image = product.image_url
    ? `<img src="${safeUrl(product.image_url)}" alt="${escapeHtml(product.name)} 제품 이미지" loading="lazy" referrerpolicy="no-referrer">`
    : "<span>이미지 없음</span>";
  const reasons = (product.explanation_ko || []).map((value) => `<p>${escapeHtml(value)}</p>`).join("");
  const date = new Date(product.price_observed_at).toLocaleDateString("ko-KR");
  const questions = state.followUp ? `<div class="follow-up" data-product-id="${escapeHtml(product.product_id)}"><b>이 상품 더 확인하기</b><div><button type="button" data-question-id="why_recommended">왜 추천?</button><button type="button" data-question-id="evidence_detail">근거 요약</button><button type="button" data-question-id="limitations">근거 한계</button><button type="button" data-question-id="price_observed">관측 가격</button></div><p class="follow-up-answer" aria-live="polite"></p></div>` : "";
  return `<article class="product-card"><div class="product-rank"><b>0${Number(product.rank)}</b><span>TOP</span></div><div class="product-pack product-image">${image}</div><div class="product-copy"><small>${escapeHtml(product.category)} · ${escapeHtml(product.brand)}</small><h3>${escapeHtml(product.name)}</h3>${reasons}${evidenceDetails(product)}${questions}</div><div class="match-score"><span>추천 점수</span><b>${Number(product.score).toFixed(3)}</b><small>${escapeHtml(date)} 관측<br>${Number(product.price).toLocaleString("ko-KR")}원</small><a href="${safeUrl(product.url)}" target="_blank" rel="noopener noreferrer">상품 확인 →</a></div></article>`;
}

async function askFollowUp(container, questionId) {
  const answer = container.querySelector(".follow-up-answer");
  answer.textContent = "확인 중…";
  try {
    const response = await fetch("/api/explanation/follow-up", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ context_token: state.followUp.context_token, product_id: container.dataset.productId, question_id: questionId }),
    });
    const result = await response.json();
    answer.textContent = response.ok ? result.answer_ko.join(" ") : result.message;
  } catch (_error) { answer.textContent = "후속 근거를 불러오지 못했습니다."; }
}

function renderResult(result) {
  const summary = result.photo_summary || {};
  const metrics = [["사진 품질", summary.image_quality], ["유분 경향", summary.oiliness], ["여드름 경향", summary.acne]];
  qs("#metric-grid").innerHTML = metrics.filter(([, value]) => typeof value === "number").map(([label, value]) => metricCard(label, value)).join("");
  state.followUp = result.follow_up_context || null;
  qs("#product-list").innerHTML = result.items.map(productCard).join("");
  qsa("#product-list .product-image img").forEach((image) => image.addEventListener("error", () => {
    const fallback = document.createElement("span");
    fallback.textContent = "이미지 없음";
    image.replaceWith(fallback);
  }, { once: true }));
  qsa("#product-list [data-question-id]").forEach((button) => button.addEventListener("click", () => askFollowUp(button.closest(".follow-up"), button.dataset.questionId)));
  qs("#notice-list").innerHTML = (result.notices || []).map((value) => `<li>${escapeHtml(value)}</li>`).join("");
  qsa("[data-result-label]").forEach((label) => { label.textContent = "추천 보기 →"; });
  state.result = result;
  showScreen("result");
}

async function startAnalysis(survey) {
  if (state.busy) return;
  state.busy = true;
  qs("#camera-button").disabled = true;
  showScreen("analyzing");
  try {
    const response = await fetch("/api/analyze", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ survey }) });
    const result = await response.json().catch(() => ({ status: "error" }));
    if (result.status === "ready" && Array.isArray(result.items) && result.items.length) renderResult(result);
    else showMessage(result);
  } catch (_error) {
    showMessage({ status: "error", message: "Jetson 서버에 연결할 수 없습니다." });
  } finally {
    state.busy = false;
    qs("#camera-button").disabled = !(state.ready && state.camera);
  }
}

qsa("[data-nav]").forEach((button) => button.addEventListener("click", () => navigate(button.dataset.nav)));
qsa("[data-category]").forEach((button) => button.addEventListener("click", () => switchCategory(button.dataset.category)));
qsa("[data-scroll]").forEach((button) => button.addEventListener("click", () => qs(`#${button.dataset.scroll}`)?.scrollIntoView({ behavior: "smooth" })));
qs("#camera-button").addEventListener("click", () => navigate("skin-rx"));
qs("#camera-stream").addEventListener("load", () => { state.camera = true; qs("#camera-view").classList.add("live"); qs("#camera-placeholder").hidden = true; cameraStatus(state.ready ? "Jetson·카메라 준비됨" : "카메라 연결됨", state.ready ? "online" : ""); });
qs("#camera-stream").addEventListener("error", () => { state.camera = false; qs("#camera-view").classList.remove("live"); qs("#camera-placeholder").hidden = false; cameraStatus("카메라 확인 필요", "error"); });

Object.assign(window, { state, navigate, switchCategory, startAnalysis, toast });
renderNav();
showScreen("home");
checkHealth();
