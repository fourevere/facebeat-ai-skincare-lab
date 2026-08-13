const state = {
  screen: "home",
  category: "beauty",
  cameraReady: false,
  result: null,
  messages: [],
  chatLoading: false,
};

window.toast = null; // 아래에서 실제 toast 함수로 교체됩니다 (skinrx.js 등에서 사용).

const analysisSteps = [
  ["얼굴 및 피부 영역 감지", "눈·입술을 제외한 피부 분석 영역을 찾고 있어요"],
  ["6가지 피부 지표 분석", "수분·유분·민감도·홍조·탄력·모공을 확인해요"],
  ["화장품 성분 매칭", "피부 고민에 도움 되는 성분과 제품을 비교해요"],
  ["AI 코칭 리포트 생성", "Ollama AI가 오늘의 관리법을 정리하고 있어요"],
];

const qs = (selector) => document.querySelector(selector);
const qsa = (selector) => [...document.querySelectorAll(selector)];

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>'"]/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;" }[char]));
}

function toast(message) {
  const element = qs("#toast");
  element.textContent = message;
  element.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => element.classList.remove("show"), 2300);
}

function showScreen(screen, targetId = null) {
  state.screen = screen;
  qsa(".screen-page").forEach((page) => { page.hidden = page.dataset.screen !== screen; });
  qs("#app").className = `app screen-${screen}`;
  qsa(".main-nav button").forEach((button) => {
    const nav = button.dataset.nav;
    const active = nav === screen || (screen === "result" && nav === targetId);
    button.classList.toggle("active", active);
  });
  window.scrollTo({ top: 0, behavior: "smooth" });
  if (targetId) setTimeout(() => document.getElementById(targetId)?.scrollIntoView({ behavior: "smooth", block: "start" }), 100);
  document.dispatchEvent(new CustomEvent("app:screenchange", { detail: { screen } }));
}

const CATEGORY_NAVS = {
  beauty: [
    { id: "home", label: "홈" },
    { id: "capture", label: "촬영하기" },
    { id: "skin-rx", label: "설문" },
    { id: "recommendations", label: "맞춤 추천" },
    { id: "ai-chat", label: "AI 상담" },
  ],
  game: [
    { id: "pet-home", label: "피부요정" },
  ],
};
const CATEGORY_DEFAULT_SCREEN = { beauty: "home", game: "pet-home" };
const CATEGORY_CTA = {
  beauty: { label: "무료 분석 시작", nav: "capture" },
  game: { label: "피부요정 만나기", nav: "pet-home" },
};

function renderCategoryNav(category) {
  const nav = qs("#main-nav");
  nav.innerHTML = CATEGORY_NAVS[category].map((item) =>
    `<button type="button" data-nav="${item.id}">${item.label}</button>`
  ).join("");
  nav.querySelectorAll("[data-nav]").forEach((button) => button.addEventListener("click", () => navigate(button.dataset.nav)));
  const cta = qs(".header-cta");
  if (cta) {
    cta.textContent = CATEGORY_CTA[category].label;
    cta.dataset.nav = CATEGORY_CTA[category].nav;
  }
}

function switchCategory(category) {
  if (state.category === category) return;
  state.category = category;
  qsa(".category-switch button").forEach((btn) => btn.classList.toggle("active", btn.dataset.category === category));
  renderCategoryNav(category);
  navigate(CATEGORY_DEFAULT_SCREEN[category]);
}

function navigate(target) {
  if (target === "home") return showScreen("home");
  if (target === "capture") {
    resetCapture();
    return showScreen("capture");
  }
  if (target === "recommendations" || target === "ai-chat") {
    if (!state.result) {
      toast("피부 분석을 먼저 진행해 주세요.");
      showScreen("capture");
      return;
    }
    showScreen("result", target);
  }
  if (target === "pet-home") return showScreen("pet-home");
  if (target === "skin-rx") return showScreen("skin-rx");
}

function resetCapture() {
  qs("#analysis-error").textContent = "";
  if (state.cameraReady) return;
  qs("#camera-button").textContent = "카메라 연결하기";
}

async function connectCamera() {
  const button = qs("#camera-button");
  button.disabled = true;
  button.textContent = "카메라 확인 중...";
  const error = qs("#camera-error");
  error.hidden = true;
  try {
    const response = await fetch("/api/camera-status", { cache: "no-store" });
    const data = await response.json();
    if (!response.ok || !data.opened) throw new Error(data.error || "카메라를 열 수 없습니다.");
    qs("#camera-stream").src = `/video_feed?t=${Date.now()}`;
    qs("#camera-view").classList.add("live");
    qs("#camera-placeholder").hidden = true;
    qs("#face-guide").hidden = false;
    qs("#camera-dot").classList.add("online");
    qs("#camera-status").textContent = "LIVE · 촬영 준비 완료";
    state.cameraReady = true;
    button.textContent = "다음: 설문 작성하기";
  } catch (exception) {
    error.textContent = `${exception.message} CAMERA_SOURCE 값을 확인하거나 샘플 데이터로 화면을 체험하세요.`;
    error.hidden = false;
    button.textContent = "다시 연결하기";
  } finally {
    button.disabled = false;
  }
}

function renderAnalysisSteps(current) {
  qs("#analysis-list").innerHTML = analysisSteps.map(([label, detail], index) => {
    const mode = index < current ? "complete" : index === current ? "current" : "";
    const number = index < current ? "✓" : index + 1;
    return `<div class="analysis-item ${mode}"><span>${number}</span><div><b>${label}</b><p>${detail}</p></div>${index === current ? '<i class="loading-ring"></i>' : ""}</div>`;
  }).join("");
}

async function startAnalysis(sample = false, survey = null) {
  showScreen("analyzing");
  renderAnalysisSteps(0);
  const progressNumber = qs("#progress-number");
  const progressBar = qs("#progress-bar");
  let progress = 3;
  let currentStep = 0;
  progressNumber.textContent = progress;
  progressBar.style.width = `${progress}%`;
  const timer = setInterval(() => {
    progress = Math.min(progress + Math.ceil(Math.random() * 6), 94);
    currentStep = Math.min(Math.floor(progress / 25), 3);
    progressNumber.textContent = progress;
    progressBar.style.width = `${progress}%`;
    renderAnalysisSteps(currentStep);
  }, 250);

  try {
    const response = await fetch(`/api/analyze${sample ? "?sample=1" : ""}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ survey }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "분석에 실패했습니다.");
    state.result = result;
    state.messages = [{ role: "assistant", content: result.initial_message }];
    progress = 100;
    progressNumber.textContent = "100";
    progressBar.style.width = "100%";
    renderAnalysisSteps(4);
    renderResult(result);
    setTimeout(() => showScreen("result"), 350);
  } catch (exception) {
    qs("#analysis-error").textContent = exception.message;
    toast("분석에 실패했습니다. 카메라와 모델 설정을 확인해 주세요.");
    setTimeout(() => showScreen("capture"), 1300);
  } finally {
    clearInterval(timer);
  }
}

function renderResult(result) {
  qs("#analysis-date").textContent = new Date(result.created_at).toLocaleString("ko-KR", { dateStyle: "medium", timeStyle: "short" });
  qs("#confidence").textContent = `${result.confidence}%`;
  qs("#skin-type").innerHTML = `${escapeHtml(result.skin_type_prefix || "오늘은")}<br><em>${escapeHtml(result.skin_type)}</em>`;
  qs("#skin-summary").textContent = result.summary;
  qs("#coach-tip").textContent = result.coach_tip;
  qs("#chat-context").textContent = result.chat_context;
  qsa("[data-result-label]").forEach((label) => { label.textContent = label.dataset.resultLabel === "chat" ? "상담 이어가기 →" : "추천 보기 →"; });

  const severityBanner = qs("#severity-banner");
  severityBanner.hidden = !result.severity_alert;

  const surveyBox = qs("#survey-summary");
  if (result.survey) {
    const rows = [
      ["회피 성분", (result.survey.avoid_groups || []).join(", ")],
      ["고민 우선순위", (result.survey.concern_priority || []).join(", ")],
      ["예산", result.survey.budget_max],
      ["세안 습관", result.survey.cleansing_step],
    ].filter(([, value]) => value);
    surveyBox.innerHTML = rows.length
      ? `<b>설문 반영 내용</b><div class="survey-summary-tags">${rows.map(([k, v]) => `<span><em>${escapeHtml(k)}</em>${escapeHtml(v)}</span>`).join("")}</div>`
      : "";
    surveyBox.hidden = rows.length === 0;
  } else {
    surveyBox.hidden = true;
  }

  const imageUrl = result.image_url ? `${result.image_url}?t=${Date.now()}` : "";
  const resultImage = qs("#result-image");
  const scanImage = qs("#scan-image");
  if (imageUrl) {
    resultImage.src = imageUrl;
    resultImage.hidden = false;
    qs("#result-sample").hidden = true;
    scanImage.src = imageUrl;
    scanImage.hidden = false;
    qs("#scan-sample").hidden = true;
  } else {
    resultImage.hidden = true;
    qs("#result-sample").hidden = false;
    scanImage.hidden = true;
    qs("#scan-sample").hidden = false;
  }

  qs("#metric-grid").innerHTML = result.metrics.map((metric) => `<div class="metric-card"><div><b>${escapeHtml(metric.name)}</b><span class="${escapeHtml(metric.level)}">${escapeHtml(metric.status)}</span></div><strong>${Number(metric.value)}<small>/100</small></strong><div class="metric-track"><i class="${escapeHtml(metric.level)}" style="width:${Number(metric.value)}%"></i></div></div>`).join("");

  qs("#product-list").innerHTML = result.products.length
    ? result.products.map((product, index) => `<article class="product-card"><div class="product-rank"><b>0${index + 1}</b><span>BEST</span></div><div class="product-pack ${escapeHtml(product.pack)}"><i></i></div><div class="product-copy"><small>${escapeHtml(product.category)} · ${escapeHtml(product.brand)}</small><h3>${escapeHtml(product.name)}</h3><div class="tag-row">${product.tags.map((tag) => `<span>#${escapeHtml(tag)}</span>`).join("")}</div><p>${escapeHtml(product.reason)}</p></div><div class="match-score"><span>적합도</span><b>${Number(product.score)}%</b><button type="button">상세 보기 →</button></div></article>`).join("")
    : `<p class="empty-products">${result.severity_alert ? "지금은 추천 대신 피부과 상담을 권장드려요." : "조건에 맞는 제품이 없어요. 회피 성분 선택을 다시 확인해 보세요."}</p>`;
  renderMessages();
}

function renderMessages(typing = false) {
  const box = qs("#chat-messages");
  box.innerHTML = state.messages.map((message) => `<div class="message ${message.role}"><span>${message.role === "assistant" ? "AI" : "나"}</span><p>${escapeHtml(message.content)}</p></div>`).join("");
  if (typing) box.insertAdjacentHTML("beforeend", '<div class="message assistant"><span>AI</span><p class="typing"><i></i><i></i><i></i></p></div>');
  box.scrollTop = box.scrollHeight;
}

async function askAI(question) {
  const value = String(question || "").trim();
  if (!value || state.chatLoading || !state.result) return;
  state.messages.push({ role: "user", content: value });
  const history = state.messages.slice(0, -1);
  state.chatLoading = true;
  qs("#chat-input").value = "";
  renderMessages(true);
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ analysis_id: state.result.analysis_id, message: value, history }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "AI 응답을 가져오지 못했습니다.");
    state.messages.push({ role: "assistant", content: data.message });
    qs("#provider-label").textContent = data.provider === "ollama" ? "LOCAL AI" : "DEMO AI";
  } catch (exception) {
    state.messages.push({ role: "assistant", content: `AI 연결을 확인해 주세요. ${exception.message}` });
  } finally {
    state.chatLoading = false;
    renderMessages();
  }
}

qsa("[data-nav]").forEach((button) => button.addEventListener("click", () => navigate(button.dataset.nav)));
qsa("[data-scroll]").forEach((button) => button.addEventListener("click", () => document.getElementById(button.dataset.scroll)?.scrollIntoView({ behavior: "smooth" })));
qsa(".category-switch button").forEach((button) => button.addEventListener("click", () => switchCategory(button.dataset.category)));
window.toast = toast;
renderCategoryNav(state.category);
qs(`#main-nav [data-nav="${state.screen}"]`)?.classList.add("active");
qs("#camera-button").addEventListener("click", () => state.cameraReady ? navigate("skin-rx") : connectCamera());
qs("#sample-button").addEventListener("click", () => startAnalysis(true));
qs("#chat-form").addEventListener("submit", (event) => { event.preventDefault(); askAI(qs("#chat-input").value); });
qs("#chat-input").addEventListener("keydown", (event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); askAI(event.currentTarget.value); } });
qsa(".quick-questions button").forEach((button) => button.addEventListener("click", () => askAI(button.textContent)));
renderAnalysisSteps(0);
