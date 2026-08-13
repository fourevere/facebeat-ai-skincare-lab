/* 피부 처방전 설문 (Q0~Q8) — '게임' 카테고리 안의 스킨 Rx 화면 */

const SX_QUESTIONS = [
  {
    id: "Q0", key: "severity", eyebrow: "Q0 · 안전 확인", multi: false,
    title: "현재 얼굴에 심한 붉어짐, 붓기, 통증, 물집·진물, 넓게 번지는 발진이 있나요?",
    hint: "심한 증상이 있으면 제품 추천 대신 피부과 상담을 권해드려요.",
    options: ["없음", "가벼운 자극", "심한 증상"],
    warnValue: "심한 증상",
  },
  {
    id: "Q1", key: "sensitivity_raw", eyebrow: "Q1 · 반응성", multi: false,
    title: "새 스킨케어 제품 사용 후 따가움·화끈거림·가려움·붉어짐이 반복된 적이 있나요?",
    options: ["자주", "가끔", "거의 없음", "잘 모름"],
  },
  {
    id: "Q2", key: "avoid_groups", eyebrow: "Q2 · 회피 성분", multi: true, exclusive: "없음",
    title: "경험상 피하고 싶은 제품 특성이 있나요?",
    hint: "해당되는 항목을 모두 선택해 주세요.",
    options: ["향료", "에탄올·변성알코올", "에센셜오일", "AHA·BHA·PHA", "없음", "기타 확인 성분"],
  },
  {
    id: "Q3", key: "safety_flags", eyebrow: "Q3 · 안전 하드 제외", multi: true, exclusive: ["해당 없음", "답변하지 않음"],
    title: "안전을 위해 해당 항목을 모두 선택해 주세요.",
    options: ["임신", "임신 준비·수유", "피부과 치료·시술·처방약 사용", "해당 없음", "답변하지 않음"],
  },
  {
    id: "Q4", key: "categories", eyebrow: "Q4 · 추천 카테고리", multi: true,
    title: "어떤 제품을 추천받고 싶나요?",
    options: ["토너", "세럼·앰플", "크림·로션", "전체 루틴"],
  },
  {
    id: "Q5", key: "budget_max", eyebrow: "Q5 · 예산", multi: false,
    title: "한 제품당 최대 예산은 얼마인가요?",
    options: ["1만원", "3만원", "5만원 이하", "상관없음"],
  },
  {
    id: "Q6", key: "cleansing_step", eyebrow: "Q6 · 세안 습관", multi: false,
    title: "현재 세안 방식은 어떻게 되나요?",
    options: ["클렌징오일·밤 → 폼클렌저 이중세안", "폼클렌저만", "저자극 약산성 클렌저", "물세안·거의 안 함", "스크럽·필링 세안제 사용"],
  },
  {
    id: "Q7", key: "cleansing_feedback", eyebrow: "Q7 · 세안 후 상태", multi: false,
    title: "세안 후 피부 상태는 어떤가요?",
    options: ["당김·건조함", "적당함", "번들거림·유분 남음", "따가움·자극감"],
  },
  {
    id: "Q8", key: "concern_priority", eyebrow: "Q8 · 고민 우선순위", multi: true, maxPick: 2,
    title: "현재 가장 신경 쓰이는 피부 고민은 무엇인가요?",
    hint: "최대 2개까지 선택해 주세요.",
    options: ["색소침착·기미·칙칙함", "모공", "주름", "여드름·뾰루지", "붉어짐·홍조", "과각질·악건성", "피부처짐·탄력저하", "민감성·자극감", "잘 모름"],
  },
];

let sxIdx = 0;
const sxAnswers = {};
const sxQs = (sel) => document.querySelector(sel);

function sxComputeSensitivity(v) {
  if (v === "자주") return 1.0;
  if (v === "가끔") return 0.5;
  if (v === "거의 없음") return 0.0;
  if (v === "잘 모름") return 0.5;
  return null;
}

function sxRenderSteps() {
  const el = sxQs("#sx-steps");
  if (!el) return;
  el.innerHTML = "";
  SX_QUESTIONS.forEach((q, i) => {
    const d = document.createElement("div");
    d.className = "sx-dot" + (i < sxIdx ? " done" : "") + (i === sxIdx ? " active" : "");
    el.appendChild(d);
  });
}

function sxToggleOption(q, opt) {
  if (!q.multi) {
    sxAnswers[q.key] = opt;
  } else {
    let cur = sxAnswers[q.key] || [];
    const exclusiveList = Array.isArray(q.exclusive) ? q.exclusive : (q.exclusive ? [q.exclusive] : []);
    if (exclusiveList.includes(opt)) {
      cur = cur.includes(opt) ? [] : [opt];
    } else {
      cur = cur.filter((x) => !exclusiveList.includes(x));
      if (cur.includes(opt)) {
        cur = cur.filter((x) => x !== opt);
      } else {
        if (q.maxPick && cur.length >= q.maxPick) cur = cur.slice(1);
        cur.push(opt);
      }
    }
    sxAnswers[q.key] = cur;
  }
  sxRenderQuestion();
  sxRenderFields();
}

function sxRenderQuestion() {
  const q = SX_QUESTIONS[sxIdx];
  const area = sxQs("#sx-qArea");
  if (!area) return;
  const cur = sxAnswers[q.key];
  area.innerHTML = `
    <div class="sx-eyebrow">${q.eyebrow}</div>
    <div class="sx-title">${q.title}</div>
    ${q.hint ? `<div class="sx-hint">${q.hint}</div>` : ""}
    <div class="sx-opts">
      ${q.options.map((o) => {
        const selected = q.multi ? (cur || []).includes(o) : cur === o;
        const isWarn = q.warnValue === o;
        return `<label class="sx-opt ${selected ? "selected" : ""} ${isWarn ? "warnpick" : ""}" data-opt="${o}">
          <input type="${q.multi ? "checkbox" : "radio"}" ${selected ? "checked" : ""} />
          <span>${o}</span>
        </label>`;
      }).join("")}
    </div>`;
  area.querySelectorAll(".sx-opt").forEach((elm) => {
    elm.addEventListener("click", (e) => { e.preventDefault(); sxToggleOption(q, elm.dataset.opt); });
  });

  const alertArea = sxQs("#sx-alertArea");
  if (alertArea) {
    alertArea.innerHTML = "";
    if (q.id === "Q0" && sxAnswers.severity === "심한 증상") {
      alertArea.innerHTML = `<div class="sx-alert">⚠ 심한 증상이 확인되어 제품 추천을 중단하고 피부과 상담을 권장합니다. 이후 설문도 참고용으로만 진행됩니다.</div>`;
    }
    if (q.id === "Q3" && (sxAnswers.safety_flags || []).some((v) => ["임신", "임신 준비·수유", "피부과 치료·시술·처방약 사용"].includes(v))) {
      alertArea.innerHTML = `<div class="sx-alert">⚠ 해당 항목은 안전을 위해 관련 성분이 하드 제외됩니다 (예: 레티노이드, 고농도 산 성분 등).</div>`;
    }
  }

  sxRenderSteps();
  sxQs("#sx-counter").textContent = `${sxIdx + 1} / ${SX_QUESTIONS.length}`;
  sxQs("#sx-prevBtn").disabled = sxIdx === 0;
  const isAnswered = q.multi ? (sxAnswers[q.key] && sxAnswers[q.key].length > 0) : !!sxAnswers[q.key];
  const nextBtn = sxQs("#sx-nextBtn");
  nextBtn.disabled = !isAnswered;
  nextBtn.textContent = sxIdx === SX_QUESTIONS.length - 1 ? "완료" : "다음";
}

function sxRenderFields() {
  const wrap = sxQs("#sx-fields");
  if (!wrap) return;
  const fmt = (v, warn = false) => {
    if (v === undefined || v === null || (Array.isArray(v) && v.length === 0)) return `<span class="sx-v empty">미입력</span>`;
    const text = Array.isArray(v) ? v.join(", ") : v;
    return `<span class="sx-v ${warn ? "warn" : ""}">${text}</span>`;
  };
  const rows = [];
  rows.push(["severity", sxAnswers.severity, sxAnswers.severity === "심한 증상"]);
  const sens = sxComputeSensitivity(sxAnswers.sensitivity_raw);
  rows.push(["sensitivity", sens === null ? undefined : sens, false]);
  rows.push(["avoid_groups", sxAnswers.avoid_groups, false]);
  rows.push(["safety_flags", sxAnswers.safety_flags, (sxAnswers.safety_flags || []).some((v) => v !== "해당 없음" && v !== "답변하지 않음")]);
  rows.push(["categories", sxAnswers.categories, false]);
  rows.push(["budget_max", sxAnswers.budget_max, false]);
  rows.push(["cleansing_step", sxAnswers.cleansing_step, false]);
  rows.push(["cleansing_feedback", sxAnswers.cleansing_feedback, false]);
  rows.push(["concern_priority", sxAnswers.concern_priority, false]);
  wrap.innerHTML = rows.map(([k, v, warn]) => `<div class="sx-field"><span class="k">${k}:</span> ${fmt(v, warn)}</div>`).join("");
}

function sxBuildJSON() {
  return {
    severity: sxAnswers.severity || null,
    sensitivity: sxComputeSensitivity(sxAnswers.sensitivity_raw),
    avoid_groups: sxAnswers.avoid_groups || [],
    safety_flags: sxAnswers.safety_flags || [],
    categories: sxAnswers.categories || [],
    budget_max: sxAnswers.budget_max || null,
    cleansing_step: sxAnswers.cleansing_step || null,
    cleansing_feedback: sxAnswers.cleansing_feedback || null,
    concern_priority: sxAnswers.concern_priority || [],
  };
}

function sxInit() {
  if (!sxQs("#sx-qArea")) return; // 화면이 없으면 초기화하지 않음
  sxQs("#sx-prevBtn").addEventListener("click", () => { if (sxIdx > 0) { sxIdx--; sxRenderQuestion(); } });
  sxQs("#sx-nextBtn").addEventListener("click", () => {
    if (sxIdx < SX_QUESTIONS.length - 1) { sxIdx++; sxRenderQuestion(); }
    else if (window.startAnalysis) {
      const useSample = !window.state || !window.state.cameraReady;
      window.startAnalysis(useSample, sxBuildJSON());
    }
  });
  sxQs("#sx-copyBtn").addEventListener("click", () => {
    const json = JSON.stringify(sxBuildJSON(), null, 2);
    navigator.clipboard.writeText(json).then(() => {
      const btn = sxQs("#sx-copyBtn");
      const orig = btn.textContent;
      btn.textContent = "복사됨 ✓";
      setTimeout(() => (btn.textContent = orig), 1400);
    }).catch(() => prompt("아래 내용을 복사하세요:", json));
  });
  sxRenderQuestion();
  sxRenderFields();
}

sxInit();
