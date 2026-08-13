/* 피부요정(다마고치) — 사이트 전체에서 보이는 플로팅 위젯 + 게임 홈 화면 + 페이스요가 */

const SRC_FRAME = 24;
const SPRITES = {
  eggMove:  { src: "/static/img/pet/egg/move.png",  frames: 4, fps: 5,  loop: true  },
  eggCrack: { src: "/static/img/pet/egg/crack.png", frames: 4, fps: 8,  loop: false },
  eggHatch: { src: "/static/img/pet/egg/hatch.png", frames: 4, fps: 8,  loop: false },
  idle:     { src: "/static/img/pet/base/idle.png", frames: 3, fps: 4,  loop: true  },
  bite:     { src: "/static/img/pet/base/bite.png", frames: 3, fps: 10, loop: false },
  hurt:     { src: "/static/img/pet/base/hurt.png", frames: 4, fps: 5,  loop: true  },
  jump:     { src: "/static/img/pet/base/jump.png", frames: 4, fps: 9,  loop: false },
  dash:     { src: "/static/img/pet/base/dash.png", frames: 6, fps: 12, loop: false },
  scan:     { src: "/static/img/pet/base/scan.png", frames: 6, fps: 7,  loop: true  },
};

function createSpritePlayer(el, displaySize) {
  let timer = null;
  let current = null;
  function play(name, { onComplete } = {}) {
    const cfg = SPRITES[name];
    if (!cfg || !el) return;
    if (timer) clearInterval(timer);
    current = name;
    el.style.backgroundImage = `url('${cfg.src}')`;
    el.style.backgroundSize = `${cfg.frames * displaySize}px ${displaySize}px`;
    el.style.backgroundRepeat = "no-repeat";
    let frame = 0;
    el.style.backgroundPosition = "0px 0px";
    timer = setInterval(() => {
      frame++;
      if (frame >= cfg.frames) {
        if (cfg.loop) {
          frame = 0;
        } else {
          clearInterval(timer);
          if (onComplete) onComplete();
          return;
        }
      }
      el.style.backgroundPosition = `-${frame * displaySize}px 0px`;
    }, 1000 / cfg.fps);
  }
  return { play, get current() { return current; } };
}

const petQs = (sel) => document.querySelector(sel);

const widgetSpriteEl = petQs("#pet-widget-sprite");
const gameSpriteEl = petQs("#pet-game-sprite");
const modalSpriteEl = petQs("#pet-yoga-modal-sprite");
const doneSpriteEl = petQs("#pet-yoga-done-sprite");

const widgetPlayer = widgetSpriteEl ? createSpritePlayer(widgetSpriteEl, 48) : null;
const gamePlayer = gameSpriteEl ? createSpritePlayer(gameSpriteEl, 120) : null;
const modalPlayer = modalSpriteEl ? createSpritePlayer(modalSpriteEl, 28) : null;

let petState = null;
let widgetIdleName = "idle";
let companionMode = false; // true while on the "analyzing" screen (힘든 대기 순간 함께 있어주기)

function clamp(v) { return Math.max(0, Math.min(100, v)); }

async function fetchPet() {
  const response = await fetch("/api/pet");
  petState = await response.json();
  renderPet();
  return petState;
}

async function sendCheckin(key) {
  const response = await fetch("/api/pet/checkin", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ key }),
  });
  const data = await response.json();
  const wasEgg = petState && petState.stage === "egg";
  petState = data;

  if (data.already_done) { renderPet(); return data; }

  if (wasEgg && data.just_hatched) {
    playHatchSequence();
  } else if (data.stage === "pet") {
    [widgetPlayer, gamePlayer].forEach((p) => p && p.play("bite", { onComplete: resumeIdleAll }));
    renderPet();
  } else {
    renderPet();
  }
  return data;
}

async function sendYogaComplete() {
  const response = await fetch("/api/pet/yoga-complete", { method: "POST" });
  const data = await response.json();
  petState = data;
  if (!data.already_done) {
    [widgetPlayer, gamePlayer].forEach((p) => p && p.play("dash", { onComplete: resumeIdleAll }));
  }
  renderPet();
  return data;
}

function playHatchSequence() {
  [widgetSpriteEl, gameSpriteEl].forEach((el) => el && el.classList.remove("pet-stage-egg"));
  const players = [widgetPlayer, gamePlayer].filter(Boolean);
  let remaining = players.length;
  players.forEach((player) => {
    player.play("eggCrack", {
      onComplete: () => {
        player.play("eggHatch", {
          onComplete: () => {
            remaining -= 1;
            if (remaining <= 0) renderPet();
          },
        });
      },
    });
  });
}

function resumeIdleAll() {
  if (!petState) return;
  if (petState.stage === "egg") {
    widgetIdleName = "eggMove";
    widgetPlayer && widgetPlayer.play("eggMove");
    gamePlayer && gamePlayer.play("eggMove");
    return;
  }
  widgetIdleName = petState.avg_stat < 35 ? "hurt" : "idle";
  const target = companionMode ? "scan" : widgetIdleName;
  widgetPlayer && widgetPlayer.play(target);
  gamePlayer && gamePlayer.play(widgetIdleName);
}

function renderPet() {
  if (!petState) return;
  const isEgg = petState.stage === "egg";
  [widgetSpriteEl, gameSpriteEl].forEach((el) => el && el.classList.toggle("pet-stage-egg", isEgg));

  if (isEgg) {
    if (widgetPlayer && widgetPlayer.current !== "eggMove") widgetPlayer.play("eggMove");
    if (gamePlayer && gamePlayer.current !== "eggMove") gamePlayer.play("eggMove");
  } else {
    resumeIdleAll();
  }

  // 플로팅 위젯 미니 정보
  const streakEl = petQs("#pet-widget-streak");
  if (streakEl) streakEl.textContent = petState.streak;

  // 팝오버 안 스탯/체크인
  renderStatsInto("#pet-popover-stats", petState.stats);
  renderChips("#pet-popover-chips");

  // 게임 홈 화면
  const stageLabel = petQs("#pet-game-stage-label");
  const msgEl = petQs("#pet-game-msg");
  const eggProgressEl = petQs("#pet-game-egg-progress");
  if (stageLabel) {
    stageLabel.textContent = petState.stage === "egg" ? "알 단계" : `성장 단계 · ${petState.growth_stage_label}`;
  }
  if (eggProgressEl) {
    eggProgressEl.textContent = petState.stage === "egg"
      ? `부화까지 체크인 ${petState.hatch_checkin_count} / ${petState.hatch_threshold}`
      : "";
  }
  if (msgEl) {
    const todayGood = petState.today.cleanse || petState.today.sunscreen || petState.today.moisturize;
    msgEl.textContent = petState.stage === "egg"
      ? "꼬물꼬물... 곧 태어날 것 같아요!"
      : petState.today.yoga ? "오늘 페이스요가까지 완료! 반짝반짝 ✨"
      : todayGood ? "오늘 관리 잘 해주셨네요, 고마워요!"
      : widgetIdleName === "hurt" ? "요즘 조금 심심했어요... 체크인 해줄래요?"
      : "오늘도 만나서 반가워요!";
  }
  const streakLabel = petQs("#pet-game-streak");
  if (streakLabel) streakLabel.textContent = `연속 ${petState.streak}일`;

  renderStatsInto("#pet-game-stats", petState.stats);
  renderChips("#pet-game-chips");

  const yogaCard = petQs("#pet-game-yoga-card");
  const yogaBtn = petQs("#pet-game-yoga-btn");
  const yogaDesc = petQs("#pet-game-yoga-desc");
  if (yogaCard && yogaBtn && yogaDesc) {
    if (petState.stage === "egg") {
      yogaCard.classList.add("locked");
      yogaBtn.disabled = true;
      yogaBtn.textContent = "부화 후 이용 가능";
      yogaDesc.textContent = `알을 먼저 부화시켜주세요 (체크인 ${petState.hatch_threshold}회 필요)`;
    } else {
      yogaCard.classList.remove("locked");
      yogaDesc.textContent = "웹캠으로 표정 3가지를 순서대로 잠깐씩 유지하면 완료! 광채 스탯에 보너스를 줘요.";
      yogaBtn.disabled = petState.today.yoga;
      yogaBtn.textContent = petState.today.yoga ? "오늘 완료! 내일 또 만나요" : "페이스요가 시작하기";
    }
  }
}

const STAT_META = [
  ["hydration", "💧", "수분"],
  ["oilBalance", "☀️", "유분밸런스"],
  ["calm", "🌿", "진정"],
  ["glow", "✨", "광채"],
];

function renderStatsInto(containerSelector, stats) {
  const container = petQs(containerSelector);
  if (!container) return;
  container.innerHTML = STAT_META.map(([key, icon, label]) => `
    <div class="pet-stat-row">
      <span class="pet-stat-icon">${icon}</span>
      <span class="pet-stat-label">${label}</span>
      <span class="pet-stat-bar"><i style="width:${stats[key]}%"></i></span>
      <span class="pet-stat-val">${Math.round(stats[key])}</span>
    </div>`).join("");
}

const CHIP_META = [
  ["cleanse", "🧼", "세안"],
  ["sunscreen", "🧴", "자외선차단"],
  ["moisturize", "💧", "보습"],
];

function renderChips(containerSelector) {
  const container = petQs(containerSelector);
  if (!container || !petState) return;
  container.innerHTML = CHIP_META.map(([key, icon, label]) => `
    <button type="button" class="pet-chip ${petState.today[key] ? "done" : ""}" data-checkin="${key}">
      <span class="pet-chip-emoji">${icon}</span>${label}
    </button>`).join("");
  container.querySelectorAll("[data-checkin]").forEach((btn) => {
    btn.addEventListener("click", () => sendCheckin(btn.dataset.checkin));
  });
}

/* ---------- 위젯 팝오버 토글 ---------- */
const widgetBubble = petQs("#pet-widget-bubble");
const widgetPopover = petQs("#pet-popover");
if (widgetBubble && widgetPopover) {
  widgetBubble.addEventListener("click", () => {
    widgetPopover.classList.toggle("show");
  });
  document.addEventListener("click", (event) => {
    if (!widgetPopover.classList.contains("show")) return;
    if (widgetPopover.contains(event.target) || widgetBubble.contains(event.target)) return;
    widgetPopover.classList.remove("show");
  });
}

/* ---------- 화면 전환 감지: 분석 대기 중엔 함께 있어주기 ---------- */
document.addEventListener("app:screenchange", (event) => {
  companionMode = event.detail && event.detail.screen === "analyzing";
  const widget = petQs("#pet-widget");
  if (widget) widget.classList.toggle("companion", companionMode);
  resumeIdleAll();
});

/* ---------- 페이스요가 (임시: MediaPipe 대체 감지, 추후 FACE BEAT YOLO로 교체) ---------- */
const ZOGA_CLASSES = {
  brow_raise: { label: "🤨 눈썹 올리기", action: "browInnerUp", threshold: 0.4 },
  cheek_lift: { label: "😄 미소짓기(볼 당기기)", action: "mouthSmile", threshold: 0.4 },
  lip_pucker: { label: "😗 입술 오므리기", action: "mouthPucker", threshold: 0.35 },
  big_o:      { label: "😮 입 크게 벌리기", action: "jawOpen", threshold: 0.35 },
};
const ZOGA_KEYS = Object.keys(ZOGA_CLASSES);

let faceLandmarker = null;
let yogaRunning = false;
let yogaSeq = [];
let yogaStep = 0;
let holdStart = null;
const HOLD_MS = 700;
let yogaRaf = null;

function getBlendshapeScore(blendshapes, name) {
  if (!blendshapes) return 0;
  const pick = (...names) => Math.max(0, ...names.map((n) => {
    const c = blendshapes.find((x) => x.categoryName === n);
    return c ? c.score : 0;
  }));
  if (name === "mouthSmile") return pick("mouthSmileLeft", "mouthSmileRight");
  if (name === "browInnerUp") return pick("browInnerUp");
  if (name === "mouthPucker") return pick("mouthPucker", "mouthFunnel");
  if (name === "jawOpen") return pick("jawOpen");
  return pick(name);
}

async function ensureModel() {
  if (faceLandmarker) return;
  const { FaceLandmarker, FilesetResolver } = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14");
  const vision = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
      delegate: "GPU",
    },
    outputFaceBlendshapes: true,
    runningMode: "VIDEO",
    numFaces: 1,
  });
}

async function startYogaCamera() {
  const video = petQs("#pet-yoga-video");
  const canvas = petQs("#pet-yoga-canvas");
  const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 480, height: 360 }, audio: false });
  video.srcObject = stream;
  await new Promise((res) => { video.onloadedmetadata = () => { video.play(); res(); }; });
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
}
function stopYogaCamera() {
  const video = petQs("#pet-yoga-video");
  if (video && video.srcObject) {
    video.srcObject.getTracks().forEach((t) => t.stop());
    video.srcObject = null;
  }
}

function pickSequence() {
  return [...ZOGA_KEYS].sort(() => Math.random() - 0.5).slice(0, 3);
}
function updateYogaTargetUI() {
  const key = yogaSeq[yogaStep];
  petQs("#pet-yoga-step").textContent = `${yogaStep + 1} / ${yogaSeq.length}`;
  petQs("#pet-yoga-target").textContent = ZOGA_CLASSES[key].label;
}

async function yogaLoop() {
  if (!yogaRunning) return;
  const video = petQs("#pet-yoga-video");
  const canvas = petQs("#pet-yoga-canvas");
  const ctx = canvas.getContext("2d");
  const now = performance.now();

  if (video.readyState >= 2 && faceLandmarker) {
    const results = faceLandmarker.detectForVideo(video, now);
    const blendshapes = results.faceBlendshapes && results.faceBlendshapes[0] && results.faceBlendshapes[0].categories;
    const key = yogaSeq[yogaStep];
    const cfg = ZOGA_CLASSES[key];
    const score = getBlendshapeScore(blendshapes, cfg.action);
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (score > cfg.threshold) {
      if (holdStart === null) holdStart = now;
      const heldFor = now - holdStart;
      petQs("#pet-yoga-progress").style.width = Math.min(100, (heldFor / HOLD_MS) * 100) + "%";
      if (heldFor >= HOLD_MS) {
        holdStart = null;
        petQs("#pet-yoga-progress").style.width = "0%";
        yogaStep++;
        if (yogaStep >= yogaSeq.length) { finishYoga(); return; }
        updateYogaTargetUI();
      }
    } else {
      holdStart = null;
      petQs("#pet-yoga-progress").style.width = "0%";
    }
  }
  yogaRaf = requestAnimationFrame(yogaLoop);
}

async function finishYoga() {
  yogaRunning = false;
  cancelAnimationFrame(yogaRaf);
  stopYogaCamera();
  await sendYogaComplete();

  petQs("#pet-yoga-body").innerHTML = `
    <div class="pet-yoga-done">
      <div class="pet-yoga-done-sprite" id="pet-yoga-done-sprite"></div>
      <h3>페이스요가 완료!</h3>
      <p>광채 스탯 +8, 진정 스탯 +3 보너스를 받았어요.</p>
      <button type="button" class="pet-ghost-btn" id="pet-yoga-close-btn">닫기</button>
    </div>`;
  petQs("#pet-yoga-target-card").style.display = "none";
  const donePlayer = createSpritePlayer(petQs("#pet-yoga-done-sprite"), 80);
  donePlayer.play("jump");
  petQs("#pet-yoga-close-btn").addEventListener("click", closeYogaModal);
}

function resetYogaModalBody() {
  petQs("#pet-yoga-body").innerHTML = `
    <p class="pet-yoga-note">카메라 권한을 허용하면 시작할 수 있어요. 표정 감지는 임시로 MediaPipe를 사용 중이며, 추후 학습된 FACE BEAT YOLO 모델로 교체될 예정이에요.</p>
    <div class="pet-yoga-actions"><button type="button" class="pet-ghost-btn" id="pet-yoga-cancel-btn">건너뛰기</button></div>`;
  petQs("#pet-yoga-cancel-btn").addEventListener("click", closeYogaModal);
}

function closeYogaModal() {
  yogaRunning = false;
  if (yogaRaf) cancelAnimationFrame(yogaRaf);
  stopYogaCamera();
  petQs("#pet-yoga-modal-bg").classList.remove("show");
  petQs("#pet-yoga-target-card").style.display = "block";
  resetYogaModalBody();
}

function openYogaModal() {
  if (!petState || petState.stage === "egg" || petState.today.yoga) return;
  petQs("#pet-yoga-modal-bg").classList.add("show");
  resetYogaModalBody();
  petQs("#pet-yoga-target").textContent = "카메라 준비 중...";
  modalPlayer && modalPlayer.play("scan");
  (async () => {
    try {
      await ensureModel();
      await startYogaCamera();
      yogaSeq = pickSequence();
      yogaStep = 0; holdStart = null;
      updateYogaTargetUI();
      yogaRunning = true;
      yogaLoop();
    } catch (err) {
      console.error(err);
      const note = petQs(".pet-yoga-note");
      if (note) note.textContent = "카메라/모델을 불러오지 못했어요. HTTPS 환경 또는 브라우저 권한을 확인해주세요. (" + (err.message || err) + ")";
    }
  })();
}

document.querySelectorAll("[data-open-yoga]").forEach((btn) => btn.addEventListener("click", openYogaModal));

/* ---------- 초기화 ---------- */
fetchPet();


