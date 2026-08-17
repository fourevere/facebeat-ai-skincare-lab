/* LUMI 피부요정 v3 — FACE BEAT 모델 기반 30초 표정 보스 레이드 */

const PET_SCRIPT_URL = document.currentScript?.src || new URL("static/js/pet_v3.js", document.baseURI).href;
const PET_STATIC_ROOT = new URL("../", PET_SCRIPT_URL);
const petAsset = (path) => new URL(path, PET_STATIC_ROOT).href;

const SPRITES = {
  eggMove:{src:petAsset("img/pet/egg/move.png"),frames:4,fps:5,loop:true},
  eggCrack:{src:petAsset("img/pet/egg/crack.png"),frames:4,fps:8,loop:false},
  eggHatch:{src:petAsset("img/pet/egg/hatch.png"),frames:4,fps:8,loop:false},
  idle:{src:petAsset("img/pet/base/idle.png"),frames:3,fps:4,loop:true},
  bite:{src:petAsset("img/pet/base/bite.png"),frames:3,fps:10,loop:false},
  hurt:{src:petAsset("img/pet/base/hurt.png"),frames:4,fps:5,loop:true},
  jump:{src:petAsset("img/pet/base/jump.png"),frames:4,fps:9,loop:false},
  dash:{src:petAsset("img/pet/base/dash.png"),frames:6,fps:12,loop:false},
  scan:{src:petAsset("img/pet/base/scan.png"),frames:6,fps:7,loop:true},
};

function createSpritePlayer(el, size) {
  let timer=null, current=null;
  function play(name,{onComplete}={}) {
    const cfg=SPRITES[name]; if(!cfg||!el)return;
    if(timer)clearInterval(timer); current=name;
    el.classList.remove("pet-sprite-loading","pet-sprite-error");
    el.removeAttribute("aria-label");
    el.style.backgroundImage=`url('${cfg.src}')`;
    el.style.backgroundSize=`${cfg.frames*size}px ${size}px`;
    el.style.backgroundRepeat="no-repeat";
    let frame=0; el.style.backgroundPosition="0 0";
    timer=setInterval(()=>{
      frame++;
      if(frame>=cfg.frames){
        if(cfg.loop)frame=0;
        else{clearInterval(timer);timer=null;onComplete&&onComplete();return;}
      }
      el.style.backgroundPosition=`-${frame*size}px 0`;
    },1000/cfg.fps);
  }
  return {play,get current(){return current;}};
}

const petQs=(s)=>document.querySelector(s);
const widgetPlayer=createSpritePlayer(petQs("#pet-widget-sprite"),48);
const gamePlayer=createSpritePlayer(petQs("#pet-game-sprite"),120);
const modalPlayer=createSpritePlayer(petQs("#pet-yoga-modal-sprite"),28);
const cursorPlayer=createSpritePlayer(petQs("#pet-cursor-sprite"),34);
const analysisPlayer=createSpritePlayer(petQs("#analysis-pet-sprite"),56);
let petState=null, companionMode=false, widgetIdleName="idle";

const PET_FALLBACK_STATE = {
  stage:"egg", hatch_checkin_count:0, hatch_threshold:3,
  stats:{hydration:50,oilBalance:50,calm:50,glow:50},
  today:{cleanse:false,sunscreen:false,moisturize:false,yoga:false},
  streak:0, level:1, coins:0, best_score:0, level_xp:0,
  next_level_xp:120, avg_stat:50, growth_stage_label:"새싹",
  unavailable:true,
};

async function fetchPet(){
  const response=await fetch("/api/pet",{cache:"no-store"});
  const data=await response.json();if(!response.ok)throw new Error(data.message||"피부요정 상태 확인 실패");
  petState=data; renderPet(); return petState;
}

function showPetLoadError(error){
  console.error("pet state load failed",error);
  petState={...PET_FALLBACK_STATE,stats:{...PET_FALLBACK_STATE.stats},today:{...PET_FALLBACK_STATE.today}};
  renderPet();
  const stage=petQs("#pet-game-stage-label"),message=petQs("#pet-game-msg");
  if(stage)stage.textContent="피부요정 DB 연결 필요";
  if(message)message.textContent="알 그림은 정상입니다. 서버 실행 시 --pet-db 경로를 지정해 주세요.";
}

async function sendCheckin(key){
  const response=await fetch("/api/pet/checkin",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({key})});
  const data=await response.json();if(!response.ok)throw new Error(data.message||"체크인 실패");
  const wasEgg=petState?.stage==="egg"; petState=data;
  if(wasEgg&&data.just_hatched)playHatchSequence();
  else if(data.stage==="pet"){[widgetPlayer,gamePlayer].forEach(p=>p.play("bite",{onComplete:resumeIdleAll}));renderPet();}
  else renderPet();
}

async function saveRaidResult(result){
  const response=await fetch("/api/pet/yoga-complete",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(result)});
  const data=await response.json();
  if(!response.ok)throw new Error(data.message||"보상 저장 실패");
  petState=data; renderPet(); return data;
}

function playHatchSequence(){
  const players=[widgetPlayer,gamePlayer,cursorPlayer,analysisPlayer];
  let left=players.length;
  players.forEach(player=>player.play("eggCrack",{onComplete:()=>player.play("eggHatch",{onComplete:()=>{left--;if(!left)renderPet();}})}));
}

function resumeIdleAll(){
  if(!petState)return;
  if(petState.stage==="egg"){
    widgetIdleName="eggMove";
    [widgetPlayer,gamePlayer,cursorPlayer,analysisPlayer].forEach(player=>player.play("eggMove"));
    return;
  }
  widgetIdleName=petState.avg_stat<35?"hurt":"idle";
  widgetPlayer.play(companionMode?"scan":widgetIdleName);
  gamePlayer.play(widgetIdleName);
  cursorPlayer.play(widgetIdleName);
  analysisPlayer.play("scan");
}

const STAT_META=[["hydration","💧","수분"],["oilBalance","☀️","유분밸런스"],["calm","🌿","진정"],["glow","✨","광채"]];
const CHIP_META=[["cleanse","🧼","세안"],["sunscreen","🧴","자외선차단"],["moisturize","💧","보습"]];

function renderStatsInto(selector,stats){
  const el=petQs(selector); if(!el)return;
  el.innerHTML=STAT_META.map(([key,icon,label])=>`<div class="pet-stat-row"><span class="pet-stat-icon">${icon}</span><span class="pet-stat-label">${label}</span><span class="pet-stat-bar"><i style="width:${stats[key]}%"></i></span><span class="pet-stat-val">${Math.round(stats[key])}</span></div>`).join("");
}

function renderChips(selector){
  const el=petQs(selector);if(!el||!petState)return;
  el.innerHTML=CHIP_META.map(([key,icon,label])=>`<button type="button" class="pet-chip ${petState.today[key]?"done":""}" data-checkin="${key}" ${petState.unavailable?"disabled title=\"피부요정 DB 연결이 필요합니다\"":""}><span class="pet-chip-emoji">${icon}</span>${label}</button>`).join("");
  el.querySelectorAll("[data-checkin]").forEach(btn=>btn.addEventListener("click",()=>sendCheckin(btn.dataset.checkin)));
}

function renderPet(){
  if(!petState)return;
  petQs("#pet-widget")?.classList.remove("pet-widget-loading");
  resumeIdleAll();
  petQs("#pet-widget-streak").textContent=petState.streak;
  renderStatsInto("#pet-popover-stats",petState.stats); renderChips("#pet-popover-chips");
  petQs("#pet-game-stage-label").textContent=petState.stage==="egg"?"알 단계":`성장 단계 · ${petState.growth_stage_label}`;
  petQs("#pet-game-egg-progress").textContent=petState.stage==="egg"?`부화까지 체크인 ${petState.hatch_checkin_count} / ${petState.hatch_threshold}`:"";
  const good=petState.today.cleanse||petState.today.sunscreen||petState.today.moisturize;
  petQs("#pet-game-msg").textContent=petState.stage==="egg"?"꼬물꼬물... 곧 태어날 것 같아요!":petState.today.yoga?"오늘 레이드 완료! 더 높은 점수에 도전해요 ✨":good?"오늘 관리 잘 해주셨네요, 고마워요!":widgetIdleName==="hurt"?"요즘 조금 심심했어요... 체크인 해줄래요?":"오늘도 만나서 반가워요!";
  petQs("#pet-game-streak").textContent=`연속 ${petState.streak}일`;
  petQs("#pet-game-level").textContent=`LV.${petState.level||1}`;
  petQs("#pet-game-coins").textContent=`${petState.coins||0} COIN`;
  petQs("#pet-game-best").textContent=`BEST ${petState.best_score||0}`;
  petQs("#pet-game-xp").style.width=`${Math.min(100,((petState.level_xp||0)/(petState.next_level_xp||120))*100)}%`;
  renderStatsInto("#pet-game-stats",petState.stats);renderChips("#pet-game-chips");
  const card=petQs("#pet-game-yoga-card"),btn=petQs("#pet-game-yoga-btn"),desc=petQs("#pet-game-yoga-desc");
  if(petState.stage==="egg"){card.classList.add("locked");btn.disabled=true;btn.textContent="부화 후 이용 가능";desc.textContent=`알을 먼저 부화시켜주세요 (체크인 ${petState.hatch_threshold}회 필요)`;}
  else{card.classList.remove("locked");btn.disabled=false;btn.textContent=petState.today.yoga?"연습 레이드 다시 도전":"FACE BEAT 레이드 시작";desc.textContent="학습한 4가지 표정으로 30초 동안 보스를 공격하세요. 첫 완료 보상과 반복 플레이 점수를 얻어요.";}
  if(petState.unavailable){btn.disabled=true;btn.textContent="DB 연결 후 이용 가능";desc.textContent="서버 실행 옵션에 --pet-db /경로/pet_state.sqlite3 를 추가해 주세요.";}
}

const bubble=petQs("#pet-widget-bubble"),popover=petQs("#pet-popover"),petWidget=petQs("#pet-widget");
const cursorCompanion=petQs("#pet-cursor-companion");
let suppressWidgetClick=false;

bubble?.addEventListener("click",(event)=>{
  if(suppressWidgetClick){event.preventDefault();suppressWidgetClick=false;return;}
  popover.classList.toggle("show");
});
document.addEventListener("click",e=>{if(popover?.classList.contains("show")&&!popover.contains(e.target)&&!bubble.contains(e.target))popover.classList.remove("show");});
document.addEventListener("app:screenchange",e=>{companionMode=e.detail?.screen==="analyzing";petWidget?.classList.toggle("companion",companionMode);resumeIdleAll();});

function moveCharacterCursor(event){
  if(!cursorCompanion)return;
  if(event.pointerType!=="mouse"||!matchMedia("(pointer: fine)").matches)return;
  if(!petState||document.hidden||petWidget?.classList.contains("is-dragging")){
    cursorCompanion?.classList.remove("is-visible");return;
  }
  cursorCompanion?.classList.add("is-visible");
  cursorCompanion.style.transform=`translate3d(${event.clientX+8}px,${event.clientY+14}px,0)`;
}
function hideCharacterCursor(){cursorCompanion?.classList.remove("is-visible");}
document.addEventListener("pointermove",moveCharacterCursor,{passive:true});
document.addEventListener("mouseleave",hideCharacterCursor);
window.addEventListener("blur",hideCharacterCursor);
document.addEventListener("visibilitychange",()=>{if(document.hidden)hideCharacterCursor();});

const PET_POSITION_KEY="lumi-pet-widget-position-v1";
let widgetDrag=null;
function clampWidgetPosition(left,top){
  const width=petWidget?.offsetWidth||70,height=petWidget?.offsetHeight||70,pad=6;
  return {left:Math.max(pad,Math.min(window.innerWidth-width-pad,left)),top:Math.max(pad,Math.min(window.innerHeight-height-pad,top))};
}
function placePetWidget(left,top,persist=false){
  if(!petWidget)return;
  const point=clampWidgetPosition(left,top);
  petWidget.style.left=`${point.left}px`;petWidget.style.top=`${point.top}px`;
  petWidget.style.right="auto";petWidget.style.bottom="auto";
  popover?.classList.toggle("open-below",point.top<300);
  popover?.classList.toggle("align-left",point.left<220);
  if(persist){try{localStorage.setItem(PET_POSITION_KEY,JSON.stringify(point));}catch(_){}}
}
function restorePetWidgetPosition(){
  try{
    const saved=JSON.parse(localStorage.getItem(PET_POSITION_KEY)||"null");
    if(saved&&Number.isFinite(saved.left)&&Number.isFinite(saved.top))placePetWidget(saved.left,saved.top);
  }catch(_){try{localStorage.removeItem(PET_POSITION_KEY);}catch(__){}}
}
bubble?.addEventListener("pointerdown",(event)=>{
  if(event.button!==0)return;
  const rect=petWidget.getBoundingClientRect();
  widgetDrag={pointerId:event.pointerId,offsetX:event.clientX-rect.left,offsetY:event.clientY-rect.top,startX:event.clientX,startY:event.clientY,moved:false};
  bubble.setPointerCapture?.(event.pointerId);popover?.classList.remove("show");
});
bubble?.addEventListener("pointermove",(event)=>{
  if(!widgetDrag||widgetDrag.pointerId!==event.pointerId)return;
  const distance=Math.hypot(event.clientX-widgetDrag.startX,event.clientY-widgetDrag.startY);
  if(distance>4){widgetDrag.moved=true;petWidget.classList.add("is-dragging");hideCharacterCursor();}
  if(widgetDrag.moved){event.preventDefault();placePetWidget(event.clientX-widgetDrag.offsetX,event.clientY-widgetDrag.offsetY);}
});
function finishWidgetDrag(event){
  if(!widgetDrag||widgetDrag.pointerId!==event.pointerId)return;
  if(widgetDrag.moved){
    const rect=petWidget.getBoundingClientRect();placePetWidget(rect.left,rect.top,true);suppressWidgetClick=true;
  }
  petWidget.classList.remove("is-dragging");
  bubble.releasePointerCapture?.(event.pointerId);widgetDrag=null;
}
bubble?.addEventListener("pointerup",finishWidgetDrag);
bubble?.addEventListener("pointercancel",finishWidgetDrag);
window.addEventListener("resize",()=>{
  if(petWidget?.style.left){const rect=petWidget.getBoundingClientRect();placePetWidget(rect.left,rect.top,true);}
},{passive:true});
restorePetWidgetPosition();

/* ---------- FACE BEAT RAID ---------- */
const FACE_CLASSES={
  brow_raise:{label:"🤨 눈썹 올리기",short:"눈썹",damage:13,skill:"리프트 빔"},
  cheek_lift:{label:"😄 볼 당겨 미소",short:"볼 미소",damage:11,skill:"글로우 차지"},
  lip_pucker:{label:"😗 입술 오므리기",short:"입술",damage:12,skill:"퍼커 샷"},
  big_o:{label:"😮 입 크게 BIG O",short:"BIG O",damage:15,skill:"오로라 웨이브"},
};
const FACE_KEYS=Object.keys(FACE_CLASSES), RAID_MS=30000, HOLD_MS=430, BOSS_MAX_HP=100;
let raid=null, raidTimer=null, inferTimer=null;
const MIN_PROBABILITY=.6;

function nextTarget(previous=null){const choices=FACE_KEYS.filter(k=>k!==previous);return choices[Math.floor(Math.random()*choices.length)];}
function setTarget(key){raid.target=key;raid.holdSince=null;petQs("#pet-yoga-target").textContent=FACE_CLASSES[key].label;petQs("#pet-yoga-progress").style.width="0%";}
function updateRaidHud(){
  petQs("#pet-raid-score").textContent=raid.score;
  petQs("#pet-raid-combo").textContent=`COMBO ${raid.combo}`;
  petQs("#pet-boss-hp").style.width=`${Math.max(0,raid.hp)}%`;
  petQs("#pet-boss-hp-label").textContent=`${Math.max(0,raid.hp)} / ${BOSS_MAX_HP}`;
}

function raidRank(victory, score) {
  if (victory && score >= 1200) return "S";
  if (victory && score >= 900) return "A";
  if (victory) return "B";
  if (score >= 500) return "C";
  return "D";
}

function showRaidOutcome(victory) {
  const stage = petQs(".pet-yoga-stage");

  if (!stage) return;

  stage
    .querySelector(".raid-outcome-overlay")
    ?.remove();

  stage.classList.remove("raid-victory", "raid-defeat");
  stage.classList.add(victory ? "raid-victory" : "raid-defeat");

  const overlay = document.createElement("div");
  overlay.className = "raid-outcome-overlay";

  const particles = victory
    ? Array.from(
        { length: 18 },
        (_, index) => `
          <i
            style="
              --angle:${index * 20}deg;
              --delay:${(index % 6) * 0.05}s;
            "
          ></i>
        `
      ).join("")
    : "";

  overlay.innerHTML = victory
    ? `
      <div class="raid-confetti">${particles}</div>

      <div class="raid-victory-emblem">
        <img
          src="${petAsset("img/game/victory_badge.png")}"
          alt=""
        >
        <strong>WIN!</strong>
        <span>BOSS DEFEATED</span>
      </div>
    `
    : `
      <div class="raid-defeat-emblem">
        <strong>TIME UP</strong>
        <span>다시 표정 스킬에 도전하세요</span>
      </div>
    `;

  stage.appendChild(overlay);

  requestAnimationFrame(() => {
    overlay.classList.add("show");
  });
}

async function checkModel(){
  const response=await fetch("/api/face-yoga/status",{cache:"no-store"});const status=await response.json();
  if(!response.ok||status.ready===false||status.available===false)throw new Error("FACE BEAT 모델을 사용할 수 없습니다.");
  return status;
}

async function startRaidCamera(){
  const stream=petQs("#pet-yoga-stream");
  stream.src=`/api/camera/stream?t=${Date.now()}`;
  await new Promise((resolve,reject)=>{stream.onload=resolve;stream.onerror=()=>reject(new Error("서버 카메라를 열 수 없습니다."));setTimeout(()=>reject(new Error("카메라 시간 초과")),7000);});
}

function stopRaidCamera(){
  const stream=petQs("#pet-yoga-stream");stream.removeAttribute("src");
}

async function predictExpression(){
  const response=await fetch("/api/face-yoga/predict",{method:"POST"});
  const data=await response.json();if(!response.ok)throw new Error(data.message||"표정 추론 실패");return data;
}

function attack(){
  const meta=FACE_CLASSES[raid.target];raid.actions++;raid.combo++;raid.bestCombo=Math.max(raid.bestCombo,raid.combo);
  const damage=meta.damage+Math.min(5,Math.floor(raid.combo/3));raid.hp-=damage;raid.score+=damage*10+raid.combo*5;
  updateRaidHud();modalPlayer.play(raid.combo%3===0?"dash":"bite",{onComplete:()=>modalPlayer.play("scan")});
  const boss=petQs("#pet-boss-icon"),flash=petQs("#pet-attack-flash");boss.classList.remove("hit");flash.classList.remove("show");void boss.offsetWidth;boss.classList.add("hit");flash.classList.add("show");
  petQs("#pet-yoga-prediction").textContent=`${meta.skill}! ${damage} DAMAGE`;
  if(raid.hp<=0){finishRaid(true);return;}
  setTarget(nextTarget(raid.target));
}

async function inferenceTick(){
  if(!raid?.running)return;
  try{
    const prediction=await predictExpression();if(!raid?.running||!prediction)return;
    const shown=FACE_CLASSES[prediction.label]?.short||({neutral:"중립",other:"기타"}[prediction.label]||prediction.label);
    const probability=Number(prediction.probability);
    petQs("#pet-yoga-prediction").textContent=`인식: ${shown} · ${Math.round(probability*100)}%`;
    const now=performance.now();
    if(probability>=MIN_PROBABILITY&&prediction.label===raid.target){
      if(raid.holdSince===null)raid.holdSince=now;
      const held=now-raid.holdSince;petQs("#pet-yoga-progress").style.width=`${Math.min(100,held/HOLD_MS*100)}%`;
      if(held>=HOLD_MS)attack();
    }else{
      if(probability>=MIN_PROBABILITY&&FACE_CLASSES[prediction.label]&&prediction.label!==raid.target)raid.combo=0;
      raid.holdSince=null;petQs("#pet-yoga-progress").style.width="0%";updateRaidHud();
    }
  }catch(error){
    console.error(error);petQs("#pet-yoga-prediction").textContent=error.message;petQs("#pet-yoga-prediction").classList.add("pet-model-error");
  }finally{if(raid?.running)inferTimer=setTimeout(inferenceTick,110);}
}

function clockTick(){
  if(!raid?.running)return;
  const left=Math.max(0,RAID_MS-(performance.now()-raid.startedAt));petQs("#pet-raid-timer").textContent=(left/1000).toFixed(1);
  if(left<=0){finishRaid(false);return;}raidTimer=requestAnimationFrame(clockTick);
}

async function finishRaid(victory) {
  if (!raid?.running) return;

  const finalScore = raid.score;
  const finalActions = raid.actions;
  const finalCombo = raid.bestCombo;
  const rank = raidRank(victory, finalScore);

  raid.running = false;

  clearTimeout(inferTimer);
  cancelAnimationFrame(raidTimer);
  stopRaidCamera();

  showRaidOutcome(victory);

  petQs("#pet-yoga-step").textContent =
    victory ? "VICTORY" : "TIME UP";

  petQs("#pet-boss-icon").textContent =
    victory ? "🏆" : "💤";

  petQs("#pet-yoga-target-card").style.display = "none";

  if (victory) {
    gamePlayer.play("jump", {
      onComplete: resumeIdleAll,
    });
  } else {
    gamePlayer.play("hurt", {
      onComplete: resumeIdleAll,
    });
  }

  /*
   * 서버 저장을 기다리기 전에 결과 화면부터 출력합니다.
   * DB 응답이 느려도 검은 화면으로 멈추지 않습니다.
   */
  petQs("#pet-yoga-body").innerHTML = `
    <div class="pet-yoga-done ${victory ? "victory" : "defeat"}">
      <div
        class="pet-yoga-done-sprite"
        id="pet-yoga-done-sprite"
      ></div>

      <span class="raid-rank rank-${rank.toLowerCase()}">
        RANK ${rank}
      </span>

      <h3>
        ${victory ? "보스 격파!" : "레이드 종료"}
      </h3>

      <p>
        ${
          victory
            ? "표정 스킬로 피로 몬스터를 물리쳤어요!"
            : "보스의 체력이 남았어요. 다시 도전해 보세요!"
        }
      </p>

      <div class="raid-result">
        <span>
          SCORE
          <b>${finalScore}</b>
        </span>

        <span>
          ATTACK
          <b>${finalActions}</b>
        </span>

        <span>
          BEST COMBO
          <b>${finalCombo}</b>
        </span>
      </div>

      <p class="reward" id="pet-raid-reward">
        보상 저장 중…
      </p>

      <div class="pet-yoga-actions">
        <button
          type="button"
          class="pet-ghost-btn"
          id="pet-yoga-retry-btn"
        >
          다시 도전
        </button>

        <button
          type="button"
          class="pet-ghost-btn"
          id="pet-yoga-close-result"
        >
          닫기
        </button>
      </div>
    </div>
  `;

  createSpritePlayer(
    petQs("#pet-yoga-done-sprite"),
    80
  ).play(victory ? "jump" : "hurt");

  petQs("#pet-yoga-retry-btn")
    .addEventListener("click", beginRaid);

  petQs("#pet-yoga-close-result")
    .addEventListener("click", closeYogaModal);

  const result = {
    score: finalScore,
    actions: finalActions,
    victory,
  };

  const rewardElement = petQs("#pet-raid-reward");

  try {
    const saved = await saveRaidResult(result);
    const reward = saved?.reward;

    if (reward) {
      rewardElement.textContent =
        `EXP +${reward.xp} · COIN +${reward.coins}`;
      rewardElement.classList.add("reward-complete");
    } else {
      rewardElement.textContent = "레이드 기록 저장 완료";
    }
  } catch (error) {
    console.error(error);
    rewardElement.textContent =
      "레이드 결과를 저장하지 못했습니다.";
    rewardElement.classList.add("reward-error");
  }
}

function resetRaidUI(){
  const stage = petQs(".pet-yoga-stage");

  stage?.classList.remove("raid-victory", "raid-defeat");
  stage
    ?.querySelector(".raid-outcome-overlay")
    ?.remove();
    
  petQs("#pet-yoga-target-card").style.display="block";petQs("#pet-boss-icon").textContent="👾";petQs("#pet-yoga-prediction").classList.remove("pet-model-error");
  petQs("#pet-yoga-body").innerHTML='<p class="pet-yoga-note">학습한 FACE BEAT 표정을 따라 하면 피부요정이 공격해요. 30초 안에 보스를 쓰러뜨려 보세요.</p><div class="pet-skill-legend"><span>🤨 눈썹</span><span>😄 볼</span><span>😗 입술</span><span>😮 BIG O</span></div>';
}

async function beginRaid(){
  clearTimeout(inferTimer);cancelAnimationFrame(raidTimer);stopRaidCamera();resetRaidUI();
  raid={running:false,hp:BOSS_MAX_HP,score:0,combo:0,bestCombo:0,actions:0,target:null,holdSince:null,startedAt:0};updateRaidHud();
  petQs("#pet-raid-timer").textContent="30.0";petQs("#pet-yoga-target").textContent="FACE BEAT 모델 확인 중...";petQs("#pet-yoga-prediction").textContent="잠시만 기다려 주세요";modalPlayer.play("scan");
  try{
    await checkModel();await startRaidCamera();setTarget(nextTarget());petQs("#pet-yoga-prediction").textContent="모델 첫 추론 준비 중...";await predictExpression();raid.running=true;raid.startedAt=performance.now();petQs("#pet-yoga-step").textContent="MODEL · LIVE";clockTick();inferenceTick();
  }catch(error){petQs("#pet-yoga-target").textContent="레이드를 시작할 수 없어요";petQs("#pet-yoga-prediction").textContent=error.message;petQs("#pet-yoga-prediction").classList.add("pet-model-error");}
}

function closeYogaModal(){
  if(raid)raid.running=false;clearTimeout(inferTimer);cancelAnimationFrame(raidTimer);stopRaidCamera();petQs("#pet-yoga-modal-bg").classList.remove("show");resetRaidUI();
}
function openYogaModal(){if(!petState||petState.stage==="egg")return;petQs("#pet-yoga-modal-bg").classList.add("show");beginRaid();}

petQs("#pet-yoga-cancel-btn")?.addEventListener("click",closeYogaModal);
document.querySelectorAll("[data-open-yoga]").forEach(btn=>btn.addEventListener("click",openYogaModal));
fetchPet().catch(showPetLoadError);
