/* LUMI 피부요정 v3 — FACE BEAT 모델 기반 30초 표정 보스 레이드 */

const SPRITES = {
  eggMove:{src:"/static/img/pet/egg/move.png",frames:4,fps:5,loop:true},
  eggCrack:{src:"/static/img/pet/egg/crack.png",frames:4,fps:4,loop:false},
  eggHatch:{src:"/static/img/pet/egg/hatch.png",frames:4,fps:4,loop:false},
  idle:{src:"/static/img/pet/base/idle.png",frames:3,fps:4,loop:true},
  bite:{src:"/static/img/pet/base/bite.png",frames:3,fps:10,loop:false},
  hurt:{src:"/static/img/pet/base/hurt.png",frames:4,fps:5,loop:true},
  jump:{src:"/static/img/pet/base/jump.png",frames:4,fps:9,loop:false},
  dash:{src:"/static/img/pet/base/dash.png",frames:6,fps:12,loop:false},
  scan:{src:"/static/img/pet/base/scan.png",frames:6,fps:7,loop:true},
};

function createSpritePlayer(el, size) {
  let timer=null, current=null;
  function play(name,{onComplete}={}) {
    const cfg=SPRITES[name]; if(!cfg||!el)return;
    if(timer)clearInterval(timer); current=name;
    el.classList.remove("pet-sprite-loading");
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
let petState=null, companionMode=false, widgetIdleName="idle", hatchInProgress=false;

async function fetchPet(){
  const response=await fetch("/api/pet",{cache:"no-store"});
  if(!response.ok)throw new Error(`피부요정 상태 오류 (${response.status})`);
  petState=await response.json(); renderPet(); return petState;
}

function showPetLoadError(error){
  console.error("pet state load failed",error);
  [petQs("#pet-widget-sprite"),petQs("#pet-game-sprite"),petQs("#pet-cursor-sprite")].forEach((el)=>{
    if(!el)return;
    el.classList.add("pet-sprite-loading","pet-sprite-error");
    el.setAttribute("aria-label","피부요정 상태를 불러오지 못함");
  });
  const stage=petQs("#pet-game-stage-label"),message=petQs("#pet-game-msg");
  if(stage)stage.textContent="연결 확인 필요";
  if(message)message.textContent="새로고침하거나 서버 연결을 확인해 주세요.";
}

async function sendCheckin(key){
  const response=await fetch("/api/pet/checkin",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({key})});
  const data=await response.json(); const wasEgg=petState?.stage==="egg"; petState=data;
  if(wasEgg&&data.stage==="pet")playHatchSequence();
  else if(data.stage==="pet"){[widgetPlayer,gamePlayer].forEach(p=>p.play("bite",{onComplete:resumeIdleAll}));renderPet();}
  else renderPet();
}

async function saveRaidResult(result){
  const response=await fetch("/api/pet/yoga-complete",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(result)});
  const data=await response.json();
  if(!response.ok)throw new Error(data.error||"보상 저장 실패");
  petState=data; renderPet(); return data;
}

function playHatchSequence(){
  if(hatchInProgress)return;
  hatchInProgress=true;
  const card=petQs(".pet-card");
  card?.classList.add("pet-is-hatching");
  petQs("#pet-game-stage-label").textContent="부화 중...";
  petQs("#pet-game-msg").textContent="알이 흔들리고 있어요!";
  document.querySelectorAll("[data-checkin]").forEach((button)=>{button.disabled=true;});
  [petQs("#pet-widget-sprite"),petQs("#pet-game-sprite"),petQs("#pet-cursor-sprite")].forEach((el)=>el?.classList.remove("pet-stage-egg"));
  const players=[widgetPlayer,gamePlayer,cursorPlayer]; let left=players.length;
  const finish=()=>{left--;if(!left){hatchInProgress=false;card?.classList.remove("pet-is-hatching");renderPet();}};
  players.forEach(player=>player.play("eggCrack",{onComplete:()=>player.play("eggHatch",{onComplete:finish})}));
}

function resumeIdleAll(){
  if(!petState||hatchInProgress)return;
  if(petState.stage==="egg"){
    widgetIdleName="eggMove";
    widgetPlayer.play("eggMove"); gamePlayer.play("eggMove"); cursorPlayer.play("eggMove");
    return;
  }
  widgetIdleName=petState.avg_stat<35?"hurt":"idle";
  widgetPlayer.play(companionMode?"scan":widgetIdleName); gamePlayer.play(widgetIdleName); cursorPlayer.play(widgetIdleName);
}

const STAT_META=[["hydration","💧","수분"],["oilBalance","☀️","유분밸런스"],["calm","🌿","진정"],["glow","✨","광채"]];
const CHIP_META=[["cleanse","🧼","세안"],["sunscreen","🧴","자외선차단"],["moisturize","💧","보습"]];

function renderStatsInto(selector,stats){
  const el=petQs(selector); if(!el)return;
  el.innerHTML=STAT_META.map(([key,icon,label])=>`<div class="pet-stat-row"><span class="pet-stat-icon">${icon}</span><span class="pet-stat-label">${label}</span><span class="pet-stat-bar"><i style="width:${stats[key]}%"></i></span><span class="pet-stat-val">${Math.round(stats[key])}</span></div>`).join("");
}

function renderChips(selector){
  const el=petQs(selector);if(!el||!petState)return;
  el.innerHTML=CHIP_META.map(([key,icon,label])=>`<button type="button" class="pet-chip ${petState.today[key]?"done":""}" data-checkin="${key}"><span class="pet-chip-emoji">${icon}</span>${label}</button>`).join("");
  el.querySelectorAll("[data-checkin]").forEach(btn=>btn.addEventListener("click",()=>sendCheckin(btn.dataset.checkin)));
}

function renderPet(){
  if(!petState||hatchInProgress)return;
  const isEgg=petState.stage==="egg";
  [petQs("#pet-widget-sprite"),petQs("#pet-game-sprite"),petQs("#pet-cursor-sprite")].forEach((el)=>el?.classList.toggle("pet-stage-egg",isEgg));
  petQs("#pet-widget")?.classList.remove("pet-widget-loading");
  if(isEgg){if(widgetPlayer.current!=="eggMove")widgetPlayer.play("eggMove");if(gamePlayer.current!=="eggMove")gamePlayer.play("eggMove");if(cursorPlayer.current!=="eggMove")cursorPlayer.play("eggMove");}
  else resumeIdleAll();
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

/* ---------- 캐릭터 마우스 커서: 위젯과 별개로 포인터 바로 아래 표시 ---------- */
function moveCharacterCursor(event){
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

/* ---------- 우하단 펫 위젯 드래그: 위치는 브라우저에 저장 ---------- */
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
  if(persist){
    try{localStorage.setItem(PET_POSITION_KEY,JSON.stringify(point));}catch(_){}
  }
}
function restorePetWidgetPosition(){
  try{
    const saved=JSON.parse(localStorage.getItem(PET_POSITION_KEY)||"null");
    if(saved&&Number.isFinite(saved.left)&&Number.isFinite(saved.top))placePetWidget(saved.left,saved.top);
  }catch(_){
    try{localStorage.removeItem(PET_POSITION_KEY);}catch(__){}
  }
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
const ALIGN_MS=3000, ALIGN_GRACE_MS=450, SCORE_HISTORY_SIZE=4;
const FACE_SCORE_FLOOR={brow_raise:.42,cheek_lift:.42,lip_pucker:.40,big_o:.28};
let raid=null, raidTimer=null, inferTimer=null, cameraStream=null, serverStreamEl=null;
const captureCanvas=document.createElement("canvas");

function nextTarget(previous=null){const choices=FACE_KEYS.filter(k=>k!==previous);return choices[Math.floor(Math.random()*choices.length)];}
function setTarget(key){raid.target=key;raid.holdSince=null;raid.scoreHistory=[];petQs("#pet-yoga-target").textContent=FACE_CLASSES[key].label;petQs("#pet-yoga-progress").style.width="0%";}
function updateRaidHud(){
  petQs("#pet-raid-score").textContent=raid.score;
  petQs("#pet-raid-combo").textContent=`COMBO ${raid.combo}`;
  petQs("#pet-boss-hp").style.width=`${Math.max(0,raid.hp)}%`;
  petQs("#pet-boss-hp-label").textContent=`${Math.max(0,raid.hp)} / ${BOSS_MAX_HP}`;
}
const raidDelay=(ms)=>new Promise(resolve=>setTimeout(resolve,ms));
function predictionScore(prediction,key){return Number(prediction?.scores?.[key]||0);}
function alignmentProblem(prediction){
  const alignment=prediction?.alignment||{};
  if(alignment.landmark_available===false)return "MediaPipe가 얼굴을 찾는 중이에요";
  if(alignment.face_detected===false)return "얼굴을 타원 안으로 옮겨주세요";
  if(alignment.light_ok===false)return "조명이 너무 어둡거나 밝아요";
  if(alignment.sharp_ok===false)return "카메라를 고정하고 얼굴에 초점을 맞춰주세요";
  if(alignment.centered===false)return "얼굴을 화면 중앙에 맞춰주세요";
  if(alignment.distance_ok===false)return "얼굴 크기를 타원에 맞춰 거리를 조절하세요";
  if(alignment.angle_ok===false)return "고개를 기울이지 말고 정면을 봐주세요";
  if(alignment.yaw_ok===false)return "고개를 좌우로 돌리지 말고 정면을 봐주세요";
  if(alignment.pitch_ok===false)return "턱을 들거나 숙이지 말고 정면을 봐주세요";
  if(alignment.ready===false)return "얼굴 각도와 위치를 맞춰주세요";
  const neutral=predictionScore(prediction,"neutral");
  const gamePeak=Math.max(...FACE_KEYS.map(key=>predictionScore(prediction,key)));
  const forward=prediction.label==="neutral"||neutral>=.25||(prediction.label==="other"&&gamePeak<.40);
  return forward?null:"입을 다물고 편안한 정면 표정을 유지해주세요";
}function averagedRaidScores(prediction){
  const scores=Object.fromEntries(FACE_KEYS.map(key=>[key,predictionScore(prediction,key)]));
  raid.scoreHistory.push(scores);if(raid.scoreHistory.length>SCORE_HISTORY_SIZE)raid.scoreHistory.shift();
  return Object.fromEntries(FACE_KEYS.map(key=>[key,raid.scoreHistory.reduce((sum,item)=>sum+item[key],0)/raid.scoreHistory.length]));
}
function targetRecognized(prediction){
  const averaged=averagedRaidScores(prediction),target=raid.target;
  const baseline=Number(raid.baselineScores?.[target]||0);
  const targetScore=averaged[target],gamePeak=Math.max(...FACE_KEYS.map(key=>averaged[key]));
  if(target==="big_o"){
    const mouth=Number(prediction?.alignment?.mouth_open_ratio||0);
    const neutralMouth=Number(raid.baselineMouth||.04);
    const mouthThreshold=Math.max(.20,neutralMouth+.12,neutralMouth*2.0);
    const modelThreshold=Math.max(.14,baseline+.03);
    const mouthReady=mouth>=mouthThreshold;
    const modelReady=targetScore>=modelThreshold||prediction.label==="big_o";
    return {matched:mouthReady&&modelReady,score:targetScore,threshold:modelThreshold,mouth,mouthThreshold};
  }
  const threshold=Math.max(FACE_SCORE_FLOOR[target],baseline+.12);
  return {matched:targetScore>=threshold&&targetScore>=gamePeak-.07,score:targetScore,threshold};
}async function alignFaceBeforeRaid(){
  const currentRaid=raid,guide=petQs("#pet-face-align"),oval=petQs("#pet-face-oval"),countdown=petQs("#pet-face-countdown"),hintEl=petQs("#pet-face-hint");
  currentRaid.phase="aligning";currentRaid.baselineScores={};currentRaid.baselineMouth=0;currentRaid.baselineCount=0;
  const sums={};let mouthSum=0;Object.keys(FACE_CLASSES).concat(["neutral","other"]).forEach(key=>{sums[key]=0;});
  guide.hidden=false;guide.classList.add("show");guide.style.display="flex";petQs(".pet-yoga-modal")?.classList.add("is-aligning");petQs("#pet-yoga-step").textContent="ALIGN · 3초 정면 유지";petQs("#pet-raid-timer").textContent="3.0";
  let stableSince=null,missSince=null;
  while(raid===currentRaid&&currentRaid.phase==="aligning"){
    const prediction=await predictExpression();if(!prediction){await raidDelay(100);continue;}
    const problem=alignmentProblem(prediction),now=performance.now();
    if(problem===null){
      if(stableSince===null)stableSince=now;
      missSince=null;oval.classList.add("ready");currentRaid.baselineCount++;
      Object.keys(sums).forEach(key=>{sums[key]+=predictionScore(prediction,key);});mouthSum+=Number(prediction?.alignment?.mouth_open_ratio||0);
      const held=now-stableSince,remaining=Math.max(0,ALIGN_MS-held);
      countdown.textContent=remaining>0?String(Math.max(1,Math.ceil(remaining/1000))):"GO";
      petQs("#pet-raid-timer").textContent=(remaining/1000).toFixed(1);
      hintEl.textContent=remaining>0?`정면 유지 ${Math.ceil(remaining/100)/10}초`:"정렬 완료!";
      petQs("#pet-yoga-progress").style.width=`${Math.min(100,held/ALIGN_MS*100)}%`;
      if(held>=ALIGN_MS){
        Object.keys(sums).forEach(key=>{currentRaid.baselineScores[key]=sums[key]/Math.max(1,currentRaid.baselineCount);});currentRaid.baselineMouth=mouthSum/Math.max(1,currentRaid.baselineCount);
        currentRaid.phase="ready";guide.classList.remove("show");guide.style.display="";guide.hidden=true;oval.classList.remove("ready");petQs(".pet-yoga-modal")?.classList.remove("is-aligning");petQs("#pet-yoga-progress").style.width="0%";return true;
      }
    }else{
      oval.classList.remove("ready");hintEl.textContent=problem;countdown.textContent="3";petQs("#pet-raid-timer").textContent="3.0";
      if(missSince===null)missSince=now;
      if(now-missSince>ALIGN_GRACE_MS){stableSince=null;currentRaid.baselineCount=0;mouthSum=0;Object.keys(sums).forEach(key=>{sums[key]=0;});petQs("#pet-yoga-progress").style.width="0%";}
    }
    await raidDelay(120);
  }
  return false;
}

async function checkModel(){
  const response=await fetch("/api/face-yoga/status",{cache:"no-store"});const status=await response.json();
  if(!status.exists)throw new Error(`학습 모델 파일을 찾지 못했습니다: ${status.path}`);
  return status;
}

async function startRaidCamera(){
  const video=petQs("#pet-yoga-video");
  try{
    if(!navigator.mediaDevices?.getUserMedia)throw new Error("browser camera unavailable");
    cameraStream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480},facingMode:"user"},audio:false});
    video.hidden=false;video.srcObject=cameraStream;
    await new Promise((resolve,reject)=>{video.onloadedmetadata=()=>{video.play();resolve();};setTimeout(()=>reject(new Error("카메라 시간 초과")),7000);});
    raid.cameraMode="browser";
  }catch(error){
    console.warn("브라우저 카메라 대신 Jetson 카메라 사용",error);
    video.hidden=true;
    serverStreamEl=document.createElement("img");serverStreamEl.id="pet-yoga-server-stream";serverStreamEl.alt="Jetson camera";serverStreamEl.src=`/video_feed?t=${Date.now()}`;
    Object.assign(serverStreamEl.style,{position:"absolute",inset:"0",width:"100%",height:"100%",objectFit:"cover",transform:"scaleX(-1)"});
    petQs(".pet-yoga-stage").prepend(serverStreamEl);raid.cameraMode="server";
  }
}

function stopRaidCamera(){
  cameraStream?.getTracks().forEach(track=>track.stop());cameraStream=null;
  const video=petQs("#pet-yoga-video");if(video)video.srcObject=null;
  serverStreamEl?.remove();serverStreamEl=null;
}

async function predictExpression(){
  const body=new FormData();
  if(raid.cameraMode==="browser"){
    const video=petQs("#pet-yoga-video");
    if(video.readyState<2)return null;
    captureCanvas.width=320;captureCanvas.height=240;
    captureCanvas.getContext("2d").drawImage(video,0,0,320,240);
    const blob=await new Promise(resolve=>captureCanvas.toBlob(resolve,"image/jpeg",.78));
    if(!blob)return null;body.append("frame",blob,"frame.jpg");
  }
  const response=await fetch("/api/face-yoga/predict",{method:"POST",body});
  const data=await response.json();if(!response.ok)throw new Error(data.error||"표정 추론 실패");return data;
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
    const recognition=targetRecognized(prediction),targetName=FACE_CLASSES[raid.target].short;
    const mouthText=raid.target==="big_o"?` · 입 ${Math.round((recognition.mouth||0)*100)}%`:"";
    petQs("#pet-yoga-prediction").textContent=`인식: ${shown} · ${targetName} ${Math.round(recognition.score*100)}%${mouthText} · ${prediction.inference_ms}ms`;
    const now=performance.now(),requiredHold=raid.target==="big_o"?340:HOLD_MS;
    if(recognition.matched){
      if(raid.holdSince===null)raid.holdSince=now;
      const held=now-raid.holdSince;petQs("#pet-yoga-progress").style.width=`${Math.min(100,held/requiredHold*100)}%`;
      if(held>=requiredHold)attack();
    }else{
      if(FACE_KEYS.includes(prediction.label)&&prediction.label!==raid.target&&prediction.confidence>=.55)raid.combo=0;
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

async function finishRaid(victory){
  if(!raid?.running)return;raid.running=false;clearTimeout(inferTimer);cancelAnimationFrame(raidTimer);stopRaidCamera();
  const result={score:raid.score,actions:raid.actions,victory};let saved=null;
  try{saved=await saveRaidResult(result);}catch(error){console.error(error);}
  if(victory){gamePlayer.play("jump",{onComplete:resumeIdleAll});petQs("#pet-boss-icon").textContent="💫";}else gamePlayer.play("hurt",{onComplete:resumeIdleAll});
  petQs("#pet-yoga-target-card").style.display="none";
  const reward=saved?.reward||{xp:0,coins:0};
  petQs("#pet-yoga-body").innerHTML=`<div class="pet-yoga-done"><div class="pet-yoga-done-sprite" id="pet-yoga-done-sprite"></div><h3>${victory?"보스 격파!":"레이드 종료"}</h3><p>${victory?"표정 스킬로 피로 몬스터를 물리쳤어요!":"조금만 더 연습하면 보스를 쓰러뜨릴 수 있어요."}</p><div class="raid-result"><span>SCORE<b>${raid.score}</b></span><span>ATTACK<b>${raid.actions}</b></span><span>BEST COMBO<b>${raid.bestCombo}</b></span></div><p class="reward">EXP +${reward.xp} · COIN +${reward.coins}</p><div class="pet-yoga-actions"><button type="button" class="pet-ghost-btn" id="pet-yoga-retry-btn">다시 도전</button><button type="button" class="pet-ghost-btn" id="pet-yoga-close-result">닫기</button></div></div>`;
  createSpritePlayer(petQs("#pet-yoga-done-sprite"),80).play(victory?"jump":"hurt");
  petQs("#pet-yoga-retry-btn").addEventListener("click",beginRaid);petQs("#pet-yoga-close-result").addEventListener("click",closeYogaModal);
}

function resetRaidUI(){
  petQs("#pet-face-align").classList.remove("show");petQs("#pet-face-align").style.display="";petQs("#pet-face-align").hidden=true;petQs("#pet-face-oval")?.classList.remove("ready");petQs(".pet-yoga-modal")?.classList.remove("is-aligning");
  petQs("#pet-yoga-target-card").style.display="block";petQs("#pet-boss-icon").textContent="👾";petQs("#pet-yoga-prediction").classList.remove("pet-model-error");
  petQs("#pet-yoga-body").innerHTML='<p class="pet-yoga-note">먼저 얼굴을 정면으로 3초 맞춘 뒤 레이드가 시작돼요. BIG O는 입을 세로로 크게 벌려 잠깐 유지하세요.</p><div class="pet-skill-legend"><span>🤨 눈썹</span><span>😄 볼</span><span>😗 입술</span><span>😮 BIG O</span></div>';
}

async function beginRaid(){
  clearTimeout(inferTimer);cancelAnimationFrame(raidTimer);stopRaidCamera();resetRaidUI();
  raid={running:false,phase:"setup",hp:BOSS_MAX_HP,score:0,combo:0,bestCombo:0,actions:0,target:null,holdSince:null,cameraMode:"server",startedAt:0,baselineScores:{},baselineMouth:0,scoreHistory:[]};updateRaidHud();
  petQs("#pet-face-align").hidden=false;petQs("#pet-face-align").classList.add("show");petQs("#pet-face-align").style.display="flex";petQs("#pet-face-countdown").textContent="3";petQs("#pet-face-hint").textContent="카메라 준비 중 · 얼굴을 타원 안에 맞춰주세요";petQs("#pet-raid-timer").textContent="3.0";petQs("#pet-yoga-target").textContent="얼굴 정렬 준비 중...";petQs("#pet-yoga-prediction").textContent="카메라를 확인하고 있어요";modalPlayer.play("scan");
  try{
    await checkModel();await startRaidCamera();const aligned=await alignFaceBeforeRaid();if(!aligned||raid?.phase!=="ready")return;
    setTarget(nextTarget());petQs("#pet-yoga-prediction").textContent="정렬 완료 · 레이드 시작!";raid.running=true;raid.phase="playing";raid.startedAt=performance.now();petQs("#pet-raid-timer").textContent="30.0";petQs("#pet-yoga-step").textContent="MODEL · LIVE";clockTick();inferenceTick();
  }catch(error){petQs("#pet-face-align").classList.remove("show");petQs("#pet-face-align").style.display="";petQs("#pet-face-align").hidden=true;petQs(".pet-yoga-modal")?.classList.remove("is-aligning");petQs("#pet-yoga-target").textContent="레이드를 시작할 수 없어요";petQs("#pet-yoga-prediction").textContent=error.message;petQs("#pet-yoga-prediction").classList.add("pet-model-error");}
}

function closeYogaModal(){
  if(raid){raid.running=false;raid.phase="closed";}clearTimeout(inferTimer);cancelAnimationFrame(raidTimer);stopRaidCamera();petQs("#pet-yoga-modal-bg").classList.remove("show");resetRaidUI();
}
function openYogaModal(){if(!petState||petState.stage==="egg")return;petQs("#pet-yoga-modal-bg").classList.add("show");beginRaid();}

petQs("#pet-yoga-cancel-btn")?.addEventListener("click",closeYogaModal);
document.querySelectorAll("[data-open-yoga]").forEach(btn=>btn.addEventListener("click",openYogaModal));
fetchPet().catch(showPetLoadError);
















