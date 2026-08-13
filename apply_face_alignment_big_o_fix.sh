#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-.}"
cd "$PROJECT_DIR"
FILES=(face_expression_model.py static/js/pet_v3.js static/css/game_v3.css templates/index.html)
for FILE in "${FILES[@]}"; do [[ -f "$FILE" ]] || { echo "[FAIL] 파일 없음: $FILE"; exit 1; }; done

STAMP="$(date +%Y%m%d_%H%M%S)"
BACKUP_DIR=".patch_backups/face_align_big_o_${STAMP}"
for FILE in "${FILES[@]}"; do mkdir -p "$BACKUP_DIR/$(dirname "$FILE")"; cp -a "$FILE" "$BACKUP_DIR/$FILE"; done

python3 - <<'PY'
from pathlib import Path
import re

backend_path = Path("face_expression_model.py")
backend = backend_path.read_text(encoding="utf-8")
if "Haar face detector unavailable;" not in backend:
    raise SystemExit("[FAIL] 먼저 apply_cv2_cascade_fallback.sh를 적용하세요.")

if '"alignment": {' not in backend:
    backend = backend.replace(
        ') -> tuple[Any, list[int] | None]:',
        ') -> tuple[Any, list[int] | None, bool]:',
        1,
    )
    method_at = backend.find("    def _face_crop(")
    box_fallback = backend.find("        if box is None:", method_at)
    if box_fallback < 0:
        raise SystemExit("[FAIL] _face_crop 중앙 crop 위치를 찾지 못했습니다.")
    backend = backend[:box_fallback] + "        face_detected = box is not None\n\n" + backend[box_fallback:]
    backend = re.sub(
        r'(?m)^\s{8}return crop, box\s*$',
        '        return crop, box, face_detected',
        backend,
        count=1,
    )
    backend = backend.replace(
        "        crop, face_box = self._face_crop(",
        "        crop, face_box, face_detected = self._face_crop(",
        1,
    )

    accepted = '''        accepted = (
            top_label in GAME_LABELS
            and confidence
            >= self.confidence_threshold
        )

'''
    if accepted not in backend:
        raise SystemExit("[FAIL] predict accepted 블록을 찾지 못했습니다.")
    metrics = '''        frame_height, frame_width = frame_bgr.shape[:2]
        x1, y1, x2, y2 = face_box
        center_x = ((x1 + x2) / 2) / max(1, frame_width)
        center_y = ((y1 + y2) / 2) / max(1, frame_height)
        width_ratio = (x2 - x1) / max(1, frame_width)
        gray_quality = np.mean(frame_bgr[:, :, :3], axis=2)
        brightness = float(np.mean(gray_quality))
        edge_x = float(np.mean(np.abs(np.diff(gray_quality, axis=1))))
        edge_y = float(np.mean(np.abs(np.diff(gray_quality, axis=0))))
        sharpness = edge_x + edge_y
        crop_gray = np.mean(crop[:, :, :3], axis=2)
        half_width = crop_gray.shape[1] // 2
        left_half = crop_gray[:, :half_width]
        right_half = crop_gray[:, -half_width:][:, ::-1]
        symmetry_error = float(np.mean(np.abs(left_half - right_half)))
        angle_ok = symmetry_error <= 52.0
        detector_available = self._cascade is not False
        centered = abs(center_x - 0.5) <= 0.18 and abs(center_y - 0.5) <= 0.20
        distance_ok = 0.28 <= width_ratio <= 0.88
        light_ok = 35.0 <= brightness <= 225.0
        sharp_ok = sharpness >= 4.0
        geometry_ok = angle_ok and (
            centered and distance_ok
            if detector_available
            else True
        )

'''
    backend = backend.replace(accepted, accepted + metrics, 1)
    face_field = '            "face_box": face_box,'
    alignment_fields = '''            "face_box": face_box,
            "alignment": {
                "ready": bool(geometry_ok and light_ok and sharp_ok),
                "face_detected": bool(face_detected),
                "detector_available": bool(detector_available),
                "centered": bool(centered),
                "distance_ok": bool(distance_ok),
                "angle_ok": bool(angle_ok),
                "light_ok": bool(light_ok),
                "sharp_ok": bool(sharp_ok),
                "center_x": round(center_x, 4),
                "center_y": round(center_y, 4),
                "face_width_ratio": round(width_ratio, 4),
                "brightness": round(brightness, 1),
                "sharpness": round(sharpness, 1),
                "symmetry_error": round(symmetry_error, 1),
            },'''
    if face_field not in backend:
        raise SystemExit("[FAIL] face_box 응답 필드를 찾지 못했습니다.")
    backend = backend.replace(face_field, alignment_fields, 1)
    backend_path.write_text(backend, encoding="utf-8")

html_path = Path("templates/index.html")
html = html_path.read_text(encoding="utf-8")
if 'id="pet-face-align"' not in html:
    anchor = '        <div class="pet-yoga-target-card" id="pet-yoga-target-card">'
    guide = '''        <div class="pet-face-align" id="pet-face-align" hidden>
          <div class="pet-face-oval" id="pet-face-oval"><b id="pet-face-countdown">3</b></div>
          <p id="pet-face-hint">얼굴을 선 안에 맞추고 정면을 봐주세요</p>
        </div>
'''
    if anchor not in html:
        raise SystemExit("[FAIL] 레이드 target card를 찾지 못했습니다.")
    html = html.replace(anchor, guide + anchor, 1)
for filename in ("css/game_v3.css", "js/pet_v3.js"):
    pattern = rf'''(\{{\{{\s*url_for\('static',\s*filename='{re.escape(filename)}'\)\s*\}}\}})(?:\?v=[^"\s<]*)?'''
    html, count = re.subn(pattern, r'\1?v=face-align-big-o5', html, count=1)
    if count != 1:
        raise SystemExit(f"[FAIL] index.html 자산 경로 없음: {filename}")
html_path.write_text(html, encoding="utf-8")

css_path = Path("static/css/game_v3.css")
css = css_path.read_text(encoding="utf-8")
if "FACE-ALIGN-V5" not in css:
    css += '''

/* FACE-ALIGN-V5: 레이드 시작 전 정면/거리 3초 확인 */
.pet-face-align[hidden] { display:none !important; }
.pet-face-align { position:absolute; inset:0; z-index:6; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:10px; pointer-events:none; background:radial-gradient(ellipse at center,transparent 0 27%,rgba(8,6,11,.18) 42%,rgba(8,6,11,.62) 100%); }
.pet-face-oval { width:min(48%,210px); aspect-ratio:3/4; display:grid; place-items:center; border:3px solid #ffcf69; border-radius:48% 48% 46% 46%; box-shadow:0 0 0 999px rgba(5,3,8,.12),0 0 24px rgba(255,207,105,.45); transition:.18s; }
.pet-face-oval.ready { border-color:#72efb1; box-shadow:0 0 0 999px rgba(5,3,8,.12),0 0 30px rgba(114,239,177,.62); }
.pet-face-oval b { display:grid; place-items:center; width:54px; height:54px; color:#fff; background:rgba(25,17,32,.72); border:1px solid rgba(255,255,255,.3); border-radius:50%; font-size:25px; text-shadow:0 2px 8px #000; }
.pet-face-align p { max-width:82%; margin:0; padding:7px 12px; color:#fff; background:rgba(20,12,28,.78); border-radius:999px; font-size:11px; font-weight:700; text-align:center; }
.pet-yoga-modal.is-aligning .pet-boss-row { opacity:.34; }
.pet-yoga-modal.is-aligning .pet-yoga-target-card { opacity:.28; }
@media(max-width:560px){ .pet-face-oval { width:min(46%,170px); } .pet-face-align p { font-size:10px; } }
'''
css_path.write_text(css, encoding="utf-8")

js_path = Path("static/js/pet_v3.js")
js = js_path.read_text(encoding="utf-8")
if "ALIGN_MS=3000" not in js:
    js = js.replace(
        "const FACE_KEYS=Object.keys(FACE_CLASSES), RAID_MS=30000, HOLD_MS=430, BOSS_MAX_HP=100;",
        "const FACE_KEYS=Object.keys(FACE_CLASSES), RAID_MS=30000, HOLD_MS=430, BOSS_MAX_HP=100;\nconst ALIGN_MS=3000, ALIGN_GRACE_MS=450, SCORE_HISTORY_SIZE=4;\nconst FACE_SCORE_FLOOR={brow_raise:.42,cheek_lift:.42,lip_pucker:.40,big_o:.28};",
        1,
    )
    js = js.replace(
        'function setTarget(key){raid.target=key;raid.holdSince=null;',
        'function setTarget(key){raid.target=key;raid.holdSince=null;raid.scoreHistory=[];',
        1,
    )
    hud = '''function updateRaidHud(){
  petQs("#pet-raid-score").textContent=raid.score;
  petQs("#pet-raid-combo").textContent=`COMBO ${raid.combo}`;
  petQs("#pet-boss-hp").style.width=`${Math.max(0,raid.hp)}%`;
  petQs("#pet-boss-hp-label").textContent=`${Math.max(0,raid.hp)} / ${BOSS_MAX_HP}`;
}'''
    helpers = r'''
const raidDelay=(ms)=>new Promise(resolve=>setTimeout(resolve,ms));
function predictionScore(prediction,key){return Number(prediction?.scores?.[key]||0);}
function alignmentProblem(prediction){
  const alignment=prediction?.alignment||{};
  if(alignment.light_ok===false)return "조명이 너무 어둡거나 밝아요";
  if(alignment.sharp_ok===false)return "카메라를 고정하고 얼굴에 초점을 맞춰주세요";
  if(alignment.detector_available&&alignment.face_detected===false)return "얼굴을 타원 안으로 옮겨주세요";
  if(alignment.detector_available&&alignment.centered===false)return "얼굴을 화면 중앙에 맞춰주세요";
  if(alignment.detector_available&&alignment.distance_ok===false)return "얼굴 크기를 타원에 맞춰 거리를 조절하세요";
  if(alignment.angle_ok===false)return "고개를 기울이지 말고 카메라 정면을 봐주세요";
  if(alignment.ready===false)return "얼굴을 타원 안에 맞춰주세요";
  const neutral=predictionScore(prediction,"neutral"),gamePeak=Math.max(...FACE_KEYS.map(key=>predictionScore(prediction,key)));
  const forward=prediction.label==="neutral"||neutral>=.25||(prediction.label==="other"&&gamePeak<.40);
  return forward?null:"입을 다물고 정면을 바라봐주세요";
}
function averagedRaidScores(prediction){
  const scores=Object.fromEntries(FACE_KEYS.map(key=>[key,predictionScore(prediction,key)]));
  raid.scoreHistory.push(scores);if(raid.scoreHistory.length>SCORE_HISTORY_SIZE)raid.scoreHistory.shift();
  return Object.fromEntries(FACE_KEYS.map(key=>[key,raid.scoreHistory.reduce((sum,item)=>sum+item[key],0)/raid.scoreHistory.length]));
}
function targetRecognized(prediction){
  const averaged=averagedRaidScores(prediction),target=raid.target,baseline=Number(raid.baselineScores?.[target]||0);
  const threshold=Math.max(FACE_SCORE_FLOOR[target],baseline+(target==="big_o"?.08:.12));
  const targetScore=averaged[target],gamePeak=Math.max(...FACE_KEYS.map(key=>averaged[key])),margin=target==="big_o"?.14:.07;
  return {matched:targetScore>=threshold&&targetScore>=gamePeak-margin,score:targetScore,threshold};
}
async function alignFaceBeforeRaid(){
  const currentRaid=raid,guide=petQs("#pet-face-align"),oval=petQs("#pet-face-oval"),countdown=petQs("#pet-face-countdown"),hintEl=petQs("#pet-face-hint");
  currentRaid.phase="aligning";currentRaid.baselineScores={};currentRaid.baselineCount=0;
  const sums={};Object.keys(FACE_CLASSES).concat(["neutral","other"]).forEach(key=>{sums[key]=0;});
  guide.hidden=false;petQs(".pet-yoga-modal")?.classList.add("is-aligning");petQs("#pet-yoga-step").textContent="ALIGN";petQs("#pet-raid-timer").textContent="READY";
  let stableSince=null,missSince=null;
  while(raid===currentRaid&&currentRaid.phase==="aligning"){
    const prediction=await predictExpression();if(!prediction){await raidDelay(100);continue;}
    const problem=alignmentProblem(prediction),now=performance.now();
    if(problem===null){
      if(stableSince===null)stableSince=now;missSince=null;oval.classList.add("ready");currentRaid.baselineCount++;
      Object.keys(sums).forEach(key=>{sums[key]+=predictionScore(prediction,key);});
      const held=now-stableSince,remaining=Math.max(0,ALIGN_MS-held);
      countdown.textContent=remaining>0?String(Math.max(1,Math.ceil(remaining/1000))):"GO";
      hintEl.textContent=remaining>0?`정면 유지 ${Math.ceil(remaining/100)/10}초`:"정렬 완료!";
      petQs("#pet-yoga-progress").style.width=`${Math.min(100,held/ALIGN_MS*100)}%`;
      if(held>=ALIGN_MS){
        Object.keys(sums).forEach(key=>{currentRaid.baselineScores[key]=sums[key]/Math.max(1,currentRaid.baselineCount);});
        currentRaid.phase="ready";guide.hidden=true;oval.classList.remove("ready");petQs(".pet-yoga-modal")?.classList.remove("is-aligning");petQs("#pet-yoga-progress").style.width="0%";return true;
      }
    }else{
      oval.classList.remove("ready");hintEl.textContent=problem;countdown.textContent="3";if(missSince===null)missSince=now;
      if(now-missSince>ALIGN_GRACE_MS){stableSince=null;currentRaid.baselineCount=0;Object.keys(sums).forEach(key=>{sums[key]=0;});petQs("#pet-yoga-progress").style.width="0%";}
    }
    await raidDelay(120);
  }
  return false;
}'''
    if hud not in js:
        raise SystemExit("[FAIL] updateRaidHud 블록을 찾지 못했습니다.")
    js = js.replace(hud, hud + helpers, 1)

    inference = r'''async function inferenceTick(){
  if(!raid?.running)return;
  try{
    const prediction=await predictExpression();if(!raid?.running||!prediction)return;
    const shown=FACE_CLASSES[prediction.label]?.short||({neutral:"중립",other:"기타"}[prediction.label]||prediction.label);
    const recognition=targetRecognized(prediction),targetName=FACE_CLASSES[raid.target].short;
    petQs("#pet-yoga-prediction").textContent=`인식: ${shown} · ${targetName} ${Math.round(recognition.score*100)}% · ${prediction.inference_ms}ms`;
    const now=performance.now(),requiredHold=raid.target==="big_o"?340:HOLD_MS;
    if(recognition.matched){
      if(raid.holdSince===null)raid.holdSince=now;
      const held=now-raid.holdSince;petQs("#pet-yoga-progress").style.width=`${Math.min(100,held/requiredHold*100)}%`;
      if(held>=requiredHold)attack();
    }else{
      if(FACE_KEYS.includes(prediction.label)&&prediction.label!==raid.target&&prediction.confidence>=.55)raid.combo=0;
      raid.holdSince=null;petQs("#pet-yoga-progress").style.width="0%";updateRaidHud();
    }
  }catch(error){console.error(error);petQs("#pet-yoga-prediction").textContent=error.message;petQs("#pet-yoga-prediction").classList.add("pet-model-error");}
  finally{if(raid?.running)inferTimer=setTimeout(inferenceTick,110);}
}'''
    js, count = re.subn(r'async function inferenceTick\(\)\{.*?\n\}\n\nfunction clockTick', inference + '\n\nfunction clockTick', js, count=1, flags=re.S)
    if count != 1:
        raise SystemExit("[FAIL] inferenceTick 교체 실패")

    flow = r'''function resetRaidUI(){
  petQs("#pet-face-align").hidden=true;petQs("#pet-face-oval")?.classList.remove("ready");petQs(".pet-yoga-modal")?.classList.remove("is-aligning");
  petQs("#pet-yoga-target-card").style.display="block";petQs("#pet-boss-icon").textContent="👾";petQs("#pet-yoga-prediction").classList.remove("pet-model-error");
  petQs("#pet-yoga-body").innerHTML='<p class="pet-yoga-note">먼저 얼굴을 정면으로 3초 맞춘 뒤 레이드가 시작돼요. BIG O는 입을 세로로 크게 벌려 잠깐 유지하세요.</p><div class="pet-skill-legend"><span>🤨 눈썹</span><span>😄 볼</span><span>😗 입술</span><span>😮 BIG O</span></div>';
}

async function beginRaid(){
  clearTimeout(inferTimer);cancelAnimationFrame(raidTimer);stopRaidCamera();resetRaidUI();
  raid={running:false,phase:"setup",hp:BOSS_MAX_HP,score:0,combo:0,bestCombo:0,actions:0,target:null,holdSince:null,cameraMode:"server",startedAt:0,baselineScores:{},scoreHistory:[]};updateRaidHud();
  petQs("#pet-raid-timer").textContent="READY";petQs("#pet-yoga-target").textContent="얼굴 정렬 준비 중...";petQs("#pet-yoga-prediction").textContent="카메라를 확인하고 있어요";modalPlayer.play("scan");
  try{
    await checkModel();await startRaidCamera();const aligned=await alignFaceBeforeRaid();if(!aligned||raid?.phase!=="ready")return;
    setTarget(nextTarget());petQs("#pet-yoga-prediction").textContent="정렬 완료 · 레이드 시작!";raid.running=true;raid.phase="playing";raid.startedAt=performance.now();petQs("#pet-raid-timer").textContent="30.0";petQs("#pet-yoga-step").textContent="MODEL · LIVE";clockTick();inferenceTick();
  }catch(error){petQs("#pet-face-align").hidden=true;petQs(".pet-yoga-modal")?.classList.remove("is-aligning");petQs("#pet-yoga-target").textContent="레이드를 시작할 수 없어요";petQs("#pet-yoga-prediction").textContent=error.message;petQs("#pet-yoga-prediction").classList.add("pet-model-error");}
}

function closeYogaModal(){
  if(raid){raid.running=false;raid.phase="closed";}clearTimeout(inferTimer);cancelAnimationFrame(raidTimer);stopRaidCamera();petQs("#pet-yoga-modal-bg").classList.remove("show");resetRaidUI();
}'''
    js, count = re.subn(r'function resetRaidUI\(\)\{.*?\n\}\n\nfunction openYogaModal', flow + '\nfunction openYogaModal', js, count=1, flags=re.S)
    if count != 1:
        raise SystemExit("[FAIL] 레이드 시작 흐름 교체 실패")
    js_path.write_text(js, encoding="utf-8")

print("[OK] 얼굴 정렬 3초 + BIG O 보정 적용 완료")
PY

python3 -m py_compile face_expression_model.py
if command -v node >/dev/null 2>&1; then node --check static/js/pet_v3.js; fi

echo "[OK] 백업: $BACKUP_DIR"
echo "[NEXT] 서버를 Ctrl+C로 종료한 뒤 ./run_jetson.sh"
