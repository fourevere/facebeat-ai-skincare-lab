from __future__ import annotations

import atexit
import json
import os
import threading
import time
import uuid
import urllib.error
import urllib.request
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template, request, url_for

from face_expression_model import face_expression_model
from model_adapter import analyze_skin
from pet_state_v3 import PetStateDB

try:
    import cv2
    import numpy as np
except ImportError:  # PC에서 UI·샘플 API만 시험할 때도 서버가 시작되도록 허용합니다.
    cv2 = None
    np = None


BASE_DIR = Path(__file__).resolve().parent
CAPTURE_DIR = BASE_DIR / "static" / "captures"
CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
PET_DB_PATH = Path(
    os.getenv("PET_DB_PATH", str(BASE_DIR / "data" / "pet_state.sqlite3"))
).expanduser().resolve()
pet_db = PetStateDB(PET_DB_PATH)

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False
app.json.ensure_ascii = False

with (BASE_DIR / "data" / "products.json").open("r", encoding="utf-8") as file:
    PRODUCTS = json.load(file)

ANALYSES: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
ANALYSIS_LOCK = threading.Lock()


class JetsonCamera:
    def __init__(self) -> None:
        self.source_text = os.getenv("CAMERA_SOURCE", "0")
        self.width = int(os.getenv("CAMERA_WIDTH", "640"))
        self.height = int(os.getenv("CAMERA_HEIGHT", "480"))
        self.fps = int(os.getenv("CAMERA_FPS", "30"))
        self.capture: cv2.VideoCapture | None = None
        self.lock = threading.Lock()
        self.last_error: str | None = None

    def _source(self) -> int | str:
        return int(self.source_text) if self.source_text.isdigit() else self.source_text

    def _open_locked(self) -> bool:
        if cv2 is None:
            self.last_error = "OpenCV(cv2)가 설치되어 있지 않습니다."
            return False
        if self.capture is not None and self.capture.isOpened():
            return True
        self.close_locked()
        source = self._source()
        backend = cv2.CAP_V4L2 if isinstance(source, int) and hasattr(cv2, "CAP_V4L2") else cv2.CAP_ANY
        self.capture = cv2.VideoCapture(source, backend)
        if not self.capture.isOpened():
            self.last_error = f"카메라 {self.source_text}을(를) 열 수 없습니다."
            self.close_locked()
            return False
        if isinstance(source, int):
            self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.capture.set(cv2.CAP_PROP_FPS, self.fps)
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.last_error = None
        return True

    def read(self) -> tuple[bool, Any | None]:
        with self.lock:
            if not self._open_locked():
                return False, None
            assert self.capture is not None
            ok, frame = self.capture.read()
            if not ok or frame is None:
                self.last_error = "카메라에서 프레임을 읽지 못했습니다."
                return False, None
            return True, frame

    def snapshot(self) -> Any | None:
        frame = None
        for _ in range(3):
            ok, current = self.read()
            if ok:
                frame = current
        return frame

    def status(self) -> dict[str, Any]:
        ok, frame = self.read()
        return {
            "opened": bool(ok),
            "has_frame": bool(ok and frame is not None),
            "source": self.source_text,
            "width": int(frame.shape[1]) if ok else None,
            "height": int(frame.shape[0]) if ok else None,
            "error": self.last_error,
        }

    def close_locked(self) -> None:
        if self.capture is not None:
            self.capture.release()
        self.capture = None

    def close(self) -> None:
        with self.lock:
            self.close_locked()


camera = JetsonCamera()
atexit.register(camera.close)


def mjpeg_stream():
    while True:
        ok, frame = camera.read()
        if not ok:
            time.sleep(0.15)
            continue
        if cv2 is None:
            return
        encoded_ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not encoded_ok:
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + encoded.tobytes() + b"\r\n"


def save_analysis(result: dict[str, Any]) -> None:
    with ANALYSIS_LOCK:
        ANALYSES[result["analysis_id"]] = result
        while len(ANALYSES) > 20:
            ANALYSES.popitem(last=False)


def get_analysis(analysis_id: str | None) -> dict[str, Any] | None:
    with ANALYSIS_LOCK:
        if analysis_id and analysis_id in ANALYSES:
            return ANALYSES[analysis_id]
        return next(reversed(ANALYSES.values()), None) if ANALYSES else None


AVOID_KEYWORDS: dict[str, list[str]] = {
    "향료": ["향료", "fragrance", "perfume"],
    "에탄올·변성알코올": ["에탄올", "알코올", "alcohol"],
    "에센셜오일": ["에센셜오일", "essential oil"],
    "AHA·BHA·PHA": ["aha", "bha", "pha"],
}

CONCERN_KEYWORDS: dict[str, list[str]] = {
    "색소침착·기미·칙칙함": ["미백", "브라이트닝", "칙칙", "색소", "비타민c"],
    "모공": ["모공", "피지"],
    "주름": ["주름", "탄력", "콜라겐"],
    "여드름·뾰루지": ["여드름", "트러블", "살리실산", "티트리"],
    "붉어짐·홍조": ["홍조", "진정", "병풀", "레드"],
    "과각질·악건성": ["보습", "세라마이드", "각질"],
    "피부처짐·탄력저하": ["탄력", "리프팅"],
    "민감성·자극감": ["저자극", "무향", "민감"],
}


def _product_text(product: dict[str, Any]) -> str:
    return " ".join(
        [product.get("name", ""), product.get("category", ""), product.get("reason", ""), *product.get("tags", [])]
    ).lower()


def apply_survey(result: dict[str, Any], survey: dict[str, Any] | None) -> dict[str, Any]:
    """설문(Q0~Q8) 결과를 AI 촬영 분석 결과와 합쳐 추천 목록을 조정합니다."""
    result["survey"] = survey
    result["severity_alert"] = bool(survey and survey.get("severity") == "심한 증상")

    if not survey:
        return result

    if result["severity_alert"]:
        result["products"] = []
        result["coach_tip"] = "설문에서 심한 피부 증상이 확인되어 제품 추천은 보류했어요. 피부과 상담을 먼저 권장드려요."
        return result

    products = list(result["products"])

    avoid_groups = [g for g in (survey.get("avoid_groups") or []) if g != "없음"]
    if avoid_groups:
        keep = []
        for product in products:
            text = _product_text(product)
            excluded = any(
                keyword.lower() in text
                for group in avoid_groups
                for keyword in AVOID_KEYWORDS.get(group, [])
            )
            if not excluded:
                keep.append(product)
        products = keep

    concern_priority = survey.get("concern_priority") or []
    if concern_priority:
        def concern_bonus(product: dict[str, Any]) -> int:
            text = _product_text(product)
            return sum(
                5
                for concern in concern_priority
                for keyword in CONCERN_KEYWORDS.get(concern, [])
                if keyword.lower() in text
            )
        products = sorted(products, key=lambda p: (concern_bonus(p), p.get("score", 0)), reverse=True)

    result["products"] = products
    return result


def make_analysis(frame: Any | None, sample: bool, survey: dict[str, Any] | None = None) -> dict[str, Any]:
    analysis = analyze_skin(frame)
    analysis_id = uuid.uuid4().hex
    image_url = None
    if frame is not None and cv2 is not None:
        filename = f"analysis_{analysis_id}.jpg"
        cv2.imwrite(str(CAPTURE_DIR / filename), frame)
        image_url = url_for("static", filename=f"captures/{filename}")
    result = {
        "analysis_id": analysis_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "image_url": image_url,
        "sample": sample,
        **analysis,
        "products": list(PRODUCTS),
    }
    result = apply_survey(result, survey)
    if result["severity_alert"]:
        result["initial_message"] = (
            "설문에서 심한 피부 증상이 확인돼서 제품 추천은 잠시 보류할게요. 가까운 시일 내에 피부과 상담을 권장드려요. "
            "그래도 궁금한 점이 있으면 편하게 물어보세요."
        )
    else:
        result["initial_message"] = (
            f"분석이 완료됐어요. 현재는 {result['skin_type_prefix']} {result['skin_type']}로 보여요. "
            f"{result['coach_tip']} 피부 수치와 추천 제품을 모두 확인했으니 궁금한 점을 물어보세요."
        )
    save_analysis(result)
    return result


def ollama_system_prompt(analysis: dict[str, Any]) -> str:
    context = {
        "피부타입": f"{analysis['skin_type_prefix']} {analysis['skin_type']}",
        "신뢰도": analysis["confidence"],
        "요약": analysis["summary"],
        "피부지표": analysis["metrics"],
        "추천제품": analysis["products"],
        "오늘의코칭": analysis["coach_tip"],
    }
    if analysis.get("survey"):
        context["설문프로필"] = analysis["survey"]
    if analysis.get("severity_alert"):
        context["주의"] = "설문에서 심한 피부 증상이 보고되었습니다. 제품 추천보다 피부과 상담을 우선 권유하세요."
    return (
        "당신은 온디바이스 화장품 추천 AI 'LUMI'입니다. 아래 JSON은 방금 실제 화면에 표시된 사용자의 분석 결과입니다. "
        "반드시 이 수치와 추천 제품을 근거로 답하세요. 의학적 진단을 하거나 치료 효과를 단정하지 마세요. "
        "답변은 친절하고 구체적인 한국어로 3~7문장 정도 작성하세요. 모르는 정보는 추측하지 마세요.\n\n"
        f"[현재 분석 결과]\n{json.dumps(context, ensure_ascii=False, indent=2)}"
    )


def demo_answer(question: str, analysis: dict[str, Any]) -> str:
    if analysis.get("severity_alert") or not analysis.get("products"):
        return "지금은 설문에서 확인된 증상 때문에 제품 추천을 보류한 상태예요. 우선 피부과에서 정확한 진단을 받아보시고, 이후에 다시 분석을 진행해 주세요."
    first = analysis["products"][0]
    if any(word in question for word in ("피해야", "주의", "성분")):
        return "현재 홍조와 수분 부족이 보여 고함량 AHA·BHA, 레티놀, 에탄올이 강한 제품을 한꺼번에 사용하는 것은 피해주세요. 새 제품은 턱선에 소량 테스트한 뒤 사용하는 편이 안전합니다."
    if any(word in question for word in ("순서", "루틴", "저녁", "아침")):
        return f"오늘 저녁은 ① 순한 약산성 세안 ② {first['name']} ③ 세라마이드 크림 순서가 좋아요. 붉은 기가 있는 날에는 각질 제거와 스크럽은 쉬어주세요."
    if any(word in question for word in ("1순위", "이유", "제품")):
        return f"1순위 {first['name']}은 현재 피부 지표와 {first['score']}% 적합도를 함께 고려한 선택이에요. {', '.join(first['tags'])} 성분 조합이 수분 부족과 진정 관리에 잘 맞습니다."
    return f"현재 결과는 {analysis['skin_type_prefix']} {analysis['skin_type']}에 가깝습니다. {analysis['summary']} 사용 중인 제품명을 알려주시면 추천 목록과 함께 루틴을 정리해 드릴게요."


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/pet")
def pet_get():
    return jsonify(pet_db.get())


@app.post("/api/pet/checkin")
def pet_checkin():
    payload = request.get_json(silent=True) or {}
    key = str(payload.get("key", "")).strip()
    if key not in {"cleanse", "sunscreen", "moisturize"}:
        return jsonify({"error": "key는 cleanse, sunscreen, moisturize 중 하나여야 합니다."}), 400
    try:
        return jsonify(pet_db.checkin(key))
    except ValueError as exception:
        return jsonify({"error": str(exception)}), 400


@app.post("/api/pet/yoga-complete")
def pet_yoga_complete():
    payload = request.get_json(silent=True) or {}
    score = max(0, min(99999, int(payload.get("score", 0))))
    actions = max(0, min(999, int(payload.get("actions", 0))))
    victory = bool(payload.get("victory", False))
    return jsonify(pet_db.yoga_complete(score=score, actions=actions, victory=victory))


@app.get("/api/face-yoga/status")
def face_yoga_status():
    return jsonify(face_expression_model.status())


@app.post("/api/face-yoga/predict")
def face_yoga_predict():
    """브라우저 JPEG 또는 Jetson 카메라 현재 프레임을 FACE BEAT로 분류합니다."""
    frame = None
    uploaded = request.files.get("frame")
    if uploaded is not None:
        if cv2 is None or np is None:
            return jsonify({"error": "OpenCV와 NumPy가 필요합니다."}), 503
        raw = uploaded.read(2_500_000)
        if not raw:
            return jsonify({"error": "빈 이미지입니다."}), 400
        frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        frame = camera.snapshot()
    if frame is None:
        return jsonify({"error": camera.last_error or "카메라 프레임을 가져오지 못했습니다."}), 503
    try:
        return jsonify(face_expression_model.predict(frame))
    except Exception as exception:
        app.logger.exception("face expression inference failed")
        return jsonify({"error": str(exception), "model": face_expression_model.status()}), 500


@app.get("/api/health")
def health():
    return jsonify({
        "ok": True,
        "ollama_model": os.getenv("OLLAMA_MODEL", "gemma3:4b"),
        "face_expression_model": face_expression_model.status(),
    })


@app.get("/api/camera-status")
def camera_status():
    status = camera.status()
    return jsonify(status), 200 if status["opened"] else 503


@app.get("/video_feed")
def video_feed():
    return Response(mjpeg_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.post("/api/analyze")
def analyze():
    sample = request.args.get("sample") == "1"
    payload = request.get_json(silent=True) or {}
    survey = payload.get("survey") if isinstance(payload.get("survey"), dict) else None
    frame = None if sample else camera.snapshot()
    if not sample and frame is None:
        return jsonify({"error": camera.last_error or "카메라 프레임을 가져오지 못했습니다."}), 503
    try:
        return jsonify(make_analysis(frame, sample, survey))
    except Exception as exception:
        app.logger.exception("skin analysis failed")
        return jsonify({"error": f"피부 분석 중 오류가 발생했습니다: {exception}"}), 500


@app.post("/api/chat")
def chat():
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("message", "")).strip()
    if not question:
        return jsonify({"error": "질문을 입력해 주세요."}), 400
    analysis = get_analysis(payload.get("analysis_id"))
    if analysis is None:
        return jsonify({"error": "피부 분석 결과를 먼저 생성해 주세요."}), 409

    messages = [{"role": "system", "content": ollama_system_prompt(analysis)}]
    for item in (payload.get("history") or [])[-8:]:
        role = item.get("role")
        content = str(item.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content[:2000]})
    messages.append({"role": "user", "content": question[:2000]})

    base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "gemma3:4b")
    try:
        body = json.dumps({"model": model, "stream": False, "messages": messages, "options": {"temperature": 0.35}}).encode("utf-8")
        ollama_request = urllib.request.Request(
            f"{base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(ollama_request, timeout=float(os.getenv("OLLAMA_TIMEOUT", "120"))) as response:
            ollama_result = json.loads(response.read().decode("utf-8"))
        content = ollama_result.get("message", {}).get("content", "").strip()
        if not content:
            raise ValueError("Ollama가 빈 답변을 반환했습니다.")
        return jsonify({"message": content, "provider": "ollama", "model": model})
    except Exception as exception:
        app.logger.warning("Ollama unavailable, using demo response: %s", exception)
        return jsonify({"message": demo_answer(question, analysis), "provider": "demo", "model": model})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), threaded=True, debug=False)
