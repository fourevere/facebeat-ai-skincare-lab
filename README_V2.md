# LUMI SKIN AI — Jetson + Ollama

메인 홈, 젯슨 웹캠 촬영, 분석 진행 화면, 피부 지표와 화장품 추천, Ollama AI 상담을 한 프로젝트에 묶은 Flask 웹 애플리케이션입니다. 화면에는 메이플스토리 서체가 로컬 파일로 포함되어 있어 인터넷 없이도 동일한 글꼴을 사용합니다.

## 1. 빠른 실행

```bash
unzip lumi_skin_jetson.zip
cd lumi_skin_jetson
chmod +x run_jetson.sh
cp .env.example .env
./run_jetson.sh
```

같은 네트워크의 PC에서 젯슨 IP로 접속합니다.

```text
http://젯슨_IP:5000
```

예: `http://10.10.20.59:5000`

카메라가 `/dev/video1`이라면 `.env`의 값을 변경합니다.

```bash
CAMERA_SOURCE=1
```

## 2. Ollama 준비

Ollama 서비스가 이미 실행 중이면 `ollama serve`를 또 실행하지 않아도 됩니다.

```bash
ollama list
ollama pull gemma3:4b
curl http://127.0.0.1:11434/api/tags
```

다른 모델을 쓸 때는 `.env`를 변경합니다.

```bash
OLLAMA_MODEL=gemma3:4b
OLLAMA_BASE_URL=http://127.0.0.1:11434
```

`/api/chat`은 화면에 나온 피부 타입, 6개 지표, 추천 제품 3개, 적합도와 추천 이유, 최근 대화를 하나의 시스템 프롬프트로 Ollama에 전달합니다. Ollama가 꺼져 있으면 UI 점검을 위해 데모 응답으로 자동 전환됩니다.

## 3. 실제 피부 모델 연결

`model_adapter.py`의 `analyze_skin(frame_bgr)`만 실제 TensorRT/ONNX/PyTorch 추론 코드로 교체하면 됩니다. 반환 형식은 현재 데모 딕셔너리를 유지하세요.

현재 기본 분석값은 UI와 Ollama 연동을 시험하기 위한 데모입니다. 발표에서 실제 AI 분석이라고 설명하려면 반드시 실제 모델 출력으로 교체해야 합니다.

## 4. 제품 DB 변경

`data/products.json`에 실제 크롤링·정제한 제품 데이터를 넣으면 됩니다. `brand`, `name`, `category`, `score`, `tags`, `reason`, `pack` 필드를 유지하세요.

## 5. 주요 API

- `GET /api/health`: 서버 상태
- `GET /api/camera-status`: 카메라 장치와 프레임 상태
- `GET /video_feed`: 젯슨 웹캠 MJPEG 스트림
- `POST /api/analyze`: 현재 카메라 프레임 분석
- `POST /api/analyze?sample=1`: 카메라 없이 데모 결과 생성
- `POST /api/chat`: 분석 결과 ID와 대화 내용을 Ollama에 전달

## 6. 글꼴

`static/fonts`에 메이플스토리 Light/Bold 웹폰트와 사용 조건 파일을 포함했습니다. 화면 하단에도 서체 출처를 표시합니다.
