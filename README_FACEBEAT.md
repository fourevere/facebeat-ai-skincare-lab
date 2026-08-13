# LUMI SKIN v3 — FACE BEAT Tamagotchi Raid

기존 LUMI 피부 분석·Ollama 상담·피부요정에 직접 학습한 FACE BEAT 분류 모델과
30초 표정 보스전을 결합한 Jetson용 Flask 앱입니다.

## 가져온 게임 요소

- 표정 동작이 공격으로 이어지는 실시간 전투
- 제한 시간, 보스 HP, 점수, 콤보, 결과 보상
- 일일 운동 기록과 최고 점수

기존 GitHub 프로젝트의 Django Channels/Redis 멀티플레이와 랜드마크 임계값 코드는
가져오지 않았습니다. Jetson 단독 실행을 유지하면서 직접 학습한 6클래스 모델이
모든 동작을 판정합니다.

> **범위 안내:** 이번에 연결한 학습 모델은 얼굴 표정 6클래스 모델입니다. 피부 수분·유분 등
> 기존 피부 분석값은 여전히 `model_adapter.py`의 데모 출력이므로 실제 피부 모델이 생기면
> 그 어댑터를 별도로 교체해야 합니다.

## 모델 클래스

| 모델 출력 | 게임 역할 |
|---|---|
| `brow_raise` | 리프트 빔 |
| `cheek_lift` | 글로우 차지 |
| `lip_pucker` | 퍼커 샷 |
| `big_o` | 오로라 웨이브 |
| `neutral`, `other` | 대기/오작동 방지 |

기본 모델은 `models/facebeat_yolo26s_best.pt`입니다. ONNX 원본과 학습 평가 리포트도
같은 폴더에 보관되어 있습니다.

## Jetson 실행

```bash
unzip lumi_skin_jetson_v3_facebeat.zip
cd lumi_skin_jetson_v3
cp .env.example .env
chmod +x run_jetson.sh
./run_jetson.sh
```

같은 네트워크에서 `http://JETSON_IP:5000`으로 접속합니다. 브라우저 카메라 권한을
쓸 수 없는 HTTP 환경에서는 레이드가 자동으로 Jetson의 `CAMERA_SOURCE`를 사용합니다.

### CUDA/TensorRT 필수 준비

최종 실행은 CPU 폴백이 아니라 Jetson GPU의 TensorRT `.engine`을 사용합니다.
먼저 현재 Python이 CUDA와 TensorRT를 사용할 수 있는지 검사하세요.

```bash
python3 check_jetson_gpu.py
```

반드시 `[OK]`가 출력된 다음 Jetson에서 FP16 engine을 생성합니다.

```bash
source .venv/bin/activate
python export_facebeat_engine.py
```

변환 후 `.env`를 변경합니다.

```bash
FACE_MODEL_PATH=models/facebeat_yolo26s_best.engine
FACE_MODEL_DEVICE=0
FACEBEAT_REQUIRE_CUDA=1
```

`torch.cuda.is_available(): False`라면 일반 PyPI PyTorch가 아니라 JetPack 버전과 맞는
NVIDIA CUDA PyTorch/torchvision부터 설치해야 합니다. 자세한 진단·설치 순서는
[`JETSON_TENSORRT.md`](JETSON_TENSORRT.md)를 따르세요.
설치 중 `torch 2.13.0+cu130`이 들어와 기존 Jetson CUDA 환경을 덮어썼다면:

```bash
chmod +x recover_jetson_venv.sh
./recover_jetson_venv.sh
```
## 확인 API

- `GET /api/health`: 앱·모델 경로 상태
- `GET /api/face-yoga/status`: 모델 파일/클래스/임계값
- `POST /api/face-yoga/predict`: multipart `frame` JPEG 또는 Jetson 현재 프레임 추론
- `POST /api/pet/yoga-complete`: 점수·공격 횟수·승리 여부를 저장하고 보상 계산

## 보상과 저장

피부요정의 레벨, EXP, 코인, 총 레이드 수, 최고점수와 업적은 기존과 같은
`data/pet_state.sqlite3`에 저장됩니다. v2 DB를 사용해도 새 컬럼만 자동 추가합니다.
첫 일일 완료는 광채/진정 보너스를 주고, 이후 재도전도 점수·EXP·코인을 기록합니다.

> 표정 분류와 피부 스탯은 게임/습관 형성 기능이며 의료 진단이 아닙니다.
