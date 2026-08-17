# TensorRT engine-only 정리본

날짜: 2026-08-14

## 변경 이유

기존 전달본은 세 모델의 실제 추론은 TensorRT engine으로 수행하면서도, 얼굴 전처리 함수를
재사용하기 위해 과거 `skin_total_analysis_aihub.py`를 import했습니다. 이 파일이 시작 시
`torch`, `torchvision`과 Dry/Oily `.pt` 체크포인트를 함께 요구하므로 Jetson의 PyTorch 버전
충돌이 서비스 시작 실패로 이어질 수 있었습니다.

## 변경 내용

- Acne, Dry/Oily, FaceBeat 추론은 기존 TensorRT engine 세 개를 그대로 사용합니다.
- CUDA 메모리는 `libcudart.so`를 직접 쓰는 `TensorRTRunner`가 관리합니다.
- 얼굴 정렬/크롭은 기존 MediaPipe/OpenCV 전처리를 유지합니다.
- 레거시 PyTorch producer와 Dry/Oily `.pt` 체크포인트를 제거했습니다.
- `torch`, `torchvision`, `ultralytics`는 설치·사전 점검·런타임 import 대상이 아닙니다.
- 한글이 깨진 레거시 폴더 대신 `runtime_assets/skin_project` ASCII 경로를 사용합니다.
- ONNX 두 개는 대상 Jetson에서 engine을 재생성할 때 필요하므로 유지합니다.
- Jetson Python 패키지는 루트 `requirements.txt` 하나로 통합했습니다.
- MediaPipe 0.10.18 aarch64 wheel을 `vendor/`에 포함하고 불필요한 Tasks import를 피합니다.
- 설치기는 활성 venv와 무관하게 `/usr/bin/python3`로 `.venv-jetson`을 만듭니다.

## Jetson 실행

```bash
chmod +x deploy/jetson/install_runtime.sh deploy/jetson/run_runtime.sh
./deploy/jetson/install_runtime.sh
./deploy/jetson/run_runtime.sh --check
./deploy/jetson/run_runtime.sh --host 0.0.0.0
```

`--check`에서 TensorRT engine 세 개, CUDA Runtime, MediaPipe, 카메라가 준비돼야 정상입니다.
PyTorch 설치 여부는 더 이상 실행 조건이 아닙니다.

## 웹 UI와 피부요정 DB 복구

- 피부요정 스프라이트와 폰트는 현재 CSS/JS 파일 위치 기준 상대 URL로 읽습니다.
- 분석 대기 화면의 1·2·3 단계와 0~100% 진행률을 복구했습니다.
- 첫 로딩에는 캐릭터 대신 물음표가 보이고, 실제 DB 상태를 받은 뒤 알 또는 캐릭터를 표시합니다.
- 피부요정 진행은 `data/runtime/pet_state.sqlite3`에 자동 저장되고 파일이 없으면 생성됩니다.
- 상품 `catalog.sqlite`는 기존 SHA 고정 읽기 전용 DB로 유지하며 펫 DB와 합치지 않습니다.
- 이 웹/DB 복구는 TensorRT 모델 로더, CUDA runner, 세 `.engine`을 변경하지 않습니다.

## 검증 범위

Windows에서 전체 Python 문법 검사와 파일/SHA/경로 정적 검사를 수행했습니다.
TensorRT engine deserialize, CUDA 실행, MediaPipe 카메라 입력은 대상 Jetson에서 위
`--check` 명령으로 최종 확인해야 합니다.
