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

## Jetson 실행

```bash
chmod +x deploy/jetson/install_runtime.sh deploy/jetson/run_runtime.sh
./deploy/jetson/install_runtime.sh
./deploy/jetson/run_runtime.sh --check
./deploy/jetson/run_runtime.sh --host 0.0.0.0
```

`--check`에서 TensorRT engine 세 개, CUDA Runtime, MediaPipe, 카메라가 준비돼야 정상입니다.
PyTorch 설치 여부는 더 이상 실행 조건이 아닙니다.

## 검증 범위

Windows에서 전체 Python 문법 검사와 파일/SHA/경로 정적 검사를 수행했습니다.
TensorRT engine deserialize, CUDA 실행, MediaPipe 카메라 입력은 대상 Jetson에서 위
`--check` 명령으로 최종 확인해야 합니다.
