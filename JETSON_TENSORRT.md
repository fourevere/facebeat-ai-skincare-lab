# FACE BEAT Jetson CUDA/TensorRT 준비

`Invalid CUDA 'device=0'`와 `torch.cuda.is_available(): False`가 함께 나오면
현재 Python이 Jetson GPU를 사용할 수 없는 상태입니다. TensorRT `.engine` 변환 전에
JetPack과 맞는 CUDA PyTorch/torchvision을 먼저 준비해야 합니다.

## 1. 현재 환경 진단

Jetson 터미널에서 프로젝트 폴더로 이동한 뒤 실행합니다.

```bash
python3 check_jetson_gpu.py
```

`jetpack`, `l4t`, `python`, `torch`, `torch_cuda_build`, `cuda_available`,
`torchvision`, `tensorrt`가 출력됩니다. 마지막이 `[OK]`여야 다음 단계로 갈 수 있습니다.

CUDA가 `false`라면 일반 `pip install torch`를 반복하지 마세요. 출력된 JetPack/Python
버전에 맞춰 NVIDIA의 Jetson용 PyTorch wheel과 호환 torchvision을 설치해야 합니다.

- NVIDIA 공식 설치 문서:
  https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/
- NVIDIA 호환성 표:
  https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html
- Ultralytics Jetson 가이드:
  https://docs.ultralytics.com/guides/nvidia-jetson/

JetPack 버전이 확정되지 않은 상태에서 임의 wheel URL을 설치하면 Python ABI, CUDA,
torchvision이 어긋날 수 있습니다. `check_jetson_gpu.py`의 전체 출력을 기준으로 wheel을
선택하세요.

## 2. 기존 가상환경 주의

이전에 `.venv` 안에 CPU용 PyTorch가 설치됐다면 시스템의 정상 CUDA PyTorch보다 먼저
불러올 수 있습니다. 먼저 아래를 비교합니다.

```bash
python3 -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
.venv/bin/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

시스템 Python만 `True`라면 기존 `.venv`를 다른 이름으로 보관한 뒤
`python3 -m venv --system-site-packages .venv`로 다시 만드는 방식이 안전합니다.
### `torch 2.13.0+cu130`이 설치된 경우

Jetson 시스템 Python은 CUDA가 정상인데 `pip install -r requirements.txt` 후
가상환경만 CUDA 13 PyTorch로 바뀌었다면 다음 복구 스크립트를 사용하세요.

```bash
chmod +x recover_jetson_venv.sh
./recover_jetson_venv.sh
```

기존 `.venv`는 `.venv_cu13_bad_날짜시간`으로 보관되며 삭제하지 않습니다. 새 환경은
시스템의 Jetson CUDA PyTorch/torchvision/OpenCV/TensorRT를 상속합니다. Ultralytics는
`--no-deps`로 설치하므로 PyPI CUDA 13 PyTorch가 다시 들어오지 않습니다.

## 3. Jetson에서 FP16 engine 생성

진단이 `[OK]`가 된 다음 실행합니다.

```bash
source .venv/bin/activate
python export_facebeat_engine.py
```

기본 입력 크기 224, batch 1, FP16, GPU 0으로 변환하며, 생성된 engine을 다시 열어
현재 Jetson에서 로드 가능한지도 확인합니다. TensorRT engine은 생성 GPU 아키텍처와
CUDA/TensorRT 런타임에 종속되므로 실제 배포할 Jetson에서 생성하는 것이 안전합니다.

## 4. engine으로 서버 실행

`.env`를 다음처럼 바꿉니다.

```bash
FACE_MODEL_PATH=models/facebeat_yolo26s_best.engine
FACE_MODEL_DEVICE=0
FACEBEAT_REQUIRE_CUDA=1
```

그 다음:

```bash
./run_jetson.sh
```

실행 스크립트는 패키지 설치 전후에 CUDA PyTorch, torchvision, TensorRT를 검사합니다.
따라서 CPU용 PyTorch 상태에서 조용히 서버가 실행되는 일을 막습니다.
