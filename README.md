> PC 내장 웹캠으로 카메라와 품질검사만 확인하려면
> [`PC_웹캠_실행방법.md`](PC_웹캠_실행방법.md)를 사용하세요. PC 모드는
> TensorRT 엔진, 피부 분석, FACE BEAT, 제품 추천을 실행하지 않습니다.

## 실행 환경

- Jetson Orin Nano
- CUDA 12.6, TensorRT 10.3
- `/usr/bin/python3` 3.10
- USB 카메라(`/dev/video0`, 기본 camera index 0)

포함된 TensorRT 엔진은 위 환경에서 만든 장치 전용 파일입니다. 다른 GPU, JetPack 또는
TensorRT 버전에서는 로드되지 않을 수 있습니다. 

## 설치 및 실행

프로젝트 폴더에서 아래 명령만 순서대로 실행합니다.

```bash
/usr/bin/python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

모델과 카메라 초기화가 끝나면 터미널에 접속 주소가 표시됩니다.

```text
FACE BEAT 서버가 시작되었습니다.
  http://127.0.0.1:5000
```

Jetson과 같은 로컬 네트워크의 다른 PC에서도 접속하려면 다음처럼 실행합니다.

```bash
python run.py --host 0.0.0.0
```

이때 터미널에 표시되는 Jetson의 LAN 주소로 접속합니다. 신뢰할 수 있는 시연용 로컬
네트워크에서만 외부 접속을 허용하세요.

종료는 `Ctrl+C`입니다. 모델·카메라·카탈로그만 검사하고 종료하려면 다음을 사용합니다.

```bash
python run.py --check
```

## 꼭 알아둘 점

- 가상환경 생성 시 `--system-site-packages`가 반드시 필요합니다. OpenCV와 TensorRT는
  pip 패키지가 아니라 JetPack의 시스템 패키지를 사용합니다.
- `requirements.txt`의 MediaPipe는 원본 0.10.18 aarch64 바이너리를 유지하면서, 이
  런타임에서 쓰지 않는 JAX·오디오·별도 OpenCV 자동 설치 항목만 제거한 wheel입니다.
  따라서 JetPack OpenCV를 덮어쓰지 않고 일반 `pip install -r`로 설치할 수 있습니다.
- Ollama가 없어도 추천 설명과 DB 챗봇은 검증된 고정 fallback으로 동작합니다. 기존과
  같은 Gemma 설명 기능까지 사용하려면 Jetson에 Ollama가 실행 중이고 `gemma3:4b`
  모델이 준비되어 있어야 합니다. Ollama와 모델은 pip 설치 대상이 아닙니다.
- 사용자 사진과 설문은 파일로 저장하지 않습니다. 피부요정 진행 상태만 첫 실행 때
  `data/runtime/pet_state.sqlite3`에 새로 생성됩니다.

## 문제 해결

- `No module named tensorrt` 또는 `cv2`: 가상환경을 지우거나 옮긴 뒤
  `--system-site-packages` 옵션으로 다시 생성합니다.
- MediaPipe wheel 플랫폼 오류: Python 3.10 및 aarch64 환경인지 확인합니다.
- TensorRT engine deserialize 오류: JetPack/TensorRT/GPU 버전이 실행 환경과 다릅니다.
- 카메라가 열리지 않음: `/dev/video0` 존재 여부와 현재 사용자의 카메라 권한을 확인합니다.

## 폴더 구성

```text
run.py                 단일 실행 파일
requirements.txt       Python 런타임 의존성
cosmetic/              서버·추론·추천·웹 코드
assets/models/         TensorRT 엔진 3개
assets/skin/           MediaPipe 얼굴 검출·정렬 코드
data/                  읽기 전용 추천 카탈로그
vendor/                Jetson용 MediaPipe wheel
```
