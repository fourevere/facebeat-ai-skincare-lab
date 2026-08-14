# Jetson G8 실행 순서

이 디렉터리는 G7에서 만든 웹캠 추천 서비스를 실제 Jetson에서 검증하는 G8 실행 경계다.
모델을 다시 학습하거나 상품 DB를 다시 만들지 않는다. 다른 컴퓨터로 전달할 때는 저장소 일부를
따로 복사하지 말고 `outputs/g8_handoff/` 폴더 전체를 그대로 전달한다.

G8의 권위 있는 작업 순서, 측정 항목, DONE/FAIL 기준은 압축파일 루트의 `START_HERE.md`와
`G8_HANDOFF.md`를 따른다. 이 문서는 설치와 서비스 실행 방법만 설명한다.

## 0. 전달 파일과 네트워크 경계

ZIP에는 Python 런타임, 읽기 전용 SQLite, 두 팀 모델, 설정, 권위 문서와 G8 측정 도구가 들어 있다.
Git 원격 저장소와 Ollama의 `gemma3:4b` blob은 들어 있지 않다.

- 새 Codex는 `BUNDLE_MANIFEST.json`의 `source_commit`과 파일별 SHA를 소스 기준선으로 삼는다.
- GitHub clone, pull, remote 설정은 필요하지 않다.
- `pip` 의존성 설치와 Ollama 설치 또는 `ollama pull gemma3:4b`에는 인터넷이 필요하다.
- 이미 필요한 Python package와 Ollama 모델이 설치된 보드에서는 이후 G8 측정을 오프라인으로 할 수 있다.
- Ollama가 없거나 내려가도 추천기는 고정 설명 fallback으로 동작하지만, Gemma 지연과 tok/s를 재지
  못하므로 G8을 `DONE`으로 판정할 수 없다.

## 1. SHA 확인과 한 경로에 압축 해제

다른 이름이나 기존 폴더에 덮어쓰지 말고 아래 canonical 경로를 사용한다.

```bash
cd "$HOME"
sha256sum cosmetic_g8_runtime.zip
# 출력값을 함께 전달된 cosmetic_g8_runtime.sha256.txt와 대조한다.
test ! -e "$HOME/cosmetic_g8_runtime" || {
  echo "$HOME/cosmetic_g8_runtime already exists; use a clean handoff directory" >&2
  exit 1
}
mkdir "$HOME/cosmetic_g8_runtime"
unzip cosmetic_g8_runtime.zip -d "$HOME/cosmetic_g8_runtime"
cd "$HOME/cosmetic_g8_runtime"
python3 deploy/jetson/verify_bundle.py --root .
```

`status=ok`와 전체 파일 검증 수가 나오기 전에는 설치하지 않는다. 검증기는 누락 파일, 추가 파일,
크기 또는 SHA 불일치를 모두 거부한다.

## 2. 새 Codex용 로컬 Git 기준선(선택)

전달 ZIP은 Git 저장소가 아니어도 실행된다. 새 Codex가 `git diff`와 `git status`로 자신의 G8 변경을
구분해야 한다면, **bundle 검증 직후이자 설치·결과 생성 전** 다음 명령을 한 번 실행한다.

```bash
./deploy/jetson/bootstrap_local_git.sh
git status --short
git log -1 --oneline
```

스크립트는 원격을 추가하지 않고 `.gitignore`가 허용한 source 파일을 로컬 `g8-board` 기준선으로
commit한다. ignore된 모델을 포함한 전체 ZIP 무결성은 계속 `BUNDLE_MANIFEST.json`이 담당한다. 원래
소스 commit은 local Git commit hash로 가장하지 않고 Git config와 commit 본문에 따로 보존한다. `.git`이
생긴 뒤에는 압축 해제 직후와 파일 집합이 달라지므로 `verify_bundle.py`를 다시 실행하지 않는다.
무결성 재검사가 필요하면 전달 ZIP을 새 빈 폴더에 다시 푼다.

## 3. Jetson·카메라·Ollama 준비

USB webcam을 연결하고 `/dev/video0` 접근 권한을 준비한다. Ollama 또는 `gemma3:4b`가 아직 없다면
인터넷이 연결된 상태에서 공식 Ollama 설치 절차를 수행한 다음 아래 명령을 실행한다. ZIP에는 모델
blob이나 설치 프로그램을 포함하지 않는다.

```bash
ollama pull gemma3:4b
ollama list
```

Ollama를 system service로 설치했는지, user service로 설치했는지, 터미널에서 직접 실행하는지는
보드 설치 방식에 따라 다르다. `cosmetic-g8.service`는 특정 Ollama unit을 `Wants` 또는 `Requires`로
강제하지 않는다. G8 측정 전에는 `http://127.0.0.1:11434`가 응답하는지만 확인한다. 직접 실행해야
하는 환경에서는 별도 터미널에서 다음과 같이 시작한다.

```bash
OLLAMA_HOST=127.0.0.1:11434 ollama serve
```

## 4. Python 런타임 설치와 시작 확인

JetPack이 제공하는 `cv2`, TensorRT, CUDA PyTorch를 pip로 덮어쓰지 않는다. 설치 스크립트는
`--system-site-packages` 가상환경을 만들고 작은 웹 의존성만 설치한다.

```bash
cd "$HOME/cosmetic_g8_runtime"
chmod +x deploy/jetson/*.sh
./deploy/jetson/install_runtime.sh
./.venv-runtime/bin/python deploy/jetson/g8_preflight.py \
  --project-root . \
  --output outputs/g8/preflight.json
./deploy/jetson/run_runtime.sh --check
```
스크립트 대신 새 가상환경을 직접 만들고 활성화하려면 다음 명령을 사용한다.

```bash
cd "$HOME/cosmetic_g8_runtime"
python3 -m venv --system-site-packages .venv-runtime
source .venv-runtime/bin/activate
python -m pip install 'pip==25.2' 'setuptools==80.9.0' 'wheel==0.45.1' 'packaging==25.0'
python -m pip install --no-build-isolation -r requirements.txt
python -m pip check
python -c 'import cv2, mediapipe, tensorrt, torch, torchvision; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'
./deploy/jetson/run_runtime.sh --check
./deploy/jetson/run_runtime.sh
```

`requirements.txt`는 `requirements-jetson.txt`와 현재 프로젝트만 설치한다. CUDA PyTorch,
TensorRT, OpenCV와 MediaPipe는 `--system-site-packages`로 JetPack 설치본을 사용하므로 pip로 다시
설치하지 않는다.

`--check`는 승인된 네 artifact SHA, SQLite, 두 모델 로드와 fresh 카메라 frame을 확인한다. TensorRT
engine이 현재 JetPack/TensorRT와 호환되지 않거나 10초 안에 frame을 받지 못하면 nonzero로 끝난다.

직접 실행할 때는 다음 명령을 사용한다. 실행 스크립트의 기본값은 `0.0.0.0:5000`이다.

```bash
./deploy/jetson/run_runtime.sh
# Jetson 자체: http://127.0.0.1:5000
# 같은 격리 LAN의 PC: http://<Jetson-IP>:5000
```

피부요정 진행은 `data/runtime/pet_state.sqlite3`에 자동 저장된다. 파일이나 테이블이 없으면 서버가
처음 실행될 때 생성한다. 기존 진행 DB를 쓰려면 해당 경로에 복사하거나 `--pet-db`로 다른 경로를
지정한다. 화장품 `data/processed/catalog.sqlite`는 SHA 검증된 읽기 전용 DB이므로 합치지 않는다.
인증과 TLS가 없는 MVP이므로 공용, 학교 전체 또는 인터넷 연결망에는 노출하지 않는다.

## 5. G8용 systemd 사용자 서비스

기존 `cosmetic-g7.service`는 G7 당시 경로를 보존한 역사 파일이다. G8에서는 직접 복사하지 말고 아래
설치 스크립트를 사용한다.

```bash
cd "$HOME/cosmetic_g8_runtime"
./deploy/jetson/install_service.sh
systemctl --user status cosmetic-g8.service
journalctl --user -u cosmetic-g8.service -n 100 --no-pager
```

G8 unit은 `$HOME/cosmetic_g8_runtime`만 사용하고 Ollama unit에 강결합하지 않는다. 현재 사용자는
`video` 그룹에서 `/dev/video0`을 열 수 있어야 하며 서비스를 root로 실행하지 않는다. 로그인하기
전에도 user service를 시작해야 하는 보드에서는 관리자가 한 번 다음 설정을 승인해야 한다.

```bash
sudo loginctl enable-linger "$USER"
```

## 6. G8 측정과 결과 반환

구체 명령은 `G8_HANDOFF.md`를 따른다. 최소한 정상 E2E, 재촬영, 안전 차단, Ollama-down fallback,
cold/warm 지연, Gemma tok/s, peak RAM, 카메라 재연결, 재부팅 후 service 복구와 로그 개인정보를
실측한다. 임계값을 자동으로 바꾸지 말고 품질 표본과 후보값만 결과에 기록한다.

G8이 끝나면 `outputs/g8/` 전체를 하나의 ZIP으로 묶어 원래 PC로 돌려준다. 원본 얼굴 사진, 원본
설문, analysis UUID는 결과나 일반 로그에 넣지 않는다. G8에서 만든 local commit을 push할 remote는
없으며, 최종 결과 통합과 공식 commit은 원래 정본 저장소에서 수행한다.
