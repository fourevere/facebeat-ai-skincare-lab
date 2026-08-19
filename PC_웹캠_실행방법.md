# PC 내장 웹캠 테스트

이 모드는 실제 PC 내장 웹캠으로 미리보기, 5프레임 촬영, MediaPipe 얼굴 정렬,
사진 품질 검사까지만 수행합니다. Jetson 전용 TensorRT `.engine` 파일은 읽거나
로드하거나 실행하지 않으며, 피부 수치와 제품 추천을 임의로 만들지 않습니다.

## 지원 환경

- Windows 10/11 64비트
- 64비트 Python 3.10~3.12
- Windows 설정에서 데스크톱 앱의 카메라 접근 허용
- 카메라 앱, Teams, Zoom 등 웹캠을 점유하는 프로그램 종료

## 설치

PowerShell에서 이 프로젝트 폴더로 이동한 뒤 실행합니다.

```powershell
py -3.11 -m venv .venv-pc
.\.venv-pc\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-pc.txt
```

`py -3.11`을 찾지 못하면 Python 3.11 64비트를 설치하거나, 이미 설치된
Python 3.10~3.12 실행 파일로 가상환경을 만드세요. Python 3.14는 현재
MediaPipe 0.10.18과 호환되지 않습니다.

## 실행

```powershell
python run_pc.py --camera 0
```

브라우저에서 `http://127.0.0.1:5000`을 엽니다. 다른 카메라는 `--camera 1`처럼
번호를 바꿔 선택합니다. 카메라와 품질검사만 확인하고 종료하려면 다음을 사용합니다.

```powershell
python run_pc.py --camera 0 --check
```

정상 상태의 `/api/health`에는 `mode: pc_webcam`, `engine_status: skipped`,
`models_loaded: false`가 표시됩니다. FACE BEAT와 피부 분석·Top 3 추천은 Jetson에서만
실행됩니다.
