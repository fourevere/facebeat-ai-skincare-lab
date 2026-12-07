# 🎮 FACE BEAT · On-Device AI 기반 피부 분석 및 표정 게임 시스템

NVIDIA **Jetson Orin Nano**에서 카메라 입력을 받아 피부를 분석하고, 분석 결과에 맞는 제품 추천과 표정 인식 게임을 제공하는 온디바이스 AI 프로젝트입니다. 얼굴 검출·정렬과 TensorRT FP16 추론을 웹 서비스에 연결하여, 사용자가 피부 분석부터 추천 결과 확인, FACE BEAT 게임까지 하나의 화면 흐름에서 이용할 수 있도록 구현했습니다.

> 온디바이스 시스템반도체설계 프로젝트 (2026.08.05 ~ 2026.08.19)

## 📌 Overview

| 항목 | 내용 |
|---|---|
| 핵심 플랫폼 | NVIDIA Jetson Orin Nano |
| 입력 | USB Camera, 사용자 설문 |
| AI 추론 | TensorRT FP16, MediaPipe 얼굴 검출·정렬 |
| 주요 서비스 | 피부 분석 · 제품 추천 · FACE BEAT 표정 게임 · 피부요정 |
| 웹 인터페이스 | Flask, HTML / CSS / JavaScript |
| 추천 설명·챗봇 | 제품 카탈로그 기반 응답, 선택적 Ollama / Gemma 연동 |
| 실행 환경 | Python 3.10, CUDA 12.6, TensorRT 10.3 |

## ✨ 프로젝트 목표

카메라에서 얻은 AI 분석 결과를 사용자에게 보여주는 데서 나아가, 제품 추천과 표정 게임으로 이어지는 서비스를 구현하는 것을 목표로 하였습니다. 피부 분석과 표정 분류 모델을 Jetson 환경에 배포하고, 카메라 입력·추론 결과·웹 요청·게임 상태가 연결되는 전체 실행 흐름을 구성했습니다.

정광근은 팀장으로서 표정 분류 모델의 전처리·학습·평가, TensorRT FP16 배포, FACE BEAT 게임 및 웹 UI 연동을 담당했습니다.

## 🏗️ 전체 시스템 구조

```text
                         USB Camera
                              │
                              ▼
                    카메라 최신 프레임 수신
                              │
                              ▼
                     얼굴 검출 및 정렬
                              │
                ┌─────────────┴─────────────┐
                ▼                           ▼
          피부 분석 추론                표정 분류 추론
          TensorRT FP16                TensorRT FP16
                │                           │
                ▼                           ▼
      분석 결과 + 사용자 설문       클래스·확률·유지 시간 확인
                │                           │
                ▼                           ▼
        카탈로그 기반 제품 추천          FACE BEAT 게임 판정
                │                           │
                └─────────────┬─────────────┘
                              ▼
                        Flask / Web UI
                              │
                  결과 표시 · 피부요정 상태 갱신
```

| 구성 | 처리 내용 | 결과 |
|---|---|---|
| 피부 분석 | 카메라 영상에서 얼굴을 검출·정렬하고 분석 모델에 입력 | 피부 분석 결과 표시 |
| 제품 추천 | 분석 결과와 사용자 설문을 제품 카탈로그에 연결 | 추천 제품 및 설명 제공 |
| FACE BEAT | 표정 분류 결과를 게임의 공격 조건과 비교 | 공격 판정 및 결과 화면 표시 |
| 피부요정 | 서비스 진행 상태를 관리하고 SQLite에 저장 | 실행 후에도 진행 상태 유지 |
| 추천 설명·챗봇 | 카탈로그 기반 응답 및 선택적 Gemma 연동 | Ollama 실행 여부에 따른 설명 제공 |

## ✨ Features

- **피부 분석과 제품 추천 연동**: 카메라 입력을 얼굴 검출·정렬 및 피부 분석으로 연결하고, 분석 결과와 사용자 설문을 바탕으로 제품 카탈로그에서 추천 결과를 제공합니다. 분석·추천·결과 확인을 각각 별도 실행하는 대신 웹 인터페이스 안에서 이어지도록 구성했습니다.
- **표정 분류 모델 학습 및 배포**: 6종 표정 분류를 위한 데이터 전처리·학습·평가를 수행하고, Jetson에서 실행할 수 있도록 TensorRT FP16 추론을 적용했습니다. 내부 테스트 이미지 **883장**에서 Accuracy **98.98%**, F1-score **99.22%**를 기록했습니다.
- **표정 인식 기반 FACE BEAT 게임**: 분류 결과의 클래스와 확률 임계값을 확인하고, 조건을 **430 ms** 유지했을 때 공격으로 판정합니다. 순간적인 표정 변화가 바로 입력으로 처리되지 않도록 유지 조건을 두고, 4종 공격 판정에 연결했습니다.
- **카메라·추론·웹 UI 통합**: 카메라의 최신 프레임을 추론 입력으로 사용하고, Flask 요청과 게임 상태에 맞춰 결과를 웹 UI에 전달합니다. 모델 출력이 실제 게임 입력과 결과 화면까지 이어지도록 서비스 인터페이스를 연결했습니다.
- **게임 결과 표시와 저장 처리 분리**: 승리 연출과 결과 UI를 먼저 표시한 뒤 저장을 요청하고 상태를 갱신하도록 처리 순서를 분리했습니다. 저장 완료를 기다리면서 결과 피드백이 늦어지는 흐름을 개선했습니다.
- **선택적 LLM 연동과 기본 응답**: Ollama와 `gemma3:4b`가 준비된 환경에서는 추천 설명 기능을 사용하고, Ollama가 없는 환경에서도 고정 fallback으로 추천 설명과 DB 챗봇이 동작하도록 구성했습니다.

## 📊 모델 평가 결과

| 평가 대상 | 평가 범위 | 결과 |
|---|---|---|
| 표정 분류 모델 | 내부 테스트 이미지 883장 | Accuracy 98.98% |
| 표정 분류 모델 | 동일 내부 평가 기록 | F1-score 99.22% |
| 배포 방식 | Jetson Orin Nano | TensorRT FP16 추론 적용 |

위 수치는 표정 분류 모델의 내부 평가 결과입니다. 피부 분석 정확도나 Jetson에서의 처리 속도를 나타내는 수치는 아닙니다.

## 🔧 Trouble Shooting

| 문제 상황 | 원인·발생 조건 | 해결 방안 |
|---|---|---|
| 게임 종료 후 결과 피드백 지연 | 저장 처리와 결과 화면 갱신 순서가 결합됨 | 승리 연출·결과 UI를 먼저 표시하고 저장 요청과 상태 갱신을 후속 처리로 분리 |
| 가상환경에서 `tensorrt` 또는 `cv2`를 찾지 못함 | JetPack의 시스템 패키지를 가상환경에서 참조하지 못함 | `--system-site-packages` 옵션으로 가상환경을 생성하여 시스템 OpenCV·TensorRT 사용 |
| MediaPipe 설치 시 OpenCV 의존성 충돌 가능성 | pip 의존성 설치가 JetPack OpenCV 환경에 영향을 줄 수 있음 | 원본 aarch64 바이너리를 유지하고, 사용하지 않는 JAX·오디오·별도 OpenCV 자동 설치 항목을 제거한 wheel 사용 |
| TensorRT 엔진 로드 오류 | 엔진을 생성한 GPU·JetPack·TensorRT 환경과 실행 환경이 다름 | 배포 환경을 확인하고, 환경이 달라지면 해당 장치에서 엔진 재생성 필요 |
| Ollama가 없는 환경에서 추천 설명 실행 | 선택 기능인 LLM 서버·모델이 준비되지 않음 | 고정 fallback으로 기본 추천 설명과 DB 챗봇 제공 |

## 🛠️ 설계 시 고려 사항

- **추론 결과와 게임 입력의 구분**: 표정 모델의 분류 결과를 바로 공격으로 사용하지 않고, 클래스·확률 임계값·유지 시간 조건을 함께 확인하도록 구성했습니다.
- **결과 피드백 순서**: 사용자에게 보여줄 게임 결과와 저장 처리를 분리하여, 결과 화면이 저장 응답에 종속되지 않도록 했습니다.
- **Jetson 실행 환경 유지**: OpenCV와 TensorRT는 JetPack 시스템 패키지를 사용하고, MediaPipe 의존성이 이를 덮어쓰지 않도록 설치 구성을 정리했습니다.
- **사용자 데이터 처리**: 사용자 사진과 설문은 파일로 저장하지 않으며, 피부요정 진행 상태만 `data/runtime/pet_state.sqlite3`에 저장합니다.

## 👤 Role

| 담당 | 구현 내용 |
|---|---|
| 프로젝트 통합 | 팀장으로서 카메라·추론·웹 요청·게임 UI의 실행 흐름 연결 |
| 표정 분류 모델 | 데이터 전처리, 모델 학습 및 내부 평가 |
| Jetson 배포 | TensorRT FP16 추론 적용 및 서비스 인터페이스 연동 |
| FACE BEAT | 표정 기반 게임 입력, 공격 판정 및 결과 피드백 구현 |
| 웹 UI 연동 | 게임 상태와 화면 연결, 결과 표시·저장 순서 개선 |

## 📁 폴더 구성

```text
facebeat-ai-skincare-lab/
├── run.py                  # 서비스 실행 및 초기 상태 확인
├── requirements.txt        # Python 런타임 의존성
├── cosmetic/               # 서버·추론·추천·웹 코드
│   ├── common/
│   ├── rag/
│   ├── recommender/
│   ├── runtime/
│   ├── web/
│   ├── pet_state.py
│   └── settings.py
├── assets/
│   ├── models/             # TensorRT 엔진 3개
│   └── skin/               # MediaPipe 얼굴 검출·정렬 코드
├── data/                   # 추천 카탈로그 및 runtime 상태
└── vendor/                 # Jetson용 MediaPipe wheel
```

## ⚙️ Design Environment

- Hardware: NVIDIA Jetson Orin Nano, USB Camera
- Language: Python, JavaScript, HTML / CSS
- Runtime: Python 3.10, CUDA 12.6, TensorRT 10.3
- AI Inference: TensorRT FP16, MediaPipe, OpenCV
- Web Framework: Flask
- State Storage: SQLite
- Optional LLM: Ollama, Gemma 3 4B (`gemma3:4b`)
- Version Management: Git / GitHub

## 🚀 실행 방법

Jetson 프로젝트 폴더에서 다음 명령을 실행합니다.

```bash
/usr/bin/python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

모델과 카메라 초기화가 끝나면 `http://127.0.0.1:5000`으로 접속합니다. 모델·카메라·카탈로그의 초기 상태만 확인하려면 `python run.py --check`를 실행합니다.
