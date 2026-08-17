# FACEBEAT / DRY-OILY ONNX/TensorRT 준비

FaceBeat는 PC에서 검증 가능한 ONNX를 만든 뒤 실제 배포 Jetson에서 FP16 engine을 생성한다.
TensorRT engine은 GPU 아키텍처와 CUDA/TensorRT 런타임에 종속되므로 PC에서 만들지 않는다.

## 1. PC export 환경

저장소 루트에서 실행한다. 이 환경은 ONNX export 전용이며 Jetson 운영 환경과 분리한다.

```powershell
.\.venv\Scripts\python.exe -m venv .venv-dev
.\.venv-dev\Scripts\python.exe -m pip install --disable-pip-version-check `
  -r lumi\requirements-export.txt
```

`examples/04_Object_Detection_Based_On-Device_AI`의 `YOLO.export(format="onnx")` 흐름을
참고했다. 다만 `pip install -U`, 객체탐지 320px, opset 18, notebook 세션 상태는 재사용하지 않는다.

## 2. PT → ONNX와 PC parity

새 도구를 만들지 않고 기존 exporter를 다음 명령으로 실행한다.

```powershell
.\.venv-dev\Scripts\python.exe -B -X utf8 `
  lumi\export_facebeat_engine.py `
  --model lumi\models\facebeat_yolo26s_best.pt
```

고정 계약은 다음과 같다.

- PT SHA-256: `0de8983e5deb20578392c1dd433d1f2ed5ba5436d0717d7a630343816dcaf36a`
- Ultralytics: `8.4.118`
- 입력: `images`, float32 `[1,3,224,224]`
- 출력: `output0`, float32 `[1,6]` probability
- opset 17, fixed batch 1, dynamic/simplify/half 비활성
- class order: `big_o`, `brow_raise`, `cheek_lift`, `lip_pucker`, `neutral`, `other`

Exporter는 ONNX checker, I/O·class metadata, 결정적 tensor 3개의 확률·top-1 parity를 검사한다.
Jetson parity에 재사용할 입력 생성 규칙과 6개 기대 확률도 metadata에 함께 기록한다.
검증 성공 시에만 기존 ONNX를 교체하며 결과는
`models/facebeat_yolo26s_best.onnx.metadata.json`에 기록한다.

2026-08-13 PC 실측:

- ONNX SHA-256: `af171dd5a1185da662bcd403da3daf995e44c68030cf54cd49f99123ed64a372`
- ONNX bytes: `21,796,089`
- parity: 3/3 통과, 최대 절대차 `7.4505806e-08`
- 같은 명령 2회 ONNX SHA 일치

## 3. Jetson FP16 engine 생성

새 빈 배포 경로에서 PT·ONNX SHA와 metadata 안의 source·ONNX SHA를 먼저 확인한다.
metadata 파일 자체의 SHA는 다음 단계에서 만드는 deployment manifest가 보호한다. 기존 출처
불명 engine은 정식 artifact로 사용하지 않는다.

```bash
cd models
sha256sum -c SHA256SUMS.txt
python3 -c "import hashlib,json,pathlib; m=json.loads(pathlib.Path('facebeat_yolo26s_best.onnx.metadata.json').read_text()); h=lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest(); assert h('facebeat_yolo26s_best.pt') == m['source']['sha256']; assert h('facebeat_yolo26s_best.onnx') == m['onnx']['sha256']; print('metadata source/ONNX SHA OK')"
cd ..

/usr/src/tensorrt/bin/trtexec --version

/usr/src/tensorrt/bin/trtexec \
  --onnx=models/facebeat_yolo26s_best.onnx \
  --saveEngine=models/facebeat_yolo26s_best_sm87_trt103_fp16.engine \
  --fp16 \
  --shapes=images:1x3x224x224
```

생성 뒤 같은 보드에서 deserialize, execution context, batch-1 warmup과 PC golden probability·
label parity를 검증한다. engine receipt에는 ONNX/engine SHA, SM87, L4T, CUDA, TensorRT/parser,
build command, I/O와 parity 결과를 기록한다.

## 4. 서버 전환 조건

Jetson receipt가 완성된 뒤에만 runtime config를 새 engine으로 바꾼다.

```bash
FACE_MODEL_PATH=models/facebeat_yolo26s_best_sm87_trt103_fp16.engine
FACE_MODEL_DEVICE=0
FACEBEAT_REQUIRE_CUDA=1
```

운영 runtime은 `.pt` 또는 ONNX로 조용히 fallback하지 않는다. engine load나 parity가 실패하면
fail-closed하고 기존 artifact를 덮어쓰지 않는다.

## 5. Dry/Oily PT → ONNX

FaceBeat와 같은 export 전용 환경을 재사용한다. 별도 패키지는 설치하지 않는다.

```powershell
.\.venv-dev\Scripts\python.exe -B -X utf8 `
  lumi\export_dry_oily_onnx.py
```

고정 계약은 다음과 같다.

- PT SHA-256: `d1013acae6944d8598303f254a482ff5adbe90caaeb5119519d5d220bdf78038`
- 입력: `images`, float32 `[N,3,224,224]`, dynamic batch `1..5`
- 출력: `logits`, float32 `[N,2]`
- opset 17, class order `dry`, `oily`
- 전처리: BGR→RGB, 224×224 resize, float32/255, checkpoint의 ImageNet mean/std

Exporter는 세 가지 결정적 RGB pattern을 batch 1로, 같은 pattern을 조합한 batch 5로 검사한다.
검사 범위는 raw logits, frame별 softmax, 5-frame 평균 probability와 최종 label이다. 결과와
Jetson에서 재사용할 기대값은 `models/skin_type_resnet50_finetuned_v9_kaggle_nia_fullface.onnx.metadata.json`에 기록한다.

2026-08-13 PC 실측:

- ONNX SHA-256: `59c0cca61000520796eae72fc9c6ae567fe8163f224bdc965c656336a76a37a3`
- ONNX bytes: `93,966,761`
- parity: batch 1 세 건과 batch 5 한 건, 4/4 통과
- 최대 raw-logit 절대차 `3.25590372e-06`, 최대 probability 절대차 `1.28149986e-06`
- 같은 명령 2회 ONNX SHA 일치

## 6. Dry/Oily Jetson FP16 engine 생성

실제 배포 Jetson의 TensorRT 10.3에서만 다음 명령을 실행한다.

```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=models/skin_type_resnet50_finetuned_v9_kaggle_nia_fullface.onnx \
  --saveEngine=models/skin_type_resnet50_sm87_trt103_fp16.engine \
  --fp16 \
  --minShapes=images:1x3x224x224 \
  --optShapes=images:5x3x224x224 \
  --maxShapes=images:5x3x224x224
```

생성 뒤 metadata의 batch 1·5 기대 logits/probability/label과 비교하고 engine receipt를 남긴다.
receipt가 완성되기 전에는 운영 config를 `.pt`에서 engine으로 바꾸지 않는다.
