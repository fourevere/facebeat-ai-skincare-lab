# Cosmetic Recommendation Data Pipeline

얼굴 피부 진단 팀의 versioned photo JSON과 사용자·통합 측이 version 관리하는 설문 응답을
검증해 요청 단위 UserProfile로 결합하고, 화장품 데이터를 결정론적 룰 추천과 Gemma 설명에
연결하는 저장소입니다. 얼굴 검출과 피부 진단 모델의 학습 자체는 범위가 아닙니다. 자유 질답
RAG/FAISS는 현재 MVP에서 보류하며, 실행 순서는
`docs/18_mvp_execution_plan.md`를 따릅니다.

Windows는 화장품 카탈로그를 만드는 오프라인 개발·빌드 환경이고 사용자 사진이나 요청을
처리하지 않습니다. 최종 서비스는 Jetson 한 보드에서 Flask 카메라·설문, 사진 전처리·피부
분석, UserProfile 결합, 읽기 전용 SQLite 룰 추천, Ollama Gemma의 근거 ID 선택까지 모두 실행합니다.
SQLite가 읽기 전용이라는 말은 배포된 상품 정본을 요청 중 수정하지 않는다는 뜻입니다.

## 현재 상태 — 2026-08-13

올리브영 스킨케어 네 카테고리의 목록과 판매 가능 상품 상세·전성분 수집은 완료했습니다.
과거 H-010~H-019 복구 명령은 완료된 일회성 작업이므로 다시 실행하지 않습니다.

| 항목 | 현재 값 |
|---|---:|
| 카테고리 목록 | 4종, 98페이지, 출현 2,322건 |
| 고유 상품 / 일시품절 제외 | 2,315 / 419 |
| 판매 가능 수집 대상 | 1,896 |
| 상세 / 공식 상품고시 article | 1,896 / 1,894 |
| 의미적 제외 / 사용자 승인 스킵 | 10 / 1 |
| actionable 전성분 | 1,885 / 1,885 완료 |
| checkpoint raw 참조 | 3,798건, 무결성 오류 0 |
| 리뷰·대표이미지 파일럿 | 50상품, 리뷰 982행, 이미지 50개 |
| 추천 eligible 상품 / Parquet 대표행 | 1,640 / 1,439 |

카테고리별 저장 목록은 스킨/토너 374건, 에센스/세럼/앰플 912건, 크림 766건,
로션 270건입니다. 동일 상품의 카테고리 중복과 일시품절을 반영하기 전 출현 수입니다.

수집 완료와 추천 입력 준비 완료는 같은 뜻이 아닙니다. 상품 그룹 검토 H-020의 37그룹·88상품
판정과 실측 target을 2026-08-12 승인해 main에 통합했습니다. 최종 정책
`oliveyoung-product-scope-1.0.0`은 1,896상품을 1,638그룹으로 묶으며
`decisions_complete=true`, `expected_counts_match=true`, `ready_for_collection=true`입니다.
이 gate는 scope 결정 완료와 Parquet 진입 가능만 뜻하며, 리뷰·이미지 네트워크 수집 승인이
아닙니다. 빌리프 다중 옵션 2상품의 별도 추천 제외 승인은
`data/external/oliveyoung_product_recommendation_exclusions_20260812.csv`에 고정했으며, 실제
G2 eligibility와 대표 재선정을 거친 `data/processed/products.parquet`은 1,439행입니다.
스키마는 `products-handoff-1.1.0`의 27컬럼이며 manifest는 32필드, Parquet SHA-256은
`8cf329b2bfdc2823870e4c12349377e6bddef6a9128c82a64bb306c3d89bd170`입니다.

G2.5에서는 post-Parquet 성분 큐 225행을 외부 1차 근거로 전수 검수했습니다. 빈도 기반
`domain_prior` 196개는 모두 제거하고, 비영점·비빈도 근거 라벨 206개만 동결했습니다.
G3는 이를 `catalog-sqlite-1.0.0` 읽기 전용 DB로 compile했습니다. DB에는 상품 1,439개,
성분 출현 57,258개, identity 2,942개, 라벨 206개가 있으며 FK·integrity·2회 byte 결정성과
read-only load를 통과했습니다. 이 승인은 내부 시연 범위이고 임상·운영 승인은 아닙니다.

G4는 팀의 실제 `_aihub.py` photo producer와 두 모델 artifact SHA를 승인된 raw 입력으로 사용하고,
독립 품질 block과 `survey-response-2.0`을 strict adapter로 결합했습니다. 정상·저품질·필수 결측
fixture는 각각 `ready / retake / reject`이며, 미측정 pigment 등은 `null`·가중치 0으로 보존합니다.
G7 호환 코드까지 반영한 clean producer `7d37bd9…`에서 감사 manifest를 재생성해 G4 adapter 계약은
`DONE`입니다.
G5 SQLite Top 3와 G6 근거 제한형 Gemma 설명도 `DONE`입니다. G7은 raw payload를 내부 envelope로
만드는 trusted SHA wrapper, 동일 5프레임 품질 평가, 한 카메라·두 모델·Flask UI를 구현하고 clean
manifest까지 동결해 `DONE`입니다. 실제 Jetson TensorRT·카메라·Gemma 지연/RAM은 G8에서 측정합니다.

G8 실행 snapshot은 `outputs/g8_handoff/`에서 전달됐고 실제 Jetson preflight가 시작됐습니다. 사용자에게
전달받은 보드 보고상 환경·artifact·두 모델·카메라·SQLite·Gemma 사전검사 9/9는 통과했지만, 첫
performance 6회는 선명도·정렬 품질 gate에서 모두 `retake`되어 G8은 `IN_PROGRESS`입니다. 모델과
Gemma 호출 전 차단은 정상이며 임계값을 낮추지 않고 다시 촬영합니다.

Jetson의 VS Code Codex가 G8 이후 개발·문서·보고서까지 이어갈 전체 인수본은
`outputs/full_project_handoff/` 한 폴더에 만듭니다. 전체 `main` Git 이력 bundle, 실제 모델 2개와
producer 2개의 supplement, SHA manifest, `FULL_HANDOFF.md`와 Codex prompt를 포함합니다. 기존 G8
측정 폴더는 보존하고 새 개발 clone을 분리합니다. 상세 계약은 `docs/21_full_project_handoff.md`를
따릅니다.

Windows에서 모델을 실행하지 않는 UI/E2E 확인:

```powershell
.\deploy\jetson\run_fake_demo.ps1
# http://127.0.0.1:5000
```

Jetson 설치와 실행은 `deploy/jetson/README.md`를 따릅니다. 피부요정 진행은 읽기 전용
화장품 카탈로그와 분리된 `data/runtime/pet_state.sqlite3`에 자동 저장되며, 파일이 없으면
첫 서버 실행 때 생성됩니다. 모델 추론은 계속 세 TensorRT `.engine`만 사용합니다.

구 추천기 전성분 토큰화에서는 원문 누락 9건,
원문이 있는데 토큰이 0개인 상품 60건이 확인됐습니다. 2026-08-12 오프라인 파서를 보완해 원문이 있는 상품의
토큰 0건은 0개가 됐고, 현재 설문 설정의 회피·안전 성분은 독립 exact-visible 감사에서
누락 0건입니다. 현재 보류 대상은 원문 누락 9상품과 원문은 있으나 파싱 미완료인 187상품으로,
총 196상품입니다. 후자는 구성품 경계를 확정하지 못한 105상품과 그 밖의 미해결 82상품이며,
unresolved 조각은 307개입니다. 과거의 "부분 실패 5건"은
재현 가능한 판정식이 없어 폐기하고, 기계 감사의 `parse_complete`와 unresolved 조각 수로 관리합니다.
상세 결과는 `outputs/reports/ingredient_tokenization_audit.json`과 검토 큐 CSV에 고정합니다.

완전 파싱 1,698상품에서 7축 점수 또는 실제 hard filter에 직접 관여하는 성분은 395개입니다.
고빈도·상위배치 미라벨 60개를 더한 잠정 검토 범위는 455개이며, 이는 모두 효능 점수를
부여한다는 뜻이 아닙니다. `domain_prior` 196개와 이 미라벨 큐의 검수 순서는
`outputs/reports/ingredient_priority_review_queue_20260812.csv`로 재현합니다.

## Windows 오프라인 카탈로그 개발 빠른 시작

아래 명령은 Jetson 사용자 서비스가 아니라 Windows 11·Python 3.11 카탈로그 빌드 환경을
기준으로 합니다.

```powershell
cd C:\crawling_cosmetic
.\.venv\Scripts\python.exe -m pip install -r requirements-crawl.txt
.\.venv\Scripts\python.exe -m pip check
```

현재 수집 상태는 반드시 읽기 전용 감사 명령으로 확인합니다.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts\audit_oliveyoung_ingredients.py --allow-incomplete
.\.venv\Scripts\python.exe -B -X utf8 scripts\build_oliveyoung_product_scope.py --dry-run --fail-on-review
.\.venv\Scripts\python.exe -B -X utf8 scripts\audit_ingredient_tokenization.py --allow-incomplete
.\.venv\Scripts\python.exe -B -X utf8 scripts\audit_ingredient_priorities.py
.\.venv\Scripts\python.exe -B -X utf8 scripts\finalize_ingredient_review.py --project-root . --dry-run
.\.venv\Scripts\python.exe -B -X utf8 scripts\build_sqlite_catalog.py --project-root . --dry-run
```

`crawl` 명령은 `--allow-network`가 없어도 checkpoint를 저장할 수 있으므로 상태 확인용으로
실행하면 안 됩니다. 현재 H-019 원장은 `tail_succeeded`이며 유효한 live 재개 작업도 없습니다.
새 시점 수집은 새 `job_id`, 계약 버전, 저장 namespace를 먼저 설계한 뒤 별도 승인 단계에서
실행해야 합니다.

전체 오프라인 회귀 테스트:

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q -o addopts= -p no:cacheprovider --basetemp .pytest-tmp-local
```

## 폴더 구조

```text
config/                     경로·정책·수집 및 추천 설정
src/cosmetic/
  common/                   공통 경로·저장 계약
  crawlers/oliveyoung/      재개형 올리브영 수집기
  parsers/                  저장 원본 파서
  preprocess/               감사·전처리·상품 그룹
  recommender/              안전 필터와 추천 로직
  rag/                      과거 RAG stub·향후 설명 모듈 위치(MVP 검색 경로 아님)
scripts/                    사람이 실행하는 얇은 CLI·감사 도구
tests/                      네트워크 없는 회귀 테스트와 fixture
docs/                       계약·실험·결정·실행 이력
data/
  raw/                      불변 원본 스냅샷
  interim/                  append JSONL과 재개 checkpoint
  external/                 사람이 확정해 주는 권위 입력
  processed/                검토 완료 뒤 만드는 최종 데이터
outputs/                    보고서·내보내기 산출물
notebooks/                  실행·시각화·설명 전용
github/                     읽기 전용 참고 저장소
```

현재 전수 수집의 권위 경로는 `data/interim/oliveyoung_catalog/`와
`checkpoint_v2.json`입니다. 루트의 `data/interim/oliveyoung_*.jsonl`은 초기 TOP3/TOP100
파일럿 이력이므로 전수 데이터와 합치거나 삭제하지 않습니다.

루트의 AI-Hub·식약처·팀 모델 데이터 폴더는 이름이 비슷해도 서로 다른 원본입니다.
설정이 직접 참조하거나 팀원이 사용할 수 있어 자동으로 이동·삭제하지 않습니다.

## 크롤링 코드 재사용

대표 진입점은 다음입니다.

```powershell
.\.venv\Scripts\python.exe -m cosmetic.cli crawl --help
```

`scripts/crawl_oliveyoung.py`는 기존 호출을 위한 호환 래퍼입니다. 실제 수집 전에는
robots.txt·이용약관·승인 범위, 두 network gate, 새 checkpoint namespace를 다시 검토해야
합니다. 상세한 안전 절차와 파일 역할은 아래 문서를 사용합니다.

- `docs/08_oliveyoung_crawler_runbook.md`: 향후 재사용 절차
- `scripts/README.md`: 실행 스크립트 용도와 쓰기 여부
- `docs/03_crawling_log.md`: H-010~H-019 실제 실행 이력
- `docs/09_raw_contract.md`: raw·interim 불변/append 계약

## 안전 원칙

- `data/raw/`는 덮어쓰거나 정리 대상으로 취급하지 않습니다.
- interim JSONL은 append-only이며 checkpoint로 완료 항목을 건너뜁니다.
- 네트워크는 전역·소스 gate와 `--allow-network`가 모두 켜진 감독형 실행에서만 사용합니다.
- 동시성 1, host별 지연, bounded retry/backoff를 유지합니다.
- 반복 403/429, CAPTCHA, 로그인 요구가 보이면 우회하지 않고 중단합니다.
- 리뷰 전문은 내부 분석·인덱싱에만 사용하며 재배포하지 않습니다.

## 주요 문서

- `docs/00_project_overview.md`: 프로젝트 범위
- `docs/01_data_sources.md`: 데이터 출처·정책 확인
- `docs/02_schema.md`: 데이터 스키마
- `docs/03_crawling_log.md`: 날짜별 수집 이력
- `docs/04_recommendation_design.md`: 추천 설계
- `docs/07_todo_for_human.md`: 사람 판단이 필요한 차단 항목
- `docs/08_oliveyoung_crawler_runbook.md`: 크롤러 운영 안내
- `docs/09_raw_contract.md`: 저장·계보 계약
- `docs/13_model_interface.md`: 승인된 G4 photo/survey 입력 계약·변환·한계
- `docs/14_work_split.md`: 파일 소유권과 Parquet handoff 계약
- `docs/16_session_handoff.md`: 2026-08-11 역사 인수인계
- `docs/17_ingredient_evidence_review.md`: 성분 근거 상태·한계
- `docs/18_mvp_execution_plan.md`: **현재 MVP 방향·실제 상태·다음 한 단계의 실행 기준**

현재 실행 단계와 MVP 범위는 `docs/18_mvp_execution_plan.md`, 수집 상태 수치는 실행 시점의
오프라인 감사 결과와 `docs/03_crawling_log.md`를 권위로 사용합니다.
