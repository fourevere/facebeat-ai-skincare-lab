# 실행 스크립트 안내

`scripts/`는 핵심 로직을 복제하지 않고 `src/cosmetic/` 함수를 호출하는 사람이 읽기 쉬운
진입점만 둔다. 경로는 프로젝트 루트 `C:\crawling_cosmetic`을 기준으로 한다.

| 파일 | 용도 | 네트워크 | 쓰기 |
|---|---|---:|---:|
| `crawl_oliveyoung.py` | 기존 올리브영 수집 호출 호환 래퍼 | 조건부 | checkpoint 포함 가능 |
| `audit_oliveyoung_catalog.py` | 첫 N상품·리뷰·이미지 품질 감사 | 없음 | 없음 |
| `audit_oliveyoung_ingredients.py` | 전수 전성분·raw 계보 감사 | 없음 | 없음 |
| `audit_ingredient_tokenization.py` | 전수 성분 토큰·안전 필터 무결성 감사 | 없음 | 선택한 report 경로만 |
| `apply_ingredient_label_research.py` | 근거 URL이 있는 v2 라벨 개정을 검증·append | 없음 | `--write`일 때 라벨 원장 append |
| `audit_ingredient_label_impact.py` | 두 라벨 스냅샷의 커버리지·34케이스 순위 영향 비교 | 없음 | 선택한 JSON report 경로만 |
| `audit_ingredient_priorities.py` | 빈도·앞쪽 배치·현재 reason을 합친 성분 근거 검수 큐 | 없음 | 선택한 JSON/CSV report 경로만 |
| `finalize_ingredient_review.py` | G2.5의 225개 판정·기계 SHA·hard filter 회귀를 검증하고 점수 view 동결 | 없음 | `--write`일 때 G2.5 audit·manifest·라벨 view |
| `build_sqlite_catalog.py` | 동결된 G2/G2.5를 Jetson용 읽기 전용 SQLite와 runtime manifest로 compile | 없음 | `--write`일 때 DB·manifest |
| `validate_g8_results.py` | 실제 Jetson의 비식별 JSON/CSV를 fail-closed 검증하고 반환 ZIP 생성 | 없음 | `--write`일 때 validation manifest·return ZIP |
| `build_g8_handoff.py` | clean G7 기준선과 현재 G8 도구·문서·모델을 한 전달 폴더로 결정론적 package | 없음 | `outputs/g8_handoff/`만 |
| `audit_oliveyoung_reviews.py` | 리뷰 계약·결측·privacy 감사 | 없음 | 없음 |
| `build_oliveyoung_product_scope.py` | 상품 그룹 생성·검토 큐 산출 | 없음 | 기본 쓰기, `--dry-run` 시 없음 |
| `export_oliveyoung_catalog.py` | 저장 catalog CSV 내보내기 | 없음 | 있음 |
| `migrate_oliveyoung_ingredient_scope.py` | 과거 scope checkpoint 마이그레이션 | 없음 | 있음 |

현재 상태 확인에는 아래 두 명령만 사용한다.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts\audit_oliveyoung_ingredients.py --allow-incomplete
.\.venv\Scripts\python.exe -B -X utf8 scripts\build_oliveyoung_product_scope.py --dry-run --allow-review-needed
.\.venv\Scripts\python.exe -B -X utf8 scripts\audit_ingredient_tokenization.py --allow-incomplete
.\.venv\Scripts\python.exe -B -X utf8 scripts\audit_ingredient_priorities.py
```

`crawl_oliveyoung.py`를 상태 확인용으로 실행하면 안 된다. 네트워크 요청이 0회여도 checkpoint를
저장할 수 있다. 현재 완료 원장에는 live 재개 명령이 없으며, 새 수집은
`docs/08_oliveyoung_crawler_runbook.md`의 새 job 절차를 먼저 따른다.

G2.5·G3는 아래 순서로 재현한다. 각 명령은 기본 dry-run이고, 검증이 끝난 뒤에만 `--write`를
붙인다.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts\finalize_ingredient_review.py --project-root . --dry-run
.\.venv\Scripts\python.exe -B -X utf8 scripts\build_sqlite_catalog.py --project-root . --dry-run
```
