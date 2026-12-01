
# 기업 문서 벤치마크 기반 RAG 성능 개선

[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench)(가상 회사의 합성 사내 문서 약 51만 건, 평가 500문항)를 활용해 사내 문서 QA RAG의 검색 성능을 개선한 개인 프로젝트.

사내 문서 외부 반출 금지 환경을 가정해 외부 API 없이 로컬 GPU 1장에서 구동.

## 주요 성과

- **Naive RAG**: 임베딩 검색으로 상위 5개 청크를 검색해 답변 생성
- **최종 구성**: 질의 확장(Multi-Query + HyDE), 혼합 검색, 리랭킹, LLM 문서 선택 및 청크 재선정

| 지표 | Naive RAG | 최종 구성 |
|---|---:|---:|
| **Recall@5** | 0.46 | **0.80** |
| Precision@1 | 0.39 | 0.78 |
| MRR@5 | 0.44 | 0.81 |
| nDCG@5 | 0.41 | 0.79 |
| **Answer Correctness** | 0.42 | **0.73** |
| Answer Relevance | 0.44 | 0.70 |

※ dev에서 최종 구성을 결정한 뒤 test 데이터에서 평가한 결과.

<details>
<summary>평가 조건 및 집계 기준</summary>

- 전체 500문항을 dev 250 / test 250으로 분할
- test 250문항 중 검색 지표는 근거 문서가 지정되지 않은 15문항을 제외한 235문항, 답변 지표는 `info_not_found` 유형 10문항을 제외한 240문항을 평가 대상으로 함
- 검색 지표는 전달한 청크 5개의 출처 문서에서 중복을 제거한 뒤 계산
- 답변 지표의 개선에는 답변 프롬프트 및 답변 길이 한도 변경 효과도 포함

</details>

<details>
<summary>평가 지표 정의</summary>

| 지표 | 정의 |
|---|---|
| Recall@5 | 전체 근거 문서 중 상위 5개 검색 결과에 포함된 근거 문서의 비율 |
| Precision@1 | 첫 번째 검색 결과가 근거 문서인 문항의 비율 |
| MRR@5 | 상위 5개 검색 결과에서 처음 등장한 근거 문서 순위의 역수 평균. 근거 문서가 없으면 0점 |
| nDCG@5 | 근거 문서가 상위 순위에 배치될수록 높은 점수를 부여하는 정규화된 순위 평가 지표 |
| Answer Correctness | EnterpriseRAG-Bench의 이진 채점 방식을 기반으로, 로컬 LLM(Gemma 4 26B)을 채점자로 사용해 답변의 정답 여부를 평가 |
| Answer Relevance | RAGAS Response Relevancy. 생성된 답변이 질문과 얼마나 관련 있는지 평가 |
| Faithfulness | RAGAS 지표. 답변의 주장이 제공된 문맥에 의해 뒷받침되는 비율 |
| 추정 거절 비율 | Answer Relevance가 0인 답변의 비율. 실제 답변 거절 여부와 반드시 일치하지는 않음 |

- Answer Relevance는 채점 모델이 비확답(noncommittal)으로 판정한 응답이 0점 처리될 수 있어 추정 거절 비율의 영향을 크게 받음
- 검색 지표는 문항별로 계산한 뒤 평균을 구함

</details>

## 문제 정의

임베딩 검색으로 상위 청크 5개를 LLM에 전달하는 Naive RAG에서는 문항별 근거 문서 검색 비율이 평균 48%에 그침(Recall@5: 0.48, dev 기준).

근거 문서 검색 결과와 추정 거절 비율의 관계를 분석한 결과, 근거 문서를 모두 가져온 문항에서는 추정 거절 비율이 16%였지만, 하나도 가져오지 못한 문항에서는 76%였음.

이에 검색 성능 개선을 우선하기로 결정하고, dev 250문항 중 근거 문서가 지정된 235문항의 근거 문서 369건에 대한 임베딩 검색 결과를 분석함.

| 근거 문서가 처음 등장한 청크 순위 | 비율 | 문제 |
|---|---:|---|
| 1~5위 | 42% | 없음 (검색 성공) |
| 6~50위 | 20% | 후보에는 있지만 순위가 낮음 |
| 50위 밖 | 38% | 후보 부족 |

검색 실패를 **후보 부족**과 **순위 문제**로 나누고, 각 원인에 맞는 해결 방법을 적용함.

## 해결 과정

이 절의 실험 결과는 dev 기준이며, 주요 검색 구성 간 비교에서는 LLM에 전달하는 청크 수를 5개로 고정함.

### 1. 후보 부족과 순위 문제 해결: 혼합 검색 + 리랭커

임베딩 검색 상위 50개에 없던 근거 문서 142건 중 72건을 키워드 검색(BM25)이 찾는 것을 확인함.

- **후보 부족**: 임베딩 검색과 BM25를 결합해 검색 후보 보강
- **순위 문제**: Cross-Encoder 리랭커로 후보의 순위를 재조정

| 구성 | Recall@5 |
|---|---:|
| 임베딩 검색 (Naive) | 0.48 |
| BM25 | 0.59 |
| 혼합 검색 (Dense + BM25) | 0.64 |
| 혼합 검색 + 리랭커 | **0.72** |

### 2. 병목 재분석: 후보를 더 가져오면 성능이 개선되는가?

후보 부족 문제를 추가로 해결하기 위해 검색당 후보 수를 50개에서 최대 500개까지 늘려 실험함.

| 검색당 후보 수 | 50 | 100 | 200 | 500 |
|---|---:|---:|---:|---:|
| 이상적인 순위에서의 Recall@5 상한 | 0.851 | 0.876 | 0.905 | 0.939 |
| 실제 Recall@5 | 0.718 | 0.704 | 0.698 | 0.701 |

후보를 늘리면 검색 성능의 이론적 상한은 높아지지만, 실제 Recall@5는 개선되지 않음.

이를 통해 단순히 후보를 늘리는 것보다 **후보에서 근거 문서를 골라내는 리랭커의 선별 성능을 개선하는 것이 우선**이라고 판단함.

### 3. 선별 성능 개선: LLM 문서 선택 + 질의 확장

- **LLM 문서 선택**: 기존 Cross-Encoder는 질문과 각 청크의 관련성을 독립적으로 평가함. 후보 간 상대적 관련성을 고려하는 것이 도움이 될 것이라는 가설을 세우고, LLM이 여러 후보 문서의 대표 청크를 한꺼번에 비교해 선택하도록 구성
- **질의 확장**: 질문과 근거 문서의 표현 차이로 발생하는 검색 누락을 줄이기 위해 Multi-Query와 HyDE를 적용

| 기본 구성 | 질의 확장 구성 | LLM 문서 선택 | Recall@5 |
|---|:---:|:---:|---:|
| 혼합 검색 + 리랭커 | — | — | 0.72 |
| 혼합 검색 + 리랭커 | — | 20 → 5 | 0.76 |
| 혼합 검색 + 리랭커 | — | 40 → 5 | 0.79 |
| 혼합 검색 + 리랭커 | 적용 | — | 0.72 |
| 혼합 검색 + 리랭커 | 적용 | 40 → 5 | **0.84** |

※ 40 → 5는 후보 문서 40개 중 최대 5개를 선택한다는 의미.

LLM 문서 선택을 적용하면 Recall@5가 0.72에서 0.76으로 개선되었으며, 선택 대상 문서를 20개에서 40개로 늘리면 0.79까지 개선됨. 질의 확장 구성은 단독 적용 시 성능 개선이 없었으나, LLM 문서 선택과 결합했을 때 0.84까지 개선됨.

※ 질의 확장 구성에는 검색당 후보 수와 리랭킹 방식 변경이 함께 포함되어, 0.79 → 0.84를 질의 확장만의 효과로 분리하지는 못함.

마지막으로 선택된 문서에서 청크를 다시 선정하는 단계를 추가함. 검색 성능은 유지하면서 추정 거절 비율이 15%에서 9%로 감소해 최종 구성으로 채택함.

## 최종 아키텍처

```mermaid
flowchart LR
    A["질문"] --> B["질의 확장"]
    B --> C["혼합 검색"]
    C --> D["리랭킹"]
    D --> E["LLM 문서 선택"]
    E --> F["청크 선정"]
    F --> G["답변 생성"]
```

- **질의 확장**: Multi-Query로 검색어 8개, HyDE로 가상 문서 4개 생성
- **혼합 검색**: 원본 질문과 확장 질의로 Dense 검색 및 BM25를 수행하고, 결과를 문서 단위 RRF로 결합해 후보 150문서 선정
- **리랭킹**: Cross-Encoder 순위와 기존 검색 순위를 결합해 후보 40문서 선정
- **LLM 문서 선택**: 후보 40문서의 대표 청크를 비교해 최대 5문서 선택
- **청크 선정**: 선택된 문서의 청크를 다시 리랭킹해 최종 5개를 선정하고, 부족한 경우 기존 후보 청크로 보충
- **답변 생성**: 질문과 최종 청크 5개를 LLM에 전달해 답변 생성

[최종 구성 설정 파일](configs/exp/r4-expand-select-chunks.yaml)

## 최종 평가

전체 500문항을 유형 비율을 유지해 dev 250문항과 test 250문항으로 분할함. 분할 전 기본 구성의 전체 집계 수치를 확인했으며, 분할 이후에는 dev에서 실험 및 구성 결정을 수행함. test 결과를 보고 구성을 변경하지 않음.

| 지표 | Naive RAG | 혼합 검색 + 리랭커 | 최종 구성 |
|---|---:|---:|---:|
| **Recall@5** | 0.46 | 0.70 | **0.80** |
| Precision@1 | 0.39 | 0.63 | **0.78** |
| MRR@5 | 0.44 | 0.68 | **0.81** |
| nDCG@5 | 0.41 | 0.66 | **0.79** |
| **Answer Correctness** | 0.42 | 0.63 | **0.73** |
| Answer Relevance | 0.44 | 0.61 | **0.70** |
| Faithfulness (추정 거절 제외) | 0.99 | 0.99 | 0.99 |
| 추정 거절 비율 | 49% | 20% | **9%** |

### 집계 기준

- 검색 지표: 근거 문서가 지정되지 않은 15문항은 비교할 정답 문서가 없어 제외 (235문항)
- 답변 지표: `info_not_found` 유형 10문항은 정답 칸에 답 대신 채점 기준이 적혀 있어 일반적인 정답 기반 평가와 구분하기 위해 제외 (240문항)
- Faithfulness: 위 답변 평가 대상 중 추정 거절 답변을 제외하고 계산
- 채점 실패로 발생한 결측값은 해당 지표의 평균 계산에서 제외

[라운드별 실험 기록](docs/experiments) | [test 검색 평가 기록](docs/experiments/test.md)

## 한계 및 향후 개선

### 처리 속도

| 지표 | Naive RAG | 혼합 검색 + 리랭커 | 최종 구성 |
|---|---:|---:|---:|
| 문항당 평균 처리 시간 | 2.2초 | 4.3초 | 25.2초 |
| 문항당 평균 검색 처리 시간 | 0.4초 | 0.7초 | 21.7초 |

※ GPU 1장에서 test 250문항을 동시성 8로 처리한 전체 소요 시간을 문항 수로 나눈 값으로, 개별 요청의 응답 지연시간과는 다름.

최종 구성은 검색 과정에서 LLM을 7회 호출해 처리 비용이 증가함. 그러나 혼합 검색 + 리랭커만으로도 근거 문서가 지정된 test 235문항 중 전체 근거 문서를 가져오는 문항이 65%에 달함.

따라서 모든 문항에 비용이 큰 검색 방식을 적용하는 대신, 필요한 문항에만 적용하는 **적응형 검색**(Adaptive Retrieval)이 향후 개선 방향임.

### 답변 품질

근거 문서를 모두 가져왔음에도 오답을 생성하는 문항이 존재하므로, 생성 단계의 개선도 필요함.

## 기술 스택 및 실험 환경

| 구분 | 내용 |
|---|---|
| 언어 및 프레임워크 | Python, LangChain, LangGraph |
| 벡터 DB | Qdrant |
| 모델 서빙 | vLLM |
| 임베딩 모델 | Qwen3-Embedding-4B |
| 리랭킹 모델 | bge-reranker-v2-m3 |
| 생성 모델 | Qwen3.8-27B-FP8 |
| 평가 모델 | gemma-4-26B-A4B-it-NVFP4 |
| 색인 설정 | 512토큰 청크, 겹침 64토큰, 약 190만 청크 |
| 실행 환경 | Ubuntu 24.04 LTS, Docker, RTX A6000 48GB × 1 |
| 개발 도구 | Claude Code |

## 실행 방법

<details>
<summary>환경 설정 및 실행 명령</summary>

### 1. 실행 환경 및 데이터 준비

- Python 3.12, uv, Docker, NVIDIA 드라이버 및 NVIDIA Container Toolkit
- [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench)의 문서 및 평가 데이터

문서 데이터는 `.txt` 파일이 들어 있는 단일 폴더, 평가 데이터는 JSONL 파일 형태로 준비함.

### 2. 의존성 설치 및 환경 설정

```bash
git clone https://github.com/jhlee5647/enterprise-rag-project.git
cd enterprise-rag-project

uv sync --locked --python 3.12
cp .env.example .env
```

`.env`에서 다음 경로를 환경에 맞게 수정함.

| 환경변수 | 내용 |
|---|---|
| DOCS_DIR | 문서 데이터 폴더 |
| EVAL_FILE | 평가 JSONL 파일 |
| HF_HOME | 모델 파일 저장 폴더 |
| QDRANT_STORAGE | Qdrant 데이터 저장 폴더 |

경로는 절대 경로로 지정하고, 모델 및 Qdrant 저장 폴더는 미리 생성함. `.env.example`의 외부 전송 방지 관련 환경변수는 유지함.

### 3. 평가 데이터 분할

`EVAL_FILE`을 전체 500문항의 평가 파일로 지정한 뒤 실행함.

```bash
uv run --env-file .env python -m rag.split configs/naive.yaml
```

원본 평가 파일과 같은 폴더에 `-dev.jsonl`, `-test.jsonl` 파일이 생성됨. 이미 분할 파일이 존재하면 이 단계는 생략함.

이후 test 평가를 위해 `.env`의 `EVAL_FILE`을 생성된 test 파일로 변경함.

### 4. Docker 이미지 및 모델 다운로드

최초 실행 시 한 번 수행함.

```bash
uv run --env-file .env python -m rag.serve download qdrant
uv run --env-file .env python -m rag.serve download embed
uv run --env-file .env python -m rag.serve download rerank
uv run --env-file .env python -m rag.serve download gen
uv run --env-file .env python -m rag.serve download judge
```

모델 버전 및 Docker 이미지 설정은 [configs/servers.yaml](configs/servers.yaml)을 참고.

### 5. 검색 및 생성 서버 실행

```bash
uv run --env-file .env python -m rag.serve start qdrant
uv run --env-file .env python -m rag.serve start embed
uv run --env-file .env python -m rag.serve start rerank
uv run --env-file .env python -m rag.serve start gen
```

검색 단계의 GPU 메모리 할당 비율은 Embed 0.22, Rerank 0.07, Gen 0.70으로 설정되어 있음. GPU 환경이 다른 경우 `configs/servers.yaml`의 설정을 조정해야 할 수 있음.

### 6. 검색 평가

```bash
uv run --env-file .env python -m rag.retrieve configs/exp/test-final.yaml
```

동일 조건의 색인이 없으면 자동 생성함.

검색 결과와 평가 지표는 `runs/retrieve/test-final/` 아래의 실행 폴더에 저장됨.

### 7. 답변 생성

```bash
uv run --env-file .env python -m rag.generate configs/exp/test-final.yaml \
  --contexts "runs/retrieve/test-final/<실행시각>"
```

`<실행시각>`은 검색 평가 단계에서 생성된 실제 폴더명으로 변경함.

답변 생성 결과는 `runs/generate/test-final/` 아래의 실행 폴더에 저장됨.

### 8. 답변 평가

GPU 메모리 제약으로 생성 및 리랭킹 서버를 종료하고 채점 서버를 실행함. 답변 관련성 평가에 필요한 임베딩 서버는 유지함.

```bash
uv run --env-file .env python -m rag.serve stop gen
uv run --env-file .env python -m rag.serve stop rerank
uv run --env-file .env python -m rag.serve start judge

uv run --env-file .env python -m rag.score \
  "runs/generate/test-final/<실행시각>"
```

`<실행시각>`은 답변 생성 단계에서 생성된 실제 폴더명으로 변경함.

### 9. 평가 결과 확인 및 집계

검색 평가 결과는 검색 실행 폴더의 `metrics.json`에서 확인할 수 있음.

답변 평가 결과는 생성 실행 폴더의 `scores.jsonl`과 `metrics.json`에 저장됨. 기본 집계에는 `info_not_found` 유형도 포함되므로, README와 동일한 평가 조건을 적용하려면 문항별 점수를 별도로 집계해야 함.

```bash
uv run python - "runs/generate/test-final/<실행시각>/scores.jsonl" <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean

rows = [
    json.loads(line)
    for line in Path(sys.argv[1]).read_text().splitlines()
    if line.strip()
]

rows = [r for r in rows if r["type"] != "info_not_found"]

def scores(key, items):
    return [
        r["scores"][key]
        for r in items
        if r["scores"].get(key) is not None
    ]

def average(values):
    return mean(values) if values else None

relevance = scores("response_relevancy", rows)

answered = [
    r for r in rows
    if r["scores"].get("response_relevancy") is not None
    and r["scores"]["response_relevancy"] != 0
]

result = {
    "Answer Correctness": average(scores("answer_correctness_erb", rows)),
    "Answer Relevance": average(relevance),
    "Faithfulness": average(scores("faithfulness", answered)),
    "Estimated Refusal Rate": average([v == 0 for v in relevance]),
}

print(json.dumps(result, indent=2))
PY
```

다른 구성은 동일한 절차에서 설정 파일을 변경하여 평가할 수 있음.

- Naive RAG: `configs/exp/test-naive.yaml`
- 혼합 검색 + 리랭커: `configs/exp/test-hybrid-rerank.yaml`
- 최종 구성: `configs/exp/test-final.yaml`

현재 공개 설정을 기준으로 한 실행 방법이며, 과거 실험과의 설정 차이는 [test 검색 평가 기록](docs/experiments/test.md)을 참고.

### 10. 테스트

```bash
uv run --env-file .env.example pytest
```

</details>


## 개발 방식

Claude Code의 산출물을 직접 이해하고 검증할 수 있도록 개발 및 검증 규칙을 수립함.

- **설계**: 구현 전 질의응답을 통해 요구사항과 불명확한 사항을 구체화하고, 기술적 대안과 장단점을 검토해 설계안 및 작업 계획 결정
- **승인 절차**: 설계안, 예외 사항, PR 생성, 머지에 대한 4개의 승인 지점을 설정해 개발자 승인 없이 진행하지 못하도록 제한
- **작업 단위**: 개발자가 검토할 수 있는 크기(테스트 제외 변경 코드 100~200줄 목표)로 작업을 분리하고, 기능별 브랜치와 PR로 관리
- **코드 리뷰**: AI가 제시한 구현 방식, 가정 및 잠재적 위험의 타당성을 검토하고, 핵심 로직과 테스트 코드의 적절성을 직접 검증한 후 승인
- **검증**: 테스트 실행 명령과 원본 출력을 확인하고, 핵심 로직을 의도적으로 변경했을 때 테스트가 오류를 탐지하는지도 검증
- **변경 제한**: 개발자 승인 없이 기존 테스트 완화, 의존성 변경, 작업 범위 확장 금지

[AI 개발 및 검증 규칙](CLAUDE.md)

