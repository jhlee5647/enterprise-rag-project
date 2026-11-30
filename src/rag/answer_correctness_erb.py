"""생성 지표 ERB answer correctness: 답이 정답과 맞는지 채점 모델이 yes/no로 판정한다.

EnterpriseRAG-Bench(https://github.com/onyx-dot-app/EnterpriseRAG-Bench, 커밋 d36685e, MIT)의
`evaluate_answer_correctness`와 `score_answer`의 correctness 부분, `extract_json_from_response`를 옮겼다.
프롬프트와 판정을 읽는 규칙은 원본과 같다. 라이선스는 prompts/LICENSE-ERB에 있다. 원본과 다른 점은 셋이다.

- 채점 모델을 Chat Completions로 추론을 켜고 부른다. 원본은 Responses API에 추론 강도 medium을 넘긴다.
- 판정을 끝내 얻지 못하면 예외를 낸다. 원본은 0점으로 센다. `score`가 빈 점수로 두고 개수를 센다.
- 인용 제거와 정답 수정 단계가 없다. 원본의 `--skip-citation-stripping --no-correction`에 해당한다.
"""

import json
import re
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

# RAGAS의 AnswerCorrectness와 다른 지표라 이름에 erb를 붙인다.
NAME = "answer_correctness_erb"
# 저장소 루트 기준 경로. 파일 끝의 줄바꿈 하나는 원문에 없다.
PROMPT_FILE = Path("prompts/answer_correctness_erb.txt")
# 원본의 `_MAX_LLM_RETRIES`. 이름과 달리 다시 묻는 수가 아니라 묻는 횟수의 합이다.
MAX_ATTEMPTS = 3


def load_prompt() -> str:
    """원본 채점 프롬프트를 읽는다. `{query}`, `{gold_answer}`, `{candidate_answer}`를 채워 쓴다."""
    return PROMPT_FILE.read_text(encoding="utf-8").removesuffix("\n")


def extract_json_from_response(response: str) -> str:
    """채점 응답에서 JSON 부분을 꺼낸다. 원본의 순서를 그대로 따른다.

    1. 첫 `{`나 `[`부터 그에 맞는 마지막 `}`나 `]`까지가 JSON으로 읽히면 그것.
    2. 아니면 마크다운 코드 블록 안이 JSON으로 읽히면 그것.
    3. 아니면 `{...}`나 `[...]`처럼 보이는 첫 부분. 읽히는지는 보지 않는다.
    4. 다 아니면 앞뒤 공백을 뗀 응답 전체.
    """
    response = response.strip()

    first_brace = response.find("{")
    first_bracket = response.find("[")
    if first_brace != -1 or first_bracket != -1:
        if first_brace == -1:
            start, close_char = first_bracket, "]"
        elif first_bracket == -1 or first_brace < first_bracket:
            start, close_char = first_brace, "}"
        else:
            start, close_char = first_bracket, "]"
        last_close = response.rfind(close_char)
        if last_close != -1 and last_close >= start:
            candidate = response[start : last_close + 1]
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                pass

    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", response)
    if match:
        candidate = match.group(1).strip()
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", response)
    if match:
        return match.group(1)

    return response


def parse_judgement(response: str) -> bool:
    """채점 응답에서 답이 정답과 맞는지를 읽는다.

    `aligned` 값에 단어 yes가 있으면(대소문자 무시) 맞음이다. `aligned`가 없으면 맞지 않음이다.

    Raises:
        ValueError: JSON으로 읽히지 않는 경우.
        TypeError: JSON 객체가 아니거나 `aligned`가 문자열이 아닌 경우.
    """
    parsed = json.loads(extract_json_from_response(response))
    if not isinstance(parsed, dict):
        raise TypeError("판정이 JSON 객체가 아니다")
    aligned = parsed.get("aligned", "")
    if not isinstance(aligned, str):
        raise TypeError("판정의 aligned가 문자열이 아니다")
    return re.search(r"\byes\b", aligned, re.IGNORECASE) is not None


async def answer_correctness_erb(
    llm: BaseChatModel, template: str, question: str, gold_answer: str, answer: str
) -> float:
    """답이 정답과 맞으면 1.0, 아니면 0.0을 낸다.

    답이 빈 문자열이면 0.0, 정답이 빈 문자열이면 1.0이고, 이때는 채점 모델을 부르지 않는다. 답을 먼저 본다.
    공백만 있는 글은 빈 것으로 보지 않는다. 모두 원본과 같다.

    Args:
        llm: 채점 모델.
        template: `load_prompt()`의 프롬프트.
        question: 질문.
        gold_answer: 평가 파일의 정답.
        answer: 생성한 답.

    Raises:
        RuntimeError: `MAX_ATTEMPTS`번 물어도 판정을 얻지 못한 경우.
    """
    if not answer:
        return 0.0
    if not gold_answer:
        return 1.0
    message = HumanMessage(
        template.format(query=question, gold_answer=gold_answer, candidate_answer=answer)
    )
    error = None
    for _ in range(MAX_ATTEMPTS):
        try:
            return float(parse_judgement((await llm.ainvoke([message])).content))
        # 원본은 어떤 호출 실패든 읽지 못한 응답과 같게 다시 묻는다.
        except Exception as e:  # noqa: BLE001
            error = e
    raise RuntimeError(f"{MAX_ATTEMPTS}번 물어도 판정을 얻지 못했다: {error!r}") from error
