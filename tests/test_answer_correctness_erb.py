"""ERB answer correctness가 원본의 프롬프트, 판정 읽기, 점수 규칙을 따르는지 본다.

채점 모델은 정해 둔 응답을 차례로 돌려주는 가짜다. 실제 채점 서버는 부르지 않는다.
"""

import asyncio
import hashlib
from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage

from rag import score as score_module
from rag.answer_correctness_erb import (
    answer_correctness_erb,
    extract_json_from_response,
    load_prompt,
    parse_judgement,
)
from rag.config import Judge

# 원본 프롬프트(커밋 d36685e의 ANSWER_WHOLISTIC_EVALUATION_PROMPT)의 sha256.
ERB_PROMPT_SHA256 = "4d6576199462e8c919837430d1e4a2fd73465294761d833185ba7c5ab29ca633"
YES = '{"reason": "Same facts.", "aligned": "yes"}'
NO = '{"reason": "Wrong year.", "aligned": "no"}'


class FakeJudge:
    """응답(문자열)이나 예외를 차례로 돌려주는 채점 모델. 받은 메시지를 기록한다."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(content=reply)


def judge(llm, question="Q?", gold="G", answer="A"):
    return asyncio.run(answer_correctness_erb(llm, load_prompt(), question, gold, answer))


def test_prompt_is_the_erb_original():
    """프롬프트 파일이 원문과 같다. 한 글자라도 바뀌면 ERB 지표라 부를 수 없다."""
    assert hashlib.sha256(load_prompt().encode()).hexdigest() == ERB_PROMPT_SHA256


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (YES, True),
        (NO, False),
        ('{"reason": "r", "aligned": "YES, aligned."}', True),
        # 단어 경계: yes가 다른 단어의 일부면 맞음이 아니다
        ('{"reason": "r", "aligned": "yesterday"}', False),
        # aligned가 없으면 맞지 않음이다 (다시 묻지 않는다)
        ('{"reason": "r"}', False),
        # JSON 앞뒤에 글이 붙은 응답, 코드 블록 안의 응답
        ('Here you go: {"reason": "r", "aligned": "no"} Thanks.', False),
        ('Result:\n```json\n{"reason": "r", "aligned": "yes"}\n```', True),
    ],
)
def test_reads_judgement_like_erb(response, expected):
    """채점 응답을 원본과 같은 규칙으로 읽는다."""
    assert parse_judgement(response) is expected


@pytest.mark.parametrize(
    ("response", "error"),
    [
        ("yes", ValueError),  # JSON이 아님
        ('{"reason": "r", "aligned": "yes"', ValueError),  # 닫히지 않은 JSON
        ("", ValueError),
        ('{"reason": "r", "aligned": true}', TypeError),  # aligned가 문자열이 아님
        ('["yes"]', TypeError),  # 객체가 아님
    ],
)
def test_rejects_unreadable_judgement(response, error):
    """읽지 못한 응답은 예외를 낸다. 부르는 쪽이 다시 묻는다."""
    with pytest.raises(error):
        parse_judgement(response)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ('x {"a": {"b": 1}} y', '{"a": {"b": 1}}'),
        ('[1, {"a": 2}]', '[1, {"a": 2}]'),  # [ 가 { 보다 앞이면 배열로 본다
        ('{ broken ```json\n{"a": 1}\n```', '{"a": 1}'),  # 앞의 것이 깨지면 코드 블록
        ("say {not json} ok", "{not json}"),  # 그래도 없으면 { ... } 처럼 보이는 부분
        ("  plain  ", "plain"),
    ],
)
def test_extracts_json_in_erb_order(response, expected):
    """JSON을 꺼내는 세 방법과 마지막 반환값이 원본과 같다."""
    assert extract_json_from_response(response) == expected


@pytest.mark.parametrize(("reply", "expected"), [(YES, 1.0), (NO, 0.0)])
def test_scores_one_or_zero(reply, expected):
    """맞음 판정은 1점, 아니면 0점이다."""
    assert judge(FakeJudge(reply)) == expected


def test_sends_filled_prompt_as_single_user_message():
    """질문, 정답, 답을 제자리에 채워 user 메시지 하나로 보낸다."""
    # Arrange
    llm = FakeJudge(YES)

    # Act
    judge(llm, question="When?", gold="In 2023.", answer="It was {2023}.")

    # Assert: 답에 든 중괄호는 그대로 남고, 원문의 {{ }}는 JSON 예시의 중괄호가 된다
    [[message]] = llm.calls
    assert isinstance(message, HumanMessage)
    assert "## Query\n```\nWhen?\n```" in message.content
    assert "## Gold Answer\n```\nIn 2023.\n```" in message.content
    assert "## Candidate Answer\n```\nIt was {2023}.\n```" in message.content
    assert message.content.endswith('"aligned": "yes or no"\n}')


@pytest.mark.parametrize("first", ["not json", '{"aligned": 1}', ConnectionError("refused")])
def test_asks_again_after_unreadable_reply_or_failed_call(first):
    """읽지 못한 응답과 실패한 호출은 다시 묻고, 그다음 판정을 쓴다."""
    # Arrange
    llm = FakeJudge(first, YES)

    # Act / Assert
    assert judge(llm) == 1.0
    assert len(llm.calls) == 2


def test_raises_after_three_attempts():
    """3번 물어도 판정을 얻지 못하면 0점으로 세지 않고 예외를 낸다. score가 빈 점수로 둔다."""
    # Arrange
    llm = FakeJudge("a", ConnectionError("refused"), "c", YES)

    # Act / Assert
    with pytest.raises(RuntimeError, match="3번"):
        judge(llm)
    assert len(llm.calls) == 3


@pytest.mark.parametrize(
    ("gold", "answer", "expected"),
    [("G", "", 0.0), ("", "A", 1.0), ("", "", 0.0)],  # 둘 다 비면 답을 먼저 본다
)
def test_empty_text_is_scored_without_judge(gold, answer, expected):
    """답이 비면 0점, 정답이 비면 1점이고 채점 모델을 부르지 않는다."""
    # Arrange
    llm = FakeJudge()

    # Act / Assert
    assert judge(llm, gold=gold, answer=answer) == expected
    assert llm.calls == []


def test_whitespace_answer_is_judged():
    """공백만 있는 답은 빈 것으로 보지 않고 채점 모델에 보낸다."""
    # Arrange
    llm = FakeJudge(NO)

    # Act / Assert
    assert judge(llm, answer="  ") == 0.0
    assert len(llm.calls) == 1


def test_scorer_uses_judge_server_and_question_reference_answer(monkeypatch):
    """채점기는 config의 채점 서버를 추론을 켜고 temperature 없이 부르며, 문맥은 넘기지 않는다."""
    # Arrange
    seen = {}

    async def fake(llm, template, question, gold_answer, answer):
        seen.update(llm=llm, template=template, args=(question, gold_answer, answer))
        return 1.0

    monkeypatch.setattr(score_module, "answer_correctness_erb", fake)
    config = SimpleNamespace(
        judge=Judge(base_url="http://127.0.0.1:8002/v1", model="j", revision="r")
    )
    inputs = {"question": "q", "answer": "a", "contexts": ["c"], "reference": "ref"}

    # Act
    value = asyncio.run(score_module.erb_scorer(config)(inputs))

    # Assert
    assert value == 1.0
    assert seen["args"] == ("q", "ref", "a")
    assert seen["template"] == load_prompt()
    llm = seen["llm"]
    assert (llm.openai_api_base, llm.model_name) == ("http://127.0.0.1:8002/v1", "j")
    # 0으로 두면 추론이 되풀이되다 한도에서 잘리는 판정이 있다
    assert llm.temperature is None
    assert llm.extra_body == {"chat_template_kwargs": {"enable_thinking": True}}
    # 추론이 길어도 판정이 잘리지 않을 한도다
    assert llm.max_tokens == 8192


def test_score_command_adds_the_metric_to_ragas_metrics(monkeypatch):
    """score 명령은 RAGAS 지표에 answer_correctness_erb를 더해 채점한다."""
    # Arrange
    server = SimpleNamespace(base_url="http://127.0.0.1:1/v1", model="m", revision="r")
    config = SimpleNamespace(judge=server, embedding=server)
    seen = {}

    def fake_score(run_dir, eval_file, scorers, servers):
        seen.update(scorers)
        return {"mean": {}, "empty": {}}

    monkeypatch.setattr(score_module, "load_config", lambda path: config)
    monkeypatch.setattr(score_module, "check_model", lambda *args: {})
    monkeypatch.setattr(score_module, "ragas_scorers", lambda config: {"faithfulness": "ragas"})
    monkeypatch.setattr(score_module, "erb_scorer", lambda config: "erb")
    monkeypatch.setattr(score_module, "score", fake_score)
    monkeypatch.setenv("EVAL_FILE", "eval.jsonl")

    # Act
    score_module.main(["runs/generate/x/1"])

    # Assert
    assert seen == {"faithfulness": "ragas", "answer_correctness_erb": "erb"}
