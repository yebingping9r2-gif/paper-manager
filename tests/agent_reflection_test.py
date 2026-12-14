"""用固定模型输出跑真实 LangGraph，覆盖反思、重写和会话状态的边界。"""

from unittest.mock import Mock

import pytest

from services import agent_service


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.setattr(agent_service, "_memory_saver", agent_service.InMemorySaver())
    return agent_service.PaperAgent(15)


def test_rewrite_uses_feedback_and_executes_new_search(agent, monkeypatch):
    first = {"chunk": "The model optimizes the training loss.", "similarity": 0.8}
    second = {"chunk": "The optimizer is Adam.", "similarity": 0.9}
    qa = Mock(return_value={"summary": "SGD", "points": [], "sources": [first]})
    search = Mock(return_value=[first, second])
    monkeypatch.setattr(agent_service, "rag_answer", qa)
    monkeypatch.setattr(agent.vector_store, "hybrid_search", search)
    model = Mock(side_effect=[
        "Action: paper_qa\nAction Input: optimizer",
        "Final Answer: SGD",
        '{"is_pass": false, "detail": "合格依据不足，请检索优化器原句"}',
        "Action: paper_search\nAction Input: Adam",
        "Final Answer: Adam",
        '```json\n{"is_pass": true, "detail": "优化器与原文一致"}\n```',
    ])
    monkeypatch.setattr(agent_service, "chat_with_llm", model)

    result = agent.run("用了什么优化器？")

    prompts = [call.args[0] for call in model.call_args_list]
    assert first["chunk"] in prompts[2]
    assert "请检索优化器原句" in prompts[3]
    search.assert_called_once_with("Adam", top_k=3)
    assert second["chunk"] in prompts[4]
    assert prompts[5].count(first["chunk"]) == 1
    assert second["chunk"] in prompts[5]
    assert result["final_answer"] == "Adam"
    assert result["trace"]["step_count"] == 4
    assert result["trace"]["reflect_times"] == 2
    assert result["reflection"]["is_pass"] is True


def test_bad_action_does_not_restore_draft_or_exceed_step_limit(agent, monkeypatch):
    search = Mock(return_value=[{"chunk": "Source", "similarity": 0.5}])
    monkeypatch.setattr(agent.vector_store, "hybrid_search", search)
    model = Mock(side_effect=[
        "Action: paper_search\nAction Input: optimizer",
        "Final Answer: old",
        '{"is_pass": false, "detail": "请补充依据"}',
        "格式不符合约定",
        "Final Answer: revised",
        '{"is_pass": false, "detail": "仍缺少依据"}',
    ])
    monkeypatch.setattr(agent_service, "chat_with_llm", model)
    agent.max_reflect_times = 3

    result = agent.run("问题")

    assert result["final_answer"] == "revised"
    assert result["trace"]["step_count"] == 4
    assert result["trace"]["reflect_pass"] is False
    assert result["reflection"]["detail"] == "仍缺少依据"


@pytest.mark.parametrize("review", [
    '{"is_pass":"false","detail":"合格"}',
    '{"is_pass":1,"detail":"合格"}',
    '是否合格：合格',
    TimeoutError(),
])
def test_invalid_review_preserves_answer_without_passing(agent, monkeypatch, review):
    monkeypatch.setattr(agent.vector_store, "hybrid_search", Mock(
        return_value=[{"chunk": "Evidence", "similarity": 0.5}]
    ))
    model = Mock(side_effect=["Action: paper_search\nAction Input: x", "Final Answer: A", review])
    monkeypatch.setattr(agent_service, "chat_with_llm", model)

    result = agent.run("问题")

    assert result["final_answer"] == "A"
    assert result["reflection"]["is_pass"] is False
    assert result["trace"]["reflect_pass"] is False
    assert model.call_count == 3


def test_followup_keeps_messages_but_resets_evidence_and_feedback(agent, monkeypatch):
    monkeypatch.setattr(agent.vector_store, "hybrid_search", Mock(
        return_value=[{"chunk": "First evidence", "similarity": 0.8}]
    ))
    model = Mock(side_effect=[
        "Action: paper_search\nAction Input: x",
        "Final Answer: A",
        '{"is_pass":true,"detail":"第一问的检查结论"}',
        "Final Answer: B",
        "Final Answer: 无法核实",
        "Final Answer: C",
    ])
    monkeypatch.setattr(agent_service, "chat_with_llm", model)

    agent.run("第一问")
    followup = agent_service.PaperAgent(15).run("第二问")
    assert "First evidence" in model.call_args_list[3].args[0]
    assert "第一问的检查结论" not in model.call_args_list[3].args[0]
    assert "缺少论文原文" in model.call_args_list[4].args[0]
    assert followup["reflection"]["is_pass"] is False
    assert followup["trace"]["reflect_times"] == 2

    unchecked = agent.run("第三问", enable_reflection=False)
    assert unchecked["reflection"] is None
    assert unchecked["trace"]["reflect_times"] == 0
    assert "缺少论文原文" not in model.call_args_list[5].args[0]
