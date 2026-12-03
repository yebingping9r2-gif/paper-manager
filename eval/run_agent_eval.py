"""
Agent 维度评测脚本

复用 retrieval_eval_set.json 的 25 条问题，对 LangGraph 版 PaperAgent 统计以下指标：
1. 任务完成率：能给出有效最终答案的比例
2. 平均执行步数：完成一个问题平均消耗的思考轮数
3. 检索工具调用率：至少调用一次检索/问答工具的比例（论文内容题必须检索，否则说明在凭常识编）
4. 反思触发率与通过率：Reflection 机制的实际工作强度
5. 平均耗时：单次问答端到端耗时

每条问题使用独立 session_id，避免多轮记忆互相污染。
"""
import os
import sys
import json
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.agent_service import PaperAgent


# 兜底文案：出现这些说明 Agent 没真正完成任务
INVALID_MARKERS = [
    "未能完成回答",
    "未能生成有效答案",
    "思考步数超限",
    "搜索失败",
]


def is_valid_answer(answer: str) -> bool:
    """判断答案是否有效（非空、不是兜底文案）"""
    if not answer or not answer.strip():
        return False
    return not any(marker in answer for marker in INVALID_MARKERS)


def evaluate_agent(paper_id: int, eval_set: list[dict], enable_reflection: bool = True,
                   run_tag: str = "run") -> dict:
    """逐条跑 Agent，收集过程指标

    run_tag: 用于隔离不同实验组的会话，避免对照组读到实验组的记忆
    """
    rows = []

    for i, item in enumerate(eval_set, start=1):
        query = item["query"]
        session_id = f"{run_tag}_{i}"

        agent = PaperAgent(paper_id)
        start = time.time()
        result = agent.run(query, enable_reflection=enable_reflection, session_id=session_id)
        cost = round(time.time() - start, 2)

        trace = result.get("trace", {})
        tool_calls = trace.get("tool_calls", [])
        answer = result.get("final_answer", "")

        # 是否调用了检索类工具
        used_retrieval = any(
            c.get("tool") in ("paper_search", "paper_qa") for c in tool_calls
        )

        rows.append({
            "index": i,
            "query": query,
            "session_id": session_id,
            "answer_valid": is_valid_answer(answer),
            "step_count": trace.get("step_count", 0),
            "tool_call_count": len(tool_calls),
            "tool_names": [c.get("tool") for c in tool_calls],
            "used_retrieval": used_retrieval,
            "reflect_times": trace.get("reflect_times", 0),
            "reflect_pass": trace.get("reflect_pass"),
            "cost_seconds": cost,
            "answer_preview": answer[:80]
        })

        print(f"[{i}/{len(eval_set)}] 步数{trace.get('step_count', 0)} "
              f"工具{len(tool_calls)}个 耗时{cost}s | {query[:30]}")

    # ============ 汇总指标 ============
    count = len(rows)

    complete_rate = sum(1 for r in rows if r["answer_valid"]) / count
    avg_steps = sum(r["step_count"] for r in rows) / count
    retrieval_rate = sum(1 for r in rows if r["used_retrieval"]) / count
    avg_tool_calls = sum(r["tool_call_count"] for r in rows) / count
    avg_cost = sum(r["cost_seconds"] for r in rows) / count
    reflect_triggered = sum(1 for r in rows if r["reflect_times"] > 0) / count
    reflect_passed = sum(1 for r in rows if r["reflect_pass"] is True) / count

    # 单步内就给出答案（一次工具都没调）的题目
    no_tool_queries = [r["query"] for r in rows if r["tool_call_count"] == 0]

    return {
        "paper_id": paper_id,
        "query_count": count,
        "enable_reflection": enable_reflection,
        "metrics": {
            "task_completion_rate": round(complete_rate, 4),
            "avg_step_count": round(avg_steps, 2),
            "retrieval_tool_rate": round(retrieval_rate, 4),
            "avg_tool_calls": round(avg_tool_calls, 2),
            "avg_cost_seconds": round(avg_cost, 2),
            "reflection_trigger_rate": round(reflect_triggered, 4),
            "reflection_pass_rate": round(reflect_passed, 4)
        },
        "no_tool_queries": no_tool_queries,
        "details": rows
    }


if __name__ == "__main__":
    paper_id = 15

    eval_path = os.path.join(os.path.dirname(__file__), "retrieval_eval_set.json")
    with open(eval_path, "r", encoding="utf-8") as f:
        eval_set = json.load(f)

    print("=" * 60)
    print(f"Agent 评测开始，共 {len(eval_set)} 条问题，paper_id={paper_id}")
    print("=" * 60)

    # 1. 开启反思
    print("\n【开启 Reflection 反思】")
    with_reflect = evaluate_agent(paper_id, eval_set, enable_reflection=True, run_tag="withreflect")

    # 2. 关闭反思，做对照
    print("\n【关闭 Reflection 反思（对照组）】")
    without_reflect = evaluate_agent(paper_id, eval_set, enable_reflection=False, run_tag="noreflect")

    # 3. 输出汇总
    print("\n" + "=" * 60)
    print("指标汇总")
    print("=" * 60)
    header = f"{'指标':<24}{'开启反思':<16}{'关闭反思':<16}"
    print(header)
    print("-" * 60)
    labels = {
        "task_completion_rate": "任务完成率",
        "avg_step_count": "平均执行步数",
        "retrieval_tool_rate": "检索工具调用率",
        "avg_tool_calls": "平均工具调用次数",
        "avg_cost_seconds": "平均耗时(秒)",
        "reflection_trigger_rate": "反思触发率",
        "reflection_pass_rate": "反思通过率"
    }
    for key, label in labels.items():
        v1 = with_reflect["metrics"][key]
        v2 = without_reflect["metrics"][key]
        print(f"{label:<24}{str(v1):<16}{str(v2):<16}")

    if with_reflect["no_tool_queries"]:
        print("\n未调用任何工具直接作答的题目（需要人工复核是否有编造）：")
        for q in with_reflect["no_tool_queries"]:
            print(f"  - {q}")

    # 4. 保存结果
    output = {
        "paper_id": paper_id,
        "query_count": len(eval_set),
        "with_reflection": with_reflect,
        "without_reflection": without_reflect
    }
    output_path = os.path.join(os.path.dirname(__file__), "agent_eval_result.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n评测结果已保存到: {output_path}")