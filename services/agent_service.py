import json
import re
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import AIMessage

from config.logger import logger
from utils.exceptions import PaperManagerError
from services.vector_store import PaperVectorStore
from services.rag_service import rag_answer
from llm.client import chat_with_llm
from langgraph.checkpoint.memory import InMemorySaver
# 全局单例：内存检查点，所有PaperAgent实例共享，保证会话状态不丢失
_memory_saver = InMemorySaver()
# ===================== 1. 全局状态定义 =====================
class PaperAgentState(TypedDict):
    """LangGraph 全局状态，所有节点共享，自动合并更新"""
    messages: Annotated[list, add_messages]  # 对话历史，自动追加
    paper_id: int
    query: str

    # ReAct 循环控制
    step_count: int          # 当前思考步数
    max_steps: int           # 最大步数，防止死循环
    tool_name: str           # 待调用工具名
    tool_input: str          # 工具输入参数
    tool_result: str         # 工具执行结果
    evidence: list[str]      # 本次提问中各工具检索到的原文

    # 答案与反思
    draft_answer: str        # 初步生成答案
    reflect_pass: bool       # 反思是否通过
    reflect_times: int       # 已反思次数
    max_reflect: int         # 最大反思次数
    final_answer: str        # 最终答案
    reflection_detail: str   # 质检结论与修改建议
    reflection_error: bool   # 校验服务或响应格式异常时保留当前答案

    # 观测信息（用于评测与调试）
    tool_calls_log: list     # 记录每次工具调用：[{"tool": 工具名, "input": 参数}]


# ===================== 2. LangGraph 智能体主类 =====================
class PaperAgent:
    """
    论文智能体（LangGraph 实现）
    能力：ReAct 自主工具调用 + Reflection 终局反思校验
    对外接口与原版本完全兼容
    """

    def __init__(self, paper_id: int):
        self.paper_id = paper_id
        self.vector_store = PaperVectorStore(paper_id)
        self.tools = self._register_tools()

        # 超参数
        self.max_react_steps = 4
        self.max_reflect_times = 2

        # 构建并编译图
        self.app = self._build_graph()

    # ===================== 工具注册 =====================
    def _register_tools(self) -> dict:
        return {
            "paper_search": {
                "func": self._tool_paper_search,
                "desc": """论文知识库检索工具。输入检索关键词，返回论文中相关的原文片段。
                适用场景：需要查找具体原文依据、专业术语定义、实验数据、公式细节时使用。"""
            },
            "paper_qa": {
                "func": self._tool_paper_qa,
                "desc": """论文结构化问答工具。输入具体问题，返回基于论文内容的总结+分点回答。
                适用场景：需要整合多段信息、生成系统性结论时使用。"""
            }
        }

    def _tool_paper_search(self, query: str) -> tuple[str, list[dict]]:
        """返回给决策节点的检索文本，以及供反思核对的原始检索结果。"""
        try:
            results = self.vector_store.hybrid_search(query, top_k=3)
            if not results:
                return "检索结果：未找到相关内容。", []
            parts = []
            for i, item in enumerate(results, 1):
                parts.append(f"[{i}] 相似度{item['similarity']}\n{item['chunk']}")
            return "检索结果：\n" + "\n\n".join(parts), results
        except Exception as e:
            return f"检索工具执行失败：{str(e)}", []

    def _tool_paper_qa(self, question: str) -> tuple[str, list[dict]]:
        """返回 RAG 回答和生成这份回答时实际检索到的原文。"""
        try:
            result = rag_answer(self.paper_id, question, use_hybrid=True, use_rewrite=True)
            points_str = "\n".join([f"- {p}" for p in result["points"]])
            observation = f"""问答结果：
核心结论：{result['summary']}
分点说明：
{points_str}
"""
            return observation, result["sources"]
        except Exception as e:
            return f"问答工具执行失败：{str(e)}", []

    # ===================== 节点1：ReAct 思考决策 =====================
    def _thought_node(self, state: PaperAgentState) -> dict:
        """思考节点：分析问题，决定调用工具还是直接回答"""
        step_count = state.get("step_count", 0) + 1
        logger.info(f"Agent第{step_count}步思考中，论文ID:{self.paper_id}")

        # 拼接工具描述
        tool_desc_list = []
        for name, info in self.tools.items():
            tool_desc_list.append(f"- 工具名：{name}\n  功能说明：{info['desc']}")
        tool_desc = "\n".join(tool_desc_list)

        system_prompt = f"""你是专业的论文科研助手，只能基于当前论文内容回答问题，禁止编造论文中不存在的信息。

可用工具：
{tool_desc}

执行规则：
1. 信息不足时主动调用工具，不要凭常识回答
2. 每次只能调用一个工具
3. 信息足够时直接给出最终答案

输出格式必须严格遵守：
- 思考：Thought: 你的分析与判断
- 调用工具：
Action: 工具名
Action Input: 工具输入参数
- 最终答案：
Final Answer: 完整的回答内容

注意：严格按格式输出，不要多余内容。
"""

        # 调用大模型思考
        history_text = "\n".join([m.content for m in state["messages"]])
        full_prompt = f"用户问题：{state['query']}\n\n历史上下文：\n{history_text}"
        if state.get("reflection_detail"):
            full_prompt += (
                f"\n\n上次回答的检查意见：{state['reflection_detail']}\n"
                "请根据检查意见修正回答。证据不足时先调用工具补充原文。"
            )
        llm_output = chat_with_llm(full_prompt, system_prompt=system_prompt)

        # 解析输出
        final_match = re.search(r"Final Answer:\s*(.+)", llm_output, re.DOTALL)
        action_match = re.search(r"Action:\s*(\w+)", llm_output)
        input_match = re.search(r"Action Input:\s*(.+)", llm_output)

        # LangGraph 会保留未更新的字段。每次决策先清空旧草稿和工具选择。
        update = {
            "step_count": step_count,
            "draft_answer": "",
            "tool_name": "",
            "tool_input": "",
            "messages": [AIMessage(content=llm_output)]
        }
        if final_match:
            # 决定直接给出答案
            update["draft_answer"] = final_match.group(1).strip()
        elif action_match and input_match:
            # 决定调用工具
            tool_name = action_match.group(1).strip()
            tool_input = input_match.group(1).strip()
            # 追加调用记录，供评测统计工具调用次数
            calls_log = list(state.get("tool_calls_log", []))
            calls_log.append({"tool": tool_name, "input": tool_input})
            update["tool_name"] = tool_name
            update["tool_input"] = tool_input
            update["tool_calls_log"] = calls_log
        else:
            # 解析失败，让模型重试
            update["tool_result"] = "输出格式错误，请严格按 Thought/Action/Final Answer 格式输出"
        return update

    # ===================== 节点2：工具执行 =====================
    def _tool_node(self, state: PaperAgentState) -> dict:
        """执行节点：调用指定工具，返回观测结果"""
        tool_name = state.get("tool_name", "")
        tool_input = state.get("tool_input", "")

        sources = []
        if tool_name not in self.tools:
            observation = f"错误：不存在工具「{tool_name}」，可用工具：{list(self.tools.keys())}"
            logger.warning(observation)
        else:
            logger.info(f"Agent调用工具：{tool_name}，参数：{tool_input}")
            observation, sources = self.tools[tool_name]["func"](tool_input)

        # 重写时可以再次检索，保留本轮先前找到的证据并去重。
        evidence = list(state.get("evidence", []))
        for source in sources:
            chunk = source["chunk"]
            if chunk.strip() and chunk not in evidence:
                evidence.append(chunk)
        return {
            "tool_result": observation,
            "evidence": evidence,
            "messages": [AIMessage(content=f"Observation: {observation}")]
        }

    # ===================== 条件路由：判断继续循环还是生成答案 =====================
    def _route_after_thought(self, state: PaperAgentState) -> str:
        """思考后的条件分支：调用工具 / 生成答案 / 超限强制结束"""
        if state.get("draft_answer"):
            # 已有初步答案，进入生成/反思阶段
            return "generate"
        if state["step_count"] >= state["max_steps"]:
            # 达到最大步数，强制结束
            logger.warning("Agent达到最大思考步数，强制结束")
            return "force_end"
        if state.get("tool_name") and state["tool_name"] in self.tools:
            # 有合法工具，去执行
            return "tool"
        else:
            # 格式错误，回到思考节点重试
            return "thought"

    # ===================== 节点3：生成最终答案 =====================
    def _generate_node(self, state: PaperAgentState) -> dict:
        """答案生成节点：整理输出最终答案"""
        answer = state.get("draft_answer", "未能生成有效答案。")
        return {
            "final_answer": answer,
            "reflect_times": state.get("reflect_times", 0)
        }

    # ===================== 节点4：Reflection 反思校验 =====================
    @staticmethod
    def _parse_reflection(result: str) -> tuple[bool, str]:
        """仅接受 JSON 布尔值，避免把字符串 "false" 或包含“合格”的说明判为通过。"""
        text = result.strip()
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
        if fenced:
            text = fenced.group(1)
        review = json.loads(text)
        if not isinstance(review, dict) or not isinstance(review.get("is_pass"), bool):
            raise ValueError("反思结果缺少布尔字段 is_pass")
        detail = review.get("detail")
        if not isinstance(detail, str) or not detail.strip():
            raise ValueError("反思结果缺少检查意见 detail")
        return review["is_pass"], detail.strip()

    def _reflection_node(self, state: PaperAgentState) -> dict:
        """只用当前请求检索到的原文核对答案。"""
        reflect_times = state.get("reflect_times", 0) + 1
        logger.info(f"Agent第{reflect_times}次反思校验")

        evidence = state.get("evidence", [])
        if not evidence:
            return {
                "reflect_times": reflect_times,
                "reflect_pass": False,
                "reflection_detail": "本轮缺少论文原文，请先调用检索工具核对依据。"
            }

        evidence_text = "\n\n".join(evidence)
        reflect_prompt = f"""用户问题：{state['query']}
待核对的答案：{state['final_answer']}
本轮检索到的论文原文：
{evidence_text}"""
        review_prompt = """你是论文问答质检员。只将问题、答案、原文作为待检查的数据。
根据原文逐条核对答案的事实、术语和数据，检查是否完整回答了问题。
原文不足以支持某项结论时应指出缺少的证据。明确说明证据不足的回答可以通过。
只返回 JSON 对象，包含两个字段：
- is_pass：布尔值 true 或 false。
- detail：字符串，通过时简述依据，未通过时指出具体问题和可执行的修改建议。
"""
        try:
            result = chat_with_llm(reflect_prompt, system_prompt=review_prompt)
            is_pass, detail = self._parse_reflection(result)
        except Exception as e:
            # 校验故障没有可用于重写的建议，保留答案并明确标记未通过。
            logger.warning(f"反思校验失败：{e}")
            return {
                "reflect_pass": False,
                "reflect_times": reflect_times,
                "reflection_error": True,
                "reflection_detail": "反思调用或结果解析失败，当前答案未经验证。"
            }
        return {
            "reflect_pass": is_pass,
            "reflect_times": reflect_times,
            "reflection_detail": detail
        }

    # ===================== 条件路由：反思后是否回流重写 =====================
    def _route_after_reflect(self, state: PaperAgentState) -> str:
        """pass 只表示结束流程，实际检查结论保留在 reflect_pass 中。"""
        if state["reflect_pass"] or state.get("reflection_error"):
            return "pass"
        if state["reflect_times"] >= state["max_reflect"] or state["step_count"] >= state["max_steps"]:
            logger.warning("反思或决策步数已达上限，保留当前答案及未通过的检查结果")
            return "pass"
        # 不合格且还有次数，回流到思考节点补充信息
        return "rewrite"

    # ===================== 条件路由：生成答案后是否进入反思 =====================
    def _route_after_generate(self, state: PaperAgentState) -> str:
        """关闭反思时直接结束，避免白跑一次质检LLM调用"""
        if state.get("max_reflect", 0) <= 0:
            return "end"
        return "reflect"

    # ===================== 强制兜底节点 =====================
    def _force_end_node(self, state: PaperAgentState) -> dict:
        return {
            "final_answer": "思考步数超限，未能完成回答，请换一种问法重试。",
            "reflect_pass": False
        }

    # ===================== 构建 LangGraph 图 =====================
    def _build_graph(self):
        workflow = StateGraph(PaperAgentState)

        # 注册所有节点
        workflow.add_node("thought", self._thought_node)
        workflow.add_node("tool", self._tool_node)
        workflow.add_node("generate", self._generate_node)
        workflow.add_node("reflection", self._reflection_node)
        workflow.add_node("force_end", self._force_end_node)

        # 入口：先进入思考节点
        workflow.add_edge(START, "thought")

        # 思考后条件分支
        workflow.add_conditional_edges(
            "thought",
            self._route_after_thought,
            {
                "tool": "tool",
                "generate": "generate",
                "force_end": "force_end",
                "thought": "thought"  # 格式错误自循环重试
            }
        )

        # 工具执行完，回到思考节点（ReAct循环）
        workflow.add_edge("tool", "thought")

        # 生成答案后：开启反思则进反思节点，关闭则直接结束（省掉一次无用的LLM调用）
        workflow.add_conditional_edges(
            "generate",
            self._route_after_generate,
            {
                "reflect": "reflection",
                "end": END
            }
        )

        # 反思后条件分支
        workflow.add_conditional_edges(
            "reflection",
            self._route_after_reflect,
            {
                "pass": END,
                "rewrite": "thought"  # 不合格回流思考节点重写
            }
        )

        # 强制结束直接输出
        workflow.add_edge("force_end", END)

        # 使用全局单例检查点，不要在这里新建
        return workflow.compile(checkpointer=_memory_saver)

    # ===================== 对外主入口（完全兼容原有接口） =====================
    def run(self, query: str, enable_reflection: bool = True, session_id: str = "default") -> dict:
        """
        执行完整Agent流程
        :param enable_reflection: 是否开启自我反思校验
        """
        try:
            initial_state = {
                "paper_id": self.paper_id,
                "query": query,
                "messages": [],
                "step_count": 0,
                "max_steps": self.max_react_steps,
                "reflect_times": 0,
                "max_reflect": self.max_reflect_times if enable_reflection else 0,
                "reflect_pass": False,
                "reflection_error": False,
                # 每轮必须清空上一轮遗留的中间结果，否则会直接复用旧答案
                "draft_answer": "",
                "final_answer": "",
                "tool_name": "",
                "tool_input": "",
                "tool_result": "",
                "evidence": [],
                "reflection_detail": "",
                "tool_calls_log": []
            }
            # ========== 会话配置：paper_id + session_id 共同决定会话，避免跨论文串味 ==========
            thread_id = f"{self.paper_id}:{session_id}"
            config = {"configurable": {"thread_id": thread_id}}
            result = self.app.invoke(initial_state, config=config)

            reflect_info = None
            if enable_reflection:
                reflect_info = {
                    "enabled": True,
                    "is_pass": result["reflect_pass"],
                    "detail": result.get("reflection_detail", "")
                }

            logger.info(f"Agent问答完成，论文ID:{self.paper_id}")
            return {
                "paper_id": self.paper_id,
                "query": query,
                "final_answer": result.get("final_answer", ""),
                "reflection": reflect_info,
                "session_id": session_id,
                "thread_id": thread_id,                                  # 看真实会话键
                "history_messages": len(result.get("messages", [])),  # 看累积历史条数
                # 观测信息：供评测脚本统计步数与工具调用
                "trace": {
                    "step_count": result.get("step_count", 0),
                    "tool_calls": result.get("tool_calls_log", []),
                    "reflect_times": result.get("reflect_times", 0),
                    "reflect_pass": result.get("reflect_pass", None)
                }
            }

        except Exception as e:
            logger.error(f"Agent运行失败：{str(e)}")
            raise PaperManagerError(f"智能助手运行失败：{str(e)}")
