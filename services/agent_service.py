import re
from config.logger import logger
from utils.exceptions import PaperManagerError
from services.vector_store import PaperVectorStore
from services.rag_service import rag_answer
from llm.client import chat_with_llm


class PaperAgent:
    """
    论文智能体：ReAct 范式 + 终局 Reflection 反思
    核心能力：自主判断是否调用检索/问答工具，自我校验答案忠实度
    """

    def __init__(self, paper_id: int):
        self.paper_id = paper_id
        self.vector_store = PaperVectorStore(paper_id)
        self.tools = self._register_tools()

        # 超参数配置
        self.max_react_steps = 4  # ReAct最大思考步数，防止死循环
        self.max_reflect_times = 1  # 最多反思1次，平衡效果与成本

    # ===================== 工具注册（对应ReAct的Action能力） =====================
    def _register_tools(self) -> dict:
        """注册Agent可用的工具，全部复用项目现有能力"""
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

    def _tool_paper_search(self, query: str) -> str:
        """工具1：混合检索原文片段，复用现有混合检索能力"""
        try:
            results = self.vector_store.hybrid_search(query, top_k=3)
            if not results:
                return "检索结果：未找到相关内容。"
            # 格式化为大模型易读的文本
            parts = []
            for i, item in enumerate(results, 1):
                parts.append(f"[{i}] 相似度{item['similarity']}\n{item['chunk']}")
            return "检索结果：\n" + "\n\n".join(parts)
        except Exception as e:
            return f"检索工具执行失败：{str(e)}"

    def _tool_paper_qa(self, question: str) -> str:
        """工具2：结构化RAG问答，复用现有RAG能力"""
        try:
            result = rag_answer(self.paper_id, question, use_hybrid=True, use_rewrite=True)
            return f"""问答结果：
核心结论：{result['summary']}
分点说明：
{chr(10).join(['- '+p for p in result['points']])}
"""
        except Exception as e:
            return f"问答工具执行失败：{str(e)}"

    # ===================== ReAct 核心组件 =====================
    @property
    def _react_system_prompt(self) -> str:
        """ReAct系统提示词：规定身份、工具、输出格式"""
        # 拼接工具描述
        tool_desc_list = []
        for name, info in self.tools.items():
            tool_desc_list.append(f"- 工具名：{name}\n  功能说明：{info['desc']}")
        tool_desc = "\n".join(tool_desc_list)

        return f"""你是专业的论文科研助手，只能基于当前论文内容回答问题，禁止编造论文中不存在的信息。

你可以使用以下工具辅助回答：
{tool_desc}

执行规则：
1. 按照「思考 → 行动 → 观测 → 再思考」的循环处理问题
2. 信息不足时主动调用工具，不要凭常识回答
3. 每次只能调用一个工具
4. 信息足够时直接给出最终答案

输出格式必须严格遵守：
- 思考：Thought: 你的分析与判断
- 调用工具：
Action: 工具名
Action Input: 工具输入参数
- 最终答案：
Final Answer: 完整的回答内容

注意：不要输出多余内容，严格按格式输出。
"""

    def _parse_action(self, llm_output: str) -> tuple[str, str, bool]:
        """
        解析模型输出，判断是调用工具还是给出最终答案
        返回：(工具名, 参数, 是否为最终答案)
        """
        # 匹配最终答案
        final_match = re.search(r"Final Answer:\s*(.+)", llm_output, re.DOTALL)
        if final_match:
            return "", final_match.group(1).strip(), True

        # 匹配工具调用
        action_match = re.search(r"Action:\s*(\w+)", llm_output)
        input_match = re.search(r"Action Input:\s*(.+)", llm_output)
        if action_match and input_match:
            return action_match.group(1).strip(), input_match.group(1).strip(), False

        # 解析失败
        return "", "无法解析输出格式，请按规定格式输出", False

    def _run_react_loop(self, query: str) -> str:
        """
        ReAct主循环：思考 → 调用工具 → 观测 → 再思考
        返回初步生成的答案
        """
        history = f"用户问题：{query}\n\n"
        step = 0

        while step < self.max_react_steps:
            step += 1
            logger.info(f"Agent第{step}步思考中，论文ID:{self.paper_id}")

            # 1. 大模型思考决策
            llm_output = chat_with_llm(history, system_prompt=self._react_system_prompt)
            history += llm_output + "\n"

            # 2. 解析输出
            action_name, action_input, is_final = self._parse_action(llm_output)

            # 3. 给出最终答案，结束循环
            if is_final:
                logger.info(f"Agent ReAct循环结束，共{step}步")
                return action_input

            # 4. 校验工具是否存在
            if action_name not in self.tools:
                observation = f"错误：不存在工具「{action_name}」，可用工具：{list(self.tools.keys())}"
                logger.warning(observation)
                history += f"Observation: {observation}\n\n"
                continue

            # 5. 执行工具，获取观测结果
            logger.info(f"Agent调用工具：{action_name}，参数：{action_input}")
            observation = self.tools[action_name]["func"](action_input)
            history += f"Observation: {observation}\n\n"

        # 超出最大步数
        logger.warning("Agent达到最大思考步数，强制结束")
        return "思考步数超限，未能完成回答，请换一种问法重试。"

    # ===================== Reflection 反思模块 =====================
    def _run_reflection(self, query: str, draft_answer: str) -> tuple[bool, str]:
        """
        终局反思：校验答案质量，返回(是否合格, 修改建议)
        校验维度：忠实度（是否有原文依据）、完整性（是否回答全部问题）、准确性
        """
        reflect_prompt = f"""请作为答案质检员，校验下面的论文问答是否合格。

用户问题：{query}
初步答案：{draft_answer}

校验规则：
1. 忠实度：所有结论必须基于论文内容，不能有编造的信息
2. 完整性：是否完整回答了用户的全部问题
3. 准确性：专业术语、数据、结论是否准确

请严格按格式输出：
- 是否合格：合格/不合格
- 存在问题：列出具体问题点
- 修改建议：给出具体的修正方向
"""
        try:
            result = chat_with_llm(reflect_prompt, system_prompt="你是严谨的答案质检员，只输出校验结果。")
            # 解析是否合格
            is_pass = "合格" in result and "不合格" not in result
            return is_pass, result
        except Exception as e:
            logger.warning(f"反思校验失败：{str(e)}")
            return True, ""  # 反思失败兜底：直接通过，不影响主流程

    # ===================== 对外主入口 =====================
    def run(self, query: str, enable_reflection: bool = True) -> dict:
        """
        执行完整Agent流程：ReAct循环 + 可选Reflection反思
        :param enable_reflection: 是否开启自我反思校验
        """
        try:
            # 1. ReAct循环生成初步答案
            draft_answer = self._run_react_loop(query)

            # 2. Reflection反思校验（可选）
            reflect_info = None
            final_answer = draft_answer
            if enable_reflection:
                is_pass, reflect_detail = self._run_reflection(query, draft_answer)
                reflect_info = {
                    "enabled": True,
                    "is_pass": is_pass,
                    "detail": reflect_detail
                }
                # 不合格则补充信息后重新生成（简化版：追加建议后再跑一轮）
                if not is_pass and self.max_reflect_times > 0:
                    logger.info("反思校验不通过，重新生成答案")
                    re_query = f"{query}\n\n请参考以下建议修正答案：{reflect_detail}"
                    final_answer = self._run_react_loop(re_query)

            logger.info(f"Agent问答完成，论文ID:{self.paper_id}")
            return {
                "paper_id": self.paper_id,
                "query": query,
                "final_answer": final_answer,
                "reflection": reflect_info
            }

        except Exception as e:
            logger.error(f"Agent运行失败：{str(e)}")
            raise PaperManagerError(f"智能助手运行失败：{str(e)}")
