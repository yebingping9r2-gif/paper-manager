import re
import requests
import json
from config.llm_config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
# ===================== 1. 大模型API配置（和你项目里的配置保持一致即可） =====================


def chat_llm(prompt: str, system_prompt: str = "你是一个智能助手。") -> str:
    """通用大模型调用函数，兼容OpenAI接口规范"""
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json"
    }
    data = {
        "model": LLM_MODEL,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
    }
    try:
        resp = requests.post(
            f"{LLM_BASE_URL}",
            headers=headers,
            json=data,
            timeout=30
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"[模型调用出错] {str(e)}"


# ===================== 2. 工具定义（两个极简工具，模拟真实能力） =====================
def calculator(expression: str) -> str:
    """
    工具1：计算器
    功能：执行简单的数学计算，输入数学表达式字符串，返回计算结果
    """
    try:
        # 简单安全过滤，只允许数字和基础运算符
        allowed_chars = set("0123456789+-*/(). ")
        if not all(c in allowed_chars for c in expression):
            return "错误：只支持加减乘除和括号的数学表达式"
        result = eval(expression)
        return f"计算结果：{result}"
    except Exception as e:
        return f"计算失败：{str(e)}"


def paper_search(keyword: str) -> str:
    """
    工具2：论文检索（模拟版）
    功能：模拟从论文知识库中检索相关片段，对应你项目里的混合检索能力
    """
    # 模拟知识库，固定返回几段SASRec论文的内容
    knowledge_base = {
        "损失函数": "SASRec训练使用二元交叉熵损失（Binary Cross-Entropy Loss），采用负采样方式训练。",
        "优化器": "SASRec使用Adam优化器进行训练，学习率设置为0.001。",
        "注意力块": "SASRec默认使用2个自注意力块（Self-Attention Block），每个块包含自注意力层和前馈神经网络。",
        "数据集": "实验使用了Beauty、Games、Steam、MovieLens-1M四个公开数据集。"
    }
    # 简单关键词匹配，模拟检索过程
    for key, content in knowledge_base.items():
        if key in keyword or keyword in key:
            return f"[检索结果] {content}"
    return "[检索结果] 未找到相关内容，请更换关键词重试。"


# 工具注册表：名字 -> 函数，Agent调用工具时通过名字查找
TOOLS = {
    "calculator": calculator,
    "paper_search": paper_search
}

# 工具描述，会放进提示词里，告诉Agent有哪些工具可用
TOOLS_DESCRIPTION = """
可用工具列表：
1. calculator：数学计算器，输入数学表达式，返回计算结果。适用场景：所有需要数值计算的问题。
2. paper_search：论文知识库检索，输入关键词，返回论文中的相关片段。适用场景：回答论文相关的专业问题。

使用规则：
- 如果你不知道答案、需要计算、需要查资料，就调用工具
- 每次只能调用一个工具
- 调用格式必须严格如下：
Action: 工具名
Action Input: 工具输入参数
"""


# ===================== 3. ReAct 系统提示词（核心：规定思考和输出格式） =====================
REACT_SYSTEM_PROMPT = """你是一个具备推理和工具调用能力的ReAct智能体。
你需要按照「思考 -> 行动 -> 观测 -> 再思考」的循环来解决问题。

{tools_description}

输出格式严格遵守以下规则：
1. 每一步先输出你的思考，格式：Thought: 你对当前问题的分析和思考
2. 如果需要调用工具获取信息，输出：
Action: 工具名称
Action Input: 传给工具的参数
3. 当你已经有足够信息可以回答时，输出最终答案，格式：
Final Answer: 你的完整答案

注意：
- 不要一次性输出多轮，每轮只输出一步思考和一个行动
- 必须严格按照格式输出，不要添加多余的解释和markdown标记
- 不确定的信息一定要调用工具，不要编造答案
""".format(tools_description=TOOLS_DESCRIPTION)


# ===================== 4. 解析模型输出，提取动作和参数 =====================
def parse_action(response: str) -> tuple[str, str, bool]:
    """
    解析模型输出，判断是调用工具还是给出最终答案
    返回：(action_name, action_input, is_final)
    - 如果是最终答案：is_final=True，前两个参数无意义
    - 如果是调用工具：is_final=False，返回工具名和输入参数
    """
    # 先判断是否给出了最终答案
    #re.search：在模型输出中寻找匹配的内容。
    #r"Final Answer:\s*(.+)"：寻找以 "Final Answer:" 开头的句子。\s* 匹配冒号后可能存在的空格，(.+) 捕获后面的所有内容（也就是最终答案）。
    #re.DOTALL：这是一个关键参数。它让 . 能够匹配换行符，确保如果最终答案有多行，也能被完整提取出来。
    final_match = re.search(r"Final Answer:\s*(.+)", response, re.DOTALL)
    if final_match:
        return "", final_match.group(1).strip(), True

    # 解析工具调用
    action_match = re.search(r"Action:\s*(\w+)", response)
    input_match = re.search(r"Action Input:\s*(.+)", response)
    
    if action_match and input_match:
        action_name = action_match.group(1).strip()
        action_input = input_match.group(1).strip()
        return action_name, action_input, False

    # 解析失败，返回错误
    return "", "无法解析模型输出格式", False


# ===================== 5. ReAct Agent 主循环（核心逻辑） =====================
def run_react_agent(user_query: str, max_steps: int = 5) -> str:
    """
    运行ReAct智能体，完整执行思考-行动-观测循环
    :param user_query: 用户问题
    :param max_steps: 最大循环次数，防止死循环
    :return: 最终答案
    """
    # 初始化对话历史，把用户初始问题放进去
    history = f"用户问题：{user_query}\n\n"
    step = 0

    print(f"===== 问题：{user_query} =====")

    while step < max_steps:
        step += 1
        print(f"\n--- 第 {step} 步思考中 ---")

        # 1. 调用大模型，让它思考并决定下一步行动
        llm_response = chat_llm(history, system_prompt=REACT_SYSTEM_PROMPT)
        print(llm_response)

        # 2. 解析模型输出
        action_name, action_input, is_final = parse_action(llm_response)

        # 3. 如果给出最终答案，结束循环
        if is_final:
            print("\n===== 最终答案 =====")
            print(action_input)
            return action_input

        # 4. 校验工具是否存在
        if action_name not in TOOLS:
            observation = f"错误：不存在工具「{action_name}」，可用工具：{list(TOOLS.keys())}"
            print(f"[观测] {observation}")
            # 把错误观测加回历史，让模型修正
            history += llm_response + f"\nObservation: {observation}\n\n"
            continue

        # 5. 执行工具，拿到观测结果
        print(f"\n[执行工具] {action_name}，参数：{action_input}")
        tool_func = TOOLS[action_name]
        observation = tool_func(action_input)
        print(f"[观测结果] {observation}")

        # 6. 把本轮思考、行动、观测都追加到历史里，进入下一轮
        history += llm_response + f"\nObservation: {observation}\n\n"

    # 超过最大步数，强制结束
    final_answer = "已达到最大思考步数，未能完成任务。"
    print("\n===== 运行结束（达到最大步数） =====")
    return final_answer


# ===================== 6. 运行测试 =====================
if __name__ == "__main__":
    # 测试1：需要调用计算器的问题
    run_react_agent("128乘以365等于多少")

    print("\n" + "="*60 + "\n")

    # 测试2：需要查论文知识库的问题
    run_react_agent("SASRec用了什么优化器")

    print("\n" + "="*60 + "\n")


    # 测试3：常识问题，模型自身知道，直接回答，不调用工具
    run_react_agent("水的化学式是什么")
