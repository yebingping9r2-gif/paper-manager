from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import AIMessage

# 复用项目现有能力
from services.vector_store import PaperVectorStore
from llm.client import chat_with_llm


# 1. 定义全局状态
class PaperState(TypedDict):
    messages: Annotated[list, add_messages]  # 对话历史，自动追加
    paper_id: int
    query: str
    search_result: str
    final_answer: str


# 2. 节点1：混合检索节点
def search_node(state: PaperState) -> dict:
    """调用论文混合检索，获取原文片段"""
    store = PaperVectorStore(state["paper_id"])
    results = store.hybrid_search(state["query"], top_k=3)

    # 格式化为易读文本
    parts = [f"[{i}] {item['chunk']}" for i, item in enumerate(results, 1)]
    search_text = "\n\n".join(parts)

    return {
        "search_result": search_text,
        "messages": [AIMessage(content="已完成论文检索，正在整理答案...")]
    }


# 3. 节点2：答案生成节点
def answer_node(state: PaperState) -> dict:
    """基于检索结果生成最终答案"""
    prompt = f"""请基于以下论文片段回答用户问题。
用户问题：{state['query']}
论文片段：
{state['search_result']}
要求：只基于给出的片段回答，不要编造论文中不存在的信息。
"""
    answer = chat_with_llm(prompt, system_prompt="你是严谨的论文科研助手。")
    return {
        "final_answer": answer,
        "messages": [AIMessage(content=answer)]
    }


# 4. 构建并编译图
def build_paper_graph():
    workflow = StateGraph(PaperState)

    # 注册节点
    workflow.add_node("search", search_node)
    workflow.add_node("answer", answer_node)

    # 定义线性流转路径
    workflow.add_edge(START, "search")
    workflow.add_edge("search", "answer")
    workflow.add_edge("answer", END)

    # 编译为可运行对象
    return workflow.compile()


# 5. 运行测试
if __name__ == "__main__":
    app = build_paper_graph()

    # 初始状态输入
    initial_state = {
        "paper_id": 15,
        "query": "SASRec用了什么损失函数",
        "messages": []
    }

    # 执行并输出结果
    result = app.invoke(initial_state)
    print("=== 最终答案 ===")
    print(result["final_answer"])
