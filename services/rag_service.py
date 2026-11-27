# services/rag_service.py
from config.logger import logger
from services.vector_store import PaperVectorStore
from llm.client import chat_with_llm  # 复用你现有的大模型调用函数
from utils.exceptions import PaperManagerError

# RAG 系统提示词模板
RAG_SYSTEM_PROMPT = """你是专业的论文科研助手，请严格根据下面提供的参考文档内容回答用户的问题。
回答规则：
1. 只使用参考文档中出现的信息，禁止编造文档里没有的内容
2. 如果参考文档里没有相关答案，直接说明「根据现有文档无法回答该问题」
3. 回答简洁准确，逻辑清晰，专业术语保留原文
4. 关键结论可以标注对应参考片段的序号

参考文档：
{context}
"""

def build_context(chunks: list[dict]) -> str:
    """把召回的文本片段组装成带序号的上下文"""
    context_parts = []
    for idx, item in enumerate(chunks, 1):
        context_parts.append(f"[{idx}] {item['chunk']}")
    return "\n\n".join(context_parts)

def rag_answer(paper_id: int, query: str, top_k: int = 3) -> dict:
    """
    完整RAG问答：检索 → 拼上下文 → 调用大模型生成答案
    :param paper_id: 论文ID
    :param query: 用户问题
    :param top_k: 召回片段数量
    :return: 包含回答和引用片段的结果
    """
    try:
        # 1. 语义召回相关片段
        vector_store = PaperVectorStore(paper_id)
        search_results = vector_store.search(query, top_k=top_k)

        if not search_results:
            return {
                "answer": "未检索到相关文档内容，无法回答该问题。",
                "sources": []
            }

        # 2. 组装上下文
        context = build_context(search_results)

        # 3. 拼接最终提示词
        system_prompt = RAG_SYSTEM_PROMPT.format(context=context)

        # 4. 调用大模型生成回答
        answer = chat_with_llm(query, system_prompt=system_prompt)

        logger.info(f"RAG问答完成，论文ID:{paper_id}，问题:{query}")
        return {
            "answer": answer,
            "sources": search_results
        }

    except Exception as e:
        logger.error(f"RAG问答失败: {str(e)}")
        raise PaperManagerError(f"问答失败: {str(e)}")
