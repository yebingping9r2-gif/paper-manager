import json
from config.logger import logger
from services.vector_store import PaperVectorStore
from llm.client import chat_with_llm
from utils.exceptions import PaperManagerError
from utils.query_rewriter import rewrite_query

# ========== 格式化RAG系统提示词 ==========
# 强制规定输出JSON结构，包含总结、分点结论、引用序号
RAG_SYSTEM_PROMPT = """你是专业的论文科研助手，请严格根据下面提供的参考文档内容回答用户的问题。

回答规则：
1. 只使用参考文档中出现的信息，禁止编造文档里没有的内容
2. 如果参考文档里没有相关答案，summary字段说明「根据现有文档无法回答该问题」，points为空数组
3. 专业术语保留原文，表述简洁准确，逻辑清晰
4. 每个分点结论末尾标注对应参考片段的序号，格式如 [1]

输出要求：
- 必须严格返回标准JSON格式，不要输出任何额外的解释、说明、markdown标记
- JSON包含三个字段：summary、points、references
  - summary：字符串，一句话总结核心答案
  - points：字符串数组，分点列出关键结论，每个点带引用序号
  - references：整数数组，回答用到的参考片段序号列表

参考文档：
{context}
"""

def build_context(chunks: list[dict]) -> str:
    """把召回的文本片段组装成带序号的上下文"""
    context_parts = []
    for idx, item in enumerate(chunks, 1):
        context_parts.append(f"[{idx}] {item['chunk']}")
    return "\n\n".join(context_parts)

def rag_answer(
    paper_id: int, 
    query: str, 
    top_k: int = 3, 
    use_hybrid: bool = True,
    use_rewrite: bool = True
) -> dict:
    """
    完整RAG问答流程
    :param use_rewrite: 是否开启查询改写优化，默认开启
    """
    try:
        # ========== 新增：查询改写步骤 ==========
        final_query = query
        if use_rewrite:
            final_query = rewrite_query(query)

        vector_store = PaperVectorStore(paper_id)
        if use_hybrid:
            search_results = vector_store.hybrid_search(final_query, top_k=top_k)
        else:
            search_results = vector_store.search(final_query, top_k=top_k)

        # 2. 组装上下文
        context = build_context(search_results)
        system_prompt = RAG_SYSTEM_PROMPT.format(context=context)

        # 3. 调用大模型生成
        raw_answer = chat_with_llm(final_query, system_prompt=system_prompt)

        # 4. 解析JSON格式，失败则降级为纯文本
        try:
            # 清理可能的markdown代码块标记
            clean_text = raw_answer.strip()
            if clean_text.startswith("```json"):
                clean_text = clean_text.replace("```json", "", 1).replace("```", "").strip()
            parsed = json.loads(clean_text)
            answer_data = {
                "summary": parsed.get("summary", raw_answer),
                "points": parsed.get("points", []),
                "references": parsed.get("references", []),
                "sources": search_results
            }
        except json.JSONDecodeError:
            # 解析失败降级：把原始回答作为summary，不影响可用性
            logger.warning("大模型输出格式解析失败，降级为纯文本")
            answer_data = {
                "summary": raw_answer,
                "points": [],
                "references": [],
                "sources": search_results
            }

        logger.info(f"RAG问答完成，论文ID:{paper_id}，问题:{query}")
        return answer_data

    except Exception as e:
        logger.error(f"RAG问答失败: {str(e)}")
        raise PaperManagerError(f"问答失败: {str(e)}")
