from llm.client import chat_with_llm
from config.logger import logger

# 查询改写系统提示词
REWRITE_PROMPT = """你是专业的学术查询优化助手，请把用户的问题改写成更适合学术论文检索的精准查询。
改写规则：
1. 保留问题的核心语义，不改变原意
2. 把口语化表述替换为标准的学术专业术语
3. 补充问题隐含的关键限定词，让查询更聚焦
4. 只输出改写后的查询文本，不要任何解释、说明、前缀后缀
5. 如果原问题已经足够专业精准，直接返回原问题即可
"""

def rewrite_query(user_query: str) -> str:
    """
    改写用户问题，生成更适合检索的精准查询
    :param user_query: 用户原始问题
    :return: 改写后的优化查询
    """
    try:
        logger.info(f"开始查询改写，原始问题: {user_query}")
        # 复用现有的大模型调用能力，传入自定义系统提示词
        rewritten = chat_with_llm(user_query, system_prompt=REWRITE_PROMPT)
        rewritten = rewritten.strip()
        logger.info(f"查询改写完成: {user_query} → {rewritten}")
        return rewritten
    except Exception as e:
        # 改写失败兜底：直接使用原始问题，不影响主流程
        logger.warning(f"查询改写失败，使用原问题: {str(e)}")
        return user_query
