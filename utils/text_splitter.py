# utils/text_splitter.py
from config.logger import logger

def split_text_with_overlap(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150
) -> list[str]:
    """
    固定长度带重叠的文本分块（加固版）
    :param text: 完整长文本
    :param chunk_size: 单块最大字符数，必须大于0
    :param chunk_overlap: 相邻块重叠字符数，必须 >=0 且小于 chunk_size
    :return: 切分后的文本块列表
    """
    # 1. 空文本直接返回
    if not text or len(text.strip()) == 0:
        logger.warning("待切分文本为空")
        return []

    # 2. 参数合法性校验
    if chunk_size <= 0:
        logger.error(f"chunk_size 必须大于0，当前值: {chunk_size}")
        return []
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        logger.warning(f"重叠长度非法，已重置为0，当前值: {chunk_overlap}")
        chunk_overlap = 0

    # 3. 基础清洗
    text = text.replace("\r\n", "\n")
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    total_len = len(text)

    # 4. 文本比块还小，直接返回
    if total_len <= chunk_size:
        logger.info(f"文本长度{total_len}小于块大小，无需切分")
        return [text.strip()]

    chunks = []
    start = 0
    step = chunk_size - chunk_overlap  # 每次实际前进的步长
    max_chunks = 10000  # 安全兜底：最多10000块，防止极端情况死循环

    while start < total_len and len(chunks) < max_chunks:
        end = start + chunk_size
        if end > total_len:
            end = total_len

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # 前进一个步长
        start += step

        # 最后一块到达末尾就退出
        if end >= total_len:
            break

    logger.info(f"文本切分完成，共{len(chunks)}块，块大小{chunk_size}，重叠{chunk_overlap}")
    return chunks
