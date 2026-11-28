import jieba
from rank_bm25 import BM25Okapi
from config.logger import logger

class BM25Retriever:
    """BM25关键词检索器，实现稀疏向量的精确匹配能力"""

    def __init__(self, text_chunks: list[str]):
        """
        构建BM25索引
        :param text_chunks: 原文文本块列表
        """
        self.chunks = text_chunks
        # 对每个文本块做中文分词，得到分词后的二维列表
        tokenized_corpus = [self._tokenize(text) for text in text_chunks]
        # 初始化BM25索引
        self.bm25 = BM25Okapi(tokenized_corpus)
        logger.info(f"BM25索引构建完成，共{len(text_chunks)}个文本块")

    def _tokenize(self, text: str) -> list[str]:
        """中文分词，过滤空白字符"""
        words = jieba.lcut(text)
        return [w.strip() for w in words if w.strip()]

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """
        关键词检索，返回相关片段和BM25分数
        :param query: 查询问题
        :param top_k: 返回数量
        :return: 包含chunk和score的列表
        """
        query_tokens = self._tokenize(query)
        # 计算所有文档的BM25分数
        scores = self.bm25.get_scores(query_tokens)
        # 按分数降序排序，取前top_k
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for idx in top_indices:
            results.append({
                "chunk": self.chunks[idx],
                "bm25_score": float(scores[idx]),
                "index": idx  # 记录原始位置，用于和向量检索结果对齐
            })
        return results
