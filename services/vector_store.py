# services/vector_store.py
import os
import json
import faiss
import numpy as np
from config.logger import logger
from services.embedding_service import encode_texts, encode_text
from utils.exceptions import PaperManagerError
from utils.bm25_retriever import BM25Retriever

# 向量索引存储根目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VECTOR_INDEX_DIR = os.path.join(BASE_DIR, "vector_indexes")
os.makedirs(VECTOR_INDEX_DIR, exist_ok=True)

class PaperVectorStore:
    """单篇论文的向量索引管理器"""

    def __init__(self, paper_id: int):
        self.paper_id = paper_id
        self.index_path = os.path.join(VECTOR_INDEX_DIR, f"paper_{paper_id}.index")
        self.docs_path = os.path.join(VECTOR_INDEX_DIR, f"paper_{paper_id}_docs.json")
        self.index = None
        self.chunks = []  # 存储对应原文文本块

    def build_index(self, text_chunks: list[str]):
        """根据文本块构建FAISS索引并保存到本地"""
        if not text_chunks:
            raise PaperManagerError("文本块为空，无法构建索引")

        logger.info(f"开始构建论文{self.paper_id}的向量索引，共{len(text_chunks)}个文本块")

        # 1. 批量生成向量
        vectors = encode_texts(text_chunks)
        vectors_np = np.array(vectors, dtype=np.float32)
        dim = vectors_np.shape[1]

        # 2. 初始化FAISS索引（内积相似度，对应归一化向量的余弦相似度）
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(vectors_np)

        # 3. 保存索引和对应原文
        faiss.write_index(self.index, self.index_path)
        with open(self.docs_path, "w", encoding="utf-8") as f:
            json.dump(text_chunks, f, ensure_ascii=False, indent=2)

        self.chunks = text_chunks
        logger.info(f"论文{self.paper_id}索引构建完成，维度{dim}，共{self.index.ntotal}条")

    def load_index(self):
        """加载本地已有的索引文件"""
        if not os.path.exists(self.index_path) or not os.path.exists(self.docs_path):
            raise PaperManagerError("该论文尚未构建向量索引")

        try:
            self.index = faiss.read_index(self.index_path)
            with open(self.docs_path, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            logger.info(f"加载论文{self.paper_id}索引成功，共{len(self.chunks)}个文本块")
        except Exception as e:
            logger.error(f"加载索引失败: {str(e)}")
            raise PaperManagerError(f"加载向量索引失败: {str(e)}")

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """根据查询文本召回最相关的Top-K个文本片段"""
        if self.index is None:
            self.load_index()

        # 1. 查询文本转向量
        query_vector = encode_text(query)
        query_np = np.array([query_vector], dtype=np.float32)

        # 2. FAISS 检索
        scores, indices = self.index.search(query_np, top_k)

        # 3. 组装返回结果
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.chunks):
                results.append({
                    "chunk": self.chunks[idx],
                    "similarity": round(float(score), 4)
                })

        logger.info(f"检索完成，召回{len(results)}条结果")
        return results

        
    def _min_max_normalize(self, scores: list[float]) -> list[float]:
        """
        最小-最大归一化：把分数缩放到 [0,1] 区间
        解决两路分数量级不一致、无法直接加权的问题
        """
        if not scores:
            return []
        min_s, max_s = min(scores), max(scores)
        if max_s - min_s < 1e-6:
            return [1.0] * len(scores)
        return [(s - min_s) / (max_s - min_s) for s in scores]

    def hybrid_search(self, query: str, top_k: int = 3, dense_weight: float = 0.6, sparse_weight: float = 0.4) -> list[dict]:
        """
        混合检索：向量语义检索 + BM25关键词检索，加权融合后重排
        :param dense_weight: 向量检索权重，默认0.6，语义匹配更重要
        :param sparse_weight: 关键词检索权重，默认0.4
        """
        if self.index is None:
            self.load_index()

        # ========== 第一路：密集向量检索 ==========
        query_vector = encode_text(query)
        query_np = np.array([query_vector], dtype=np.float32)
        dense_scores, dense_indices = self.index.search(query_np, len(self.chunks))  # 先召回全部，再融合
        dense_score_map = {int(idx): float(score) for score, idx in zip(dense_scores[0], dense_indices[0]) if idx >= 0}

        # ========== 第二路：稀疏BM25检索 ==========
        bm25 = BM25Retriever(self.chunks)
        bm25_results = bm25.search(query, top_k=len(self.chunks))
        bm25_score_map = {item["index"]: item["bm25_score"] for item in bm25_results}

        # ========== 两路分数归一化 + 加权融合 ==========
        all_indices = set(dense_score_map.keys()) | set(bm25_score_map.keys())
        final_scores = {}

        # 先分别归一化
        dense_norm = self._min_max_normalize(list(dense_score_map.values()))
        dense_norm_map = {idx: s for idx, s in zip(dense_score_map.keys(), dense_norm)}
        bm25_norm = self._min_max_normalize(list(bm25_score_map.values()))
        bm25_norm_map = {idx: s for idx, s in zip(bm25_score_map.keys(), bm25_norm)}

        # 加权求和
        for idx in all_indices:
            d_score = dense_norm_map.get(idx, 0.0)
            b_score = bm25_norm_map.get(idx, 0.0)
            final_scores[idx] = d_score * dense_weight + b_score * sparse_weight

        # 按最终分数降序重排，取Top-K
        sorted_indices = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results = []
        for idx, score in sorted_indices:
            results.append({
                "chunk": self.chunks[idx],
                "similarity": round(score, 4),
                "dense_score": round(dense_score_map.get(idx, 0), 4),
                "bm25_score": round(bm25_score_map.get(idx, 0), 4)
            })

        logger.info(f"混合检索完成，召回{len(results)}条结果")
        return results
