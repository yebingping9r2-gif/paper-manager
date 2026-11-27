# services/vector_store.py
import os
import json
import faiss
import numpy as np
from config.logger import logger
from services.embedding_service import encode_texts, encode_text
from utils.exceptions import PaperManagerError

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
            if idx < len(self.chunks):
                results.append({
                    "chunk": self.chunks[idx],
                    "similarity": round(float(score), 4)
                })

        logger.info(f"检索完成，召回{len(results)}条结果")
        return results
