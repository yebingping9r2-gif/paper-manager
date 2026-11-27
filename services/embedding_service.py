# services/embedding_service.py
import torch
from sentence_transformers import SentenceTransformer
from config.logger import logger
from utils.exceptions import PaperManagerError

# 全局单例模型，避免重复加载
_embedding_model = None
MODEL_NAME = "BAAI/bge-small-zh-v1.5"

def get_embedding_model() -> SentenceTransformer:
    """获取嵌入模型单例，自动选择GPU/CPU"""
    global _embedding_model
    if _embedding_model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"加载Embedding模型: {MODEL_NAME}，设备: {device}")
        _embedding_model = SentenceTransformer(MODEL_NAME, device=device)
    return _embedding_model

def encode_text(text: str) -> list[float]:
    """生成单条文本的向量"""
    try:
        model = get_embedding_model()
        vector = model.encode(text, normalize_embeddings=True)
        return vector.tolist()
    except Exception as e:
        logger.error(f"文本向量化失败: {str(e)}")
        raise PaperManagerError(f"文本向量化失败: {str(e)}")

def encode_texts(texts: list[str]) -> list[list[float]]:
    """批量生成文本向量"""
    try:
        model = get_embedding_model()
        vectors = model.encode(texts, normalize_embeddings=True, batch_size=32)
        return vectors.tolist()
    except Exception as e:
        logger.error(f"批量向量化失败: {str(e)}")
        raise PaperManagerError(f"批量向量化失败: {str(e)}")
