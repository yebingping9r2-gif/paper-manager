import os
import sys
import json
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.vector_store import PaperVectorStore


def calc_recall_at_k(retrieved_indices: list[int], relevant_indices: list[int], k: int = 3) -> float:
    """计算 Recall@K：前K个结果中命中的正确片段数 / 总正确片段数"""
    if not relevant_indices:
        return 0.0
    top_k = set(retrieved_indices[:k])
    hit = len(top_k & set(relevant_indices))
    return hit / len(relevant_indices)


def calc_mrr(retrieved_indices: list[int], relevant_indices: list[int]) -> float:
    """计算 MRR（平均倒数排名）：第一个正确结果的排名的倒数"""
    relevant_set = set(relevant_indices)
    for rank, idx in enumerate(retrieved_indices, start=1):
        if idx in relevant_set:
            return 1.0 / rank
    return 0.0


def get_chunk_index(chunk_text: str, all_chunks: list[str]) -> int:
    """根据文本内容匹配原始索引位置"""
    try:
        return all_chunks.index(chunk_text)
    except ValueError:
        return -1


def evaluate_retrieval(store: PaperVectorStore, eval_set: list[dict], use_hybrid: bool, top_k: int = 3) -> dict:
    """执行单种检索方式的评测"""
    total_recall = 0.0
    total_mrr = 0.0
    count = len(eval_set)

    for item in eval_set:
        query = item["query"]
        relevant = item["relevant_indices"]

        # 执行检索
        if use_hybrid:
            results = store.hybrid_search(query, top_k=top_k)
        else:
            results = store.search(query, top_k=top_k)

        # 提取召回的索引
        retrieved_indices = [
            get_chunk_index(res["chunk"], store.chunks)
            for res in results
        ]
        # 过滤掉没匹配到的
        retrieved_indices = [i for i in retrieved_indices if i >= 0]

        # 计算指标
        recall = calc_recall_at_k(retrieved_indices, relevant, top_k)
        mrr = calc_mrr(retrieved_indices, relevant)

        total_recall += recall
        total_mrr += mrr

    # 求平均值
    avg_recall = round(total_recall / count, 4)
    avg_mrr = round(total_mrr / count, 4)

    return {
        "query_count": count,
        f"recall@{top_k}": avg_recall,
        "mrr": avg_mrr
    }


if __name__ == "__main__":
    paper_id = 15
    top_k = 3

    # 加载评测集
    eval_path = os.path.join(os.path.dirname(__file__), "retrieval_eval_set.json")
    with open(eval_path, "r", encoding="utf-8") as f:
        eval_set = json.load(f)

    # 加载向量索引
    store = PaperVectorStore(paper_id)
    store.load_index()

    print("=" * 50)
    print(f"检索评测开始，共 {len(eval_set)} 条问题，Top-K = {top_k}")
    print("=" * 50)

    # 1. 纯向量检索
    print("\n【纯向量检索（Dense）】")
    dense_result = evaluate_retrieval(store, eval_set, use_hybrid=False, top_k=top_k)
    print(f"Recall@{top_k}: {dense_result[f'recall@{top_k}']}")
    print(f"MRR:        {dense_result['mrr']}")

    # 2. 混合检索
    print("\n【混合检索（Dense + BM25）】")
    hybrid_result = evaluate_retrieval(store, eval_set, use_hybrid=True, top_k=top_k)
    print(f"Recall@{top_k}: {hybrid_result[f'recall@{top_k}']}")
    print(f"MRR:        {hybrid_result['mrr']}")

    # 3. 提升幅度
    print("\n" + "=" * 50)
    print("优化效果对比")
    print("=" * 50)
    recall_gain = round((hybrid_result[f'recall@{top_k}'] - dense_result[f'recall@{top_k}']) / dense_result[f'recall@{top_k}'] * 100, 2)
    mrr_gain = round((hybrid_result['mrr'] - dense_result['mrr']) / dense_result['mrr'] * 100, 2)
    print(f"Recall@{top_k} 提升: {recall_gain}%")
    print(f"MRR 提升:        {mrr_gain}%")

    # 保存结果到文件
    result = {
        "paper_id": paper_id,
        "top_k": top_k,
        "query_count": len(eval_set),
        "dense_retrieval": dense_result,
        "hybrid_retrieval": hybrid_result,
        "improvement": {
            "recall_gain_percent": recall_gain,
            "mrr_gain_percent": mrr_gain
        }
    }
    output_path = os.path.join(os.path.dirname(__file__), "retrieval_eval_result.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n评测结果已保存到: {output_path}")
