import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.vector_store import PaperVectorStore

if __name__ == "__main__":
    paper_id = 15
    store = PaperVectorStore(paper_id)
    store.load_index()

    # 输出到文件，每个块带序号
    output_path = os.path.join(os.path.dirname(__file__), f"paper_{paper_id}_chunks.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        for idx, chunk in enumerate(store.chunks):
            f.write(f"===== 第 {idx} 块 =====\n")
            f.write(chunk + "\n\n")

    print(f"已导出 {len(store.chunks)} 个文本块到: {output_path}")
