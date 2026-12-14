# routers/paper.py
from fastapi import APIRouter, Depends, UploadFile, File, Form
import os
import uuid
from config.db_config import UPLOAD_DIR
from config.logger import logger
from dao.db import get_db
from dao.paper_dao import (
    add_paper,
    add_paper_with_file,
    get_paper_by_id,
    list_papers,
    update_paper,
    delete_paper,
)
from schemas.paper import PaperCreate, PaperUpdate, PaperSummary
from utils.response import success_response, error_response
from services.vector_store import PaperVectorStore
from utils.pdf_parser import extract_text_from_pdf
from utils.text_splitter import split_text_with_overlap
from services.rag_service import rag_answer
from utils.query_rewriter import rewrite_query
from services.agent_service import PaperAgent
# 创建路由实例
# prefix: 给该模块所有接口统一加前缀，不用每个都写 /papers
# tags:  Swagger 文档里的分组名称
router = APIRouter(
    prefix="/papers",
    tags=["论文管理"]
)

# 1. 查询论文列表（支持关键词搜索）
@router.get("", summary="查询论文列表")
def get_paper_list(keyword: str | None = None, conn = Depends(get_db)):
    papers = list_papers(conn,keyword)
    return success_response(data=papers, message="查询成功")
    #return {"code": 200, "message": "查询成功", "data": papers}

@router.get("/{paper_id}/summary", summary="查询论文摘要")
def get_paper_summary(paper_id: int, conn=Depends(get_db)):
    paper = get_paper_by_id(conn, paper_id)
    abstract_preview = (paper["abstract"] or "")[:100]
    summary = PaperSummary(
    title=paper["title"],
    author=paper["author"],
    publish_year=paper["publish_year"],
    abstract=abstract_preview
    )
    return success_response(data=summary, message="查询成功")

# 2. 根据ID查询单篇论文
@router.get("/{paper_id}", summary="根据ID查询论文")
def get_paper(paper_id: int, conn = Depends(get_db)):
    paper = get_paper_by_id(conn,paper_id)
    return success_response(data=paper, message="查询成功")

# 3. 新增论文
@router.post("", summary="新增论文")
def create_paper(paper: PaperCreate, conn = Depends(get_db)):
    paper_id = add_paper(
        conn,
        title=paper.title,
        author=paper.author,
        publish_year=paper.publish_year,
        abstract=paper.abstract
    )
    return success_response(data={"id": paper_id}, message="新增成功")

# 4. 更新论文
@router.put("/{paper_id}", summary="更新论文")
def modify_paper(paper_id: int, paper: PaperUpdate, conn = Depends(get_db)):
    update_paper(
        conn,
        paper_id=paper_id,
        title=paper.title,
        author=paper.author,
        publish_year=paper.publish_year,
        abstract=paper.abstract
    )
    return success_response(message="更新成功")

# 5. 删除论文
@router.delete("/{paper_id}", summary="删除论文")
def remove_paper(paper_id: int, conn = Depends(get_db)):
    delete_paper(conn,paper_id)
    return success_response(message="删除成功")

# 6. 上传PDF论文
@router.post("/upload", summary="上传PDF论文")
def upload_paper(
    file: UploadFile = File(..., description="PDF论文文件"),
    title: str = Form(None, description="论文标题，不传则用文件名"),
    conn = Depends(get_db)
):
    # 1. 校验文件格式，只允许PDF
    if not file.filename.lower().endswith(".pdf"):
        return error_response(message="只支持上传PDF文件", code=400)

    # 2. 生成唯一文件名，防止重名覆盖
    file_ext = os.path.splitext(file.filename)[1]
    unique_name = f"{uuid.uuid4().hex}{file_ext}"
    save_path = os.path.join(UPLOAD_DIR, unique_name)

    # 3. 保存文件到本地
    try:
        with open(save_path, "wb") as f:
            f.write(file.file.read())
    except Exception as e:
        logger.error(f"文件保存失败: {str(e)}")
        return error_response(message="文件保存失败", code=500)

    # 4. 标题默认用文件名
    final_title = title if title else os.path.splitext(file.filename)[0]

    # 5. 写入数据库
    paper_id = add_paper_with_file(
        conn,
        title=final_title,
        file_name=file.filename,
        file_path=save_path
    )

    return success_response(
        data={"id": paper_id, "title": final_title, "file_name": file.filename},
        message="上传成功"
    )


@router.post("/{paper_id}/build-index", summary="为论文构建向量索引")
def build_paper_index(paper_id: int, conn = Depends(get_db)):
    # 1. 校验论文是否存在
    paper = get_paper_by_id(conn, paper_id)
    if not paper or not paper.get("file_path"):
        return error_response(code=404, message="论文不存在或未上传PDF")

    try:
        # 2. 提取文本 + 切分
        full_text = extract_text_from_pdf(paper["file_path"])
        chunks = split_text_with_overlap(full_text)

        # 3. 构建向量索引
        vector_store = PaperVectorStore(paper_id)
        vector_store.build_index(chunks)

        return success_response(
            data={"paper_id": paper_id, "chunk_count": len(chunks)},
            message="向量索引构建成功"
        )
    except Exception as e:
        return error_response(message=f"构建失败: {str(e)}", code=500)



@router.get("/{paper_id}/search", summary="语义检索论文相关片段")
def search_paper(
    paper_id: int,
    query: str,
    top_k: int = 3,
    conn = Depends(get_db)
):
    paper = get_paper_by_id(conn, paper_id)
    if not paper:
        return error_response(code=404, message="论文不存在")

    try:
        vector_store = PaperVectorStore(paper_id)
        results = vector_store.search(query, top_k=top_k)
        return success_response(
            data={"paper_id": paper_id, "query": query, "results": results},
            message="检索成功"
        )
    except Exception as e:
        return error_response(message=f"检索失败: {str(e)}", code=500)

    #基于论文的RAG智能问答
@router.get("/{paper_id}/qa", summary="基于论文的RAG智能问答（混合检索+结构化输出）")
def paper_qa(
    paper_id: int,
    query: str,
    top_k: int = 3,
    use_hybrid: bool = True,
    use_rewrite: bool = True,
    conn = Depends(get_db)
):
    """
    智能问答接口
    - use_hybrid: 是否开启混合检索（向量+关键词），默认开启
    - use_rewrite: 是否开启查询改写优化，默认开启
    """
    # 校验论文是否存在
    paper = get_paper_by_id(conn, paper_id)
    if not paper:
        return error_response(code=404, message="论文不存在")

    try:
        result = rag_answer(paper_id, query, top_k=top_k, use_hybrid=use_hybrid, use_rewrite=use_rewrite)
        return success_response(
            data={
                "paper_id": paper_id,
                "query": query,
                "summary": result["summary"],
                "points": result["points"],
                "references": result["references"],
                "sources": result["sources"]
            },
            message="问答完成"
        )
    except Exception as e:
        logger.error(f"问答接口异常: {str(e)}")
        return error_response(message=f"问答失败: {str(e)}", code=500)



# Agent 智能问答
@router.get("/{paper_id}/agent-qa", summary="论文智能Agent问答（LangGraph版，支持多轮对话）")
def paper_agent_qa(
    paper_id: int,
    query: str,
    enable_reflection: bool = True,
    session_id: str = "default",  # 新增参数
    conn = Depends(get_db)
):
    paper = get_paper_by_id(conn, paper_id)
    if not paper:
        return error_response(code=404, message="论文不存在")
    try:
        agent = PaperAgent(paper_id)
        # 把session_id传进去
        result = agent.run(query, enable_reflection=enable_reflection, session_id=session_id)
        return success_response(data=result, message="Agent问答完成")
    except Exception as e:
        logger.error(f"Agent接口异常: {str(e)}")
        return error_response(message=f"智能助手失败: {str(e)}", code=500)
