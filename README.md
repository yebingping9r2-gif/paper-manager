# Paper-Manager 论文智能管理与 RAG 问答系统

## 项目介绍
基于 FastAPI 从零搭建的轻量级论文知识库 RAG 系统，支持 PDF 论文上传解析、文本分块、向量索引构建、混合检索、智能问答全链路能力。系统严格遵循分层架构设计，通过「向量语义检索 + BM25 关键词检索」双路融合提升召回准确率，约束大模型仅基于文档内容回答，有效降低幻觉，可作为学术论文精读辅助工具。

## 技术栈
| 模块 | 技术选型 |
|---|---|
| Web 框架 | FastAPI |
| 关系型数据库 | PostgreSQL |
| 向量检索引擎 | FAISS |
| 关键词检索 | BM25 + Jieba |
| 嵌入模型 | BAAI/bge-small-zh-v1.5 |
| 大模型对接 | 兼容 OpenAI 接口规范的大模型服务 |
| PDF 解析 | pdfplumber |
| 工程规范 | 分层架构、统一异常处理、日志记录、敏感配置隔离 |

## 核心功能
### 1. 论文管理
- PDF 论文上传、元数据持久化存储
- PDF 自动解析提取纯文本，支持多页文档
- 论文列表查询、单篇详情查询

### 2. 检索能力
- **密集向量检索**：基于 BGE 语义嵌入模型，支持自然语言语义匹配
- **稀疏关键词检索**：基于 BM25 算法，精确匹配专业术语与专有名词
- **混合检索**：双路结果归一化 + 加权融合重排，兼顾语义理解与关键词精准度
- **查询重构**：自动优化用户提问表述，适配学术论文术语体系，提升召回准确率

### 3. RAG 智能问答
- 基于单篇论文内容的精准问答，严格约束信息来源
- 结构化格式化输出：核心总结 + 分点结论 + 引用片段序号
- 引用溯源：回答附带对应原文片段，支持结论可追溯
- 幻觉抑制：文档无相关信息时主动说明，禁止编造内容

## 项目架构
```
paper-manager/
├── config/             # 配置层：数据库、大模型、日志、全局配置
├── dao/                # 数据访问层：数据库连接、通用SQL执行、论文数据操作
├── llm/                # 大模型对接层：API调用、请求封装、异常处理
├── routers/            # 路由层：HTTP接口定义、参数校验、响应封装
├── schemas/            # 数据模型层：请求/响应结构体定义
├── services/           # 业务服务层：向量嵌入、向量索引管理、RAG问答逻辑
├── utils/              # 工具层：PDF解析、文本分块、BM25检索、查询改写
├── logs/               # 运行日志目录
├── uploads/            # 上传论文文件存储目录
├── vector_indexes/     # FAISS向量索引与原文映射存储目录
├── api_main.py         # 项目入口，FastAPI应用初始化
├── requirements.txt    # 项目依赖清单
└── README.md
```

## 快速开始
### 环境要求
- Python 3.9+
- PostgreSQL 14+
- （可选）NVIDIA GPU，支持 CUDA 加速向量计算

### 部署步骤
1.  克隆仓库
    ```bash
    git clone https://github.com/你的GitHub用户名/paper-manager.git
    cd paper-manager
    ```

2.  安装依赖
    ```bash
    pip install -r requirements.txt
    ```

3.  配置文件
    - 复制 `config/db_config.py.example` 为 `config/db_config.py`，填写本地 PostgreSQL 连接信息
    - 复制 `config/llm_config.py.example` 为 `config/llm_config.py`，填写大模型 API 地址与密钥

4.  初始化数据库
    执行建表 SQL，创建论文信息表。

5.  启动服务
    ```bash
    python -m uvicorn api_main:app --reload
    ```

6.  访问接口文档
    打开浏览器访问：[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

## 核心接口说明
| 接口 | 方法 | 说明 |
|---|---|---|
| `/papers/upload` | POST | 上传 PDF 论文，保存文件并写入元数据 |
| `/papers/{paper_id}/build-index` | POST | 解析论文文本，构建向量与 BM25 检索索引 |
| `/papers/{paper_id}/search` | GET | 语义检索，返回相关原文片段与相似度 |
| `/papers/{paper_id}/qa` | GET | RAG 智能问答，返回结构化回答与引用来源 |
| `/papers` | GET | 查询论文列表 |
| `/papers/{paper_id}` | GET | 查询单篇论文详情 |

## 使用流程
1.  调用上传接口，传入 PDF 论文文件
2.  调用构建索引接口，完成文本提取、分块、向量化
3.  调用问答接口，输入问题，获取基于文档的精准回答
4.  可通过 `use_hybrid`、`use_rewrite` 参数开关不同优化策略，对比效果

## 后续优化方向
- [ ] 语义分块替代固定长度分块，提升段落语义完整性
- [ ] 引入 Reranker 重排序模型，进一步提升检索精准度
- [ ] 支持多论文全局知识库检索，跨文档对比分析
- [ ] 接入 Agent 能力，支持文献综述生成、多论文对比等复杂任务
- [ ] 补充 RAG 效果评估体系，量化召回率与幻觉率