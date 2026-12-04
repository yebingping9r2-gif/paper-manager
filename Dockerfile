# ============================================================
# paper-manager 应用镜像
# 构建：docker build -t paper-manager:v1 .
# 运行：docker run --rm -p 8000:8000 --env-file .env paper-manager:v1
# ============================================================

# ① 基础镜像：slim 版 Debian，比完整版小约 700MB
FROM python:3.11-slim

# Python 容器三件套：
#   PYTHONDONTWRITEBYTECODE —— 不生成 .pyc，镜像更干净
#   PYTHONUNBUFFERED        —— 日志不缓冲，docker logs 能实时看到
#   PIP_NO_CACHE_DIR        —— 不保留 pip 下载缓存，省几百 MB
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# 模型缓存目录（配合 compose 里的 hf_cache 卷，模型只下一次）
# HF_ENDPOINT 指国内镜像站，避免 build/运行阶段连不上 huggingface.co
ENV HF_HOME=/app/.cache/huggingface \
    HF_ENDPOINT=https://hf-mirror.com

WORKDIR /app

# ② 系统依赖
#   libgomp1 —— faiss 运行必需，缺了会报 ImportError: libgomp.so.1
#   curl     —— 给健康检查用
# 装完立刻删 apt 缓存，这是官方推荐做法，能省 50MB 左右
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ③ Python 依赖
# 关键：先装 CPU 版 torch（约 200MB），否则 pip 会默认拉 CUDA 版（约 2.5GB）
# 装完之后再装 requirements，pip 发现 torch 已满足 >=2.1.0 会直接跳过
RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu

# 单独拷贝依赖清单，业务代码改动时复用依赖安装层
COPY requirements.txt .
RUN pip install -r requirements.txt \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple

# ④ 业务代码（放最后，改代码只重跑这一层）
COPY . .

EXPOSE 8000

# 生产模式不加 --reload；0.0.0.0 必须写，否则容器外访问不到
CMD ["uvicorn", "api_main:app", "--host", "0.0.0.0", "--port", "8000"]
