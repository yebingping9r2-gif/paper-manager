# config/db_config.py
import os

# ============ 数据库配置：环境变量优先，取不到则回退到本地开发默认值 ============
# 这样本地直接跑不用配任何东西；进了容器由 docker-compose 注入 DB_HOST=db 等
DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD", "123456"),
    "dbname": os.getenv("DB_NAME", "postgres"),
}

# 文件上传存储目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 项目根目录
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

# 确保目录存在
os.makedirs(UPLOAD_DIR, exist_ok=True)