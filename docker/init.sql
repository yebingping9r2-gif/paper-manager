-- ============================================================
-- PostgreSQL 首次启动时自动执行（放在 /docker-entrypoint-initdb.d/ 下）
-- 注意：只有当数据卷为空时才会执行，想重跑需先 docker compose down -v
-- ============================================================

CREATE TABLE IF NOT EXISTS papers (
    id           SERIAL PRIMARY KEY,
    title        TEXT NOT NULL,
    author       TEXT,
    publish_year INTEGER,
    abstract     TEXT,
    file_name    TEXT,
    file_path    TEXT,
    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 列表页按 id 倒序，加索引
CREATE INDEX IF NOT EXISTS idx_papers_id_desc ON papers (id DESC);

-- 标题关键词搜索用（LIKE '%xx%' 用不上普通索引，这里只做基础优化占位）
CREATE INDEX IF NOT EXISTS idx_papers_title ON papers (title);