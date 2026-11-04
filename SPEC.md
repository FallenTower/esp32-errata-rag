# Project Specification: 基于块级 GitOps 与混合精排的 ESP32 全系列芯片勘误表工业级容器化 RAG 系统

## 1. 项目背景与核心架构演进
面向嵌入式硬件排障场景，针对乐鑫官方 9 份中文芯片勘误表（涵盖 ESP32, ESP32-S2, ESP32-C3, ESP32-S3, ESP32-C2, ESP32-C6, ESP32-H2, ESP32-P4, ESP32-S31）构建生产级 RAG 检索问答系统。

### 针对工业落地痛点的四大核心架构设计：
1. **深度版面还原与跨页表格缝合（拒绝脆弱文本流抽取）**：
   - 弃用无版面感知的 pypdf/pdfplumber，全面采用本地 Docling（内置 DocLayNet 版面分析与 TableFormer 表格结构识别模型）将 PDF 转换为结构化 Markdown。
   - 针对芯片勘误表特有的跨页“故障-晶圆版本（ECO Revision）对应矩阵表”，内置表头自动缝合与行级自然语言展开逻辑，杜绝合并单元格与跨页断表导致的版本信息丢失。
2. **块级（Chunk-level）GitOps 增量治理**：
   - 鉴于 Git 无法对二进制 PDF 进行行级 Diff，本系统将 ETL 拆分为：原始 PDF -> Docling 解析并固化为结构化 Markdown（入 Git 仓库） -> Git Diff 与块级 SHA-256 哈希比对。
   - 当文档修订时，通过比对单个勘误条目（Parent Chunk）的 chunk_hash，仅对发生增删改的 5% 具体勘误段落执行向量重算与数据库级联 Upsert，其余 95% 未变动条目零 API 消耗、零数据库写入。
3. **两阶段混合召回 + Cross-Encoder 交叉注意力精排**：
   - 第一阶段（粗排召回）：Qdrant 芯片型号硬隔离（Metadata Filter） + 稠密向量（Dense）与稀疏检索（BM25/Sparse）双路召回 + 本地 RRF（倒数排序融合）初筛 Top-15。
   - 第二阶段（细粒度精排）：复用同一个阿里云百炼 API Key 调用 Cross-Encoder 重排模型对 Top-15 进行 Token 级交叉注意力重排截取 Top-5，精准区分 v0.1 vs v0.2 晶圆版本及十六进制寄存器位差异。
4. **轻量化容器拓扑（去冗余设计）**：
   - 移除过度设计的独立 Redis 容器，收敛为 FastAPI + PostgreSQL 16 + Qdrant 三容器架构。
   - 语义缓存直接复用 Qdrant 的独立 Collection（query_cache）配合内存 TTLCache 实现，消除多组件维护开销与网络 I/O 损耗。

---

## 2. 技术栈与基础设施配置

### 2.1 核心技术选型
- 开发语言与网关：Python, FastAPI (异步架构), Pydantic v2, httpx, openai
- 版面解析与 ETL：docling (本地解析 PDF 复杂表格与层级标题)
- 版本控制与增量同步：GitPython, hashlib (文档级与块级双层 SHA-256)
- 存储引擎（Docker Compose 3 容器编排）：
  - PostgreSQL 16：存储 Git 同步审计日志、文档元数据、父块原文及 chunk_hash
  - Qdrant：存储子块混合索引（errata_children 集合）与双重校验语义缓存（query_cache 集合）
- 云端模型 API（仅需 1 个阿里云百炼 DASHSCOPE_API_KEY，所有模型名均通过 .env 动态读取，严禁在代码中硬编码模型名）：
  - 文本生成 / 改写 / 评测裁判：通过环境变量 CHAT_MODEL 读取
  - 文本向量化：通过环境变量 EMBEDDING_MODEL 读取 (维度由 EMBEDDING_DIM 控制，默认 1024)
  - 交叉注意力重排：通过环境变量 RERANK_MODEL 读取

### 2.2 环境变量模板规范 (.env.example)
- DASHSCOPE_API_KEY = your-dashscope-api-key-here
- DASHSCOPE_BASE_URL = [https://dashscope.aliyuncs.com/compatible-mode/v1](https://dashscope.aliyuncs.com/compatible-mode/v1)
- DASHSCOPE_RERANK_URL = [https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank](https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank)
- CHAT_MODEL = qwen-plus
- EMBEDDING_MODEL = text-embedding-v3
- RERANK_MODEL = gte-rerank
- EMBEDDING_DIM = 1024
- POSTGRES_USER = rag_user
- POSTGRES_PASSWORD = rag_password
- POSTGRES_DB = esp32_rag
- POSTGRES_HOST = localhost
- POSTGRES_PORT = 5432
- QDRANT_HOST = localhost
- QDRANT_PORT = 6333
- RAW_PDF_DIR = ./data/raw_pdfs
- MD_GIT_REPO_DIR = ./data/md_git_repo

---

## 3. 块级 GitOps 增量解析与数据治理管线

### 3.1 完整 ETL 与增量同步数据流
1. PDF 离线/增量转换阶段：
   - 读取 data/raw_pdfs/*.pdf -> Docling 版面分析 + 跨页无表头表格自动缝合 -> 导出标准化 Markdown 至 Git 仓库 (data/md_git_repo/esp32-s3_errata.md) -> 执行 Git Commit 固化文本基线。
2. 块级 (Chunk-level) Diff 与增量入库阶段：
   - GitWatcher 检测 Commit 变动 -> 定位发生变更的 .md 文件。
   - 按 Markdown 二级标题 (## 勘误条目) 切分父块 (Parent Chunks) 并计算每个父块的 chunk_hash = sha256(content)。
   - 对比 PostgreSQL parent_chunks 表中该文档已存的 {parent_id: chunk_hash} 字典：
     - [Unchanged] 哈希一致：直接跳过 (0 Embedding API 消耗，0 数据库操作)。
     - [Deleted / Modified] 旧哈希失效：PG 删除旧父块 + Qdrant 按 parent_id 精确删除旧子块向量 + 清理该芯片语义缓存。
     - [Added / Modified] 新哈希入库：PG 写入新父块 + 切分子块 + 调 Embedding API + 写入 Qdrant。

### 3.2 核心数据库表设计 (PostgreSQL)
1. git_sync_logs（Git 同步审计表）：
   - id (PK), commit_hash, modified_files (JSONB), added_chunks_count, updated_chunks_count, deleted_chunks_count, synced_at
2. documents（文档注册表）：
   - doc_id (PK, 如 esp32-s3_errata), chip_model (枚举索引: ESP32, ESP32-S2, ESP32-C3, ESP32-S3, ESP32-C2, ESP32-C6, ESP32-H2, ESP32-P4, ESP32-S31), md_file_path, pdf_sha256, last_commit_hash, updated_at
3. parent_chunks（父块原文与块级指纹表）：
   - parent_id (PK, 格式: {doc_id}#{errata_id})
   - doc_id (FK 关联 documents.doc_id, ON DELETE CASCADE)
   - chip_model (字符串索引)
   - module (外设模块, 如 ADC, TWAI, RTC, USB, CPU)
   - errata_id (勘误节编号, 如 3.14 或 summary_matrix)
   - chunk_hash (当前父块文本的 SHA-256 指纹，用于增量对比)
   - content (完整 Markdown 文本：包含现象描述 + 影响晶圆版本 + 规避措施 Workaround)
   - page_num (源 PDF 物理页码)

### 3.3 跨页表格缝合与双视图重构规范 (src/ingestion/docling_parser.py)
1. 跨页断表自动合并：遍历 Docling 解析出的文档元素树，若相邻两页首尾均为表格且列数一致，自动将上一页表格的 Header（含芯片晶圆版本列 v0.0 / v0.1 / v0.2）赋予下一页表格。
2. 版本汇总矩阵行级展开：针对勘误表开篇的“勘误汇总表”，在保留原 Markdown 表格的同时，通过代码规则将每一行展开为自包含的显式文本句追加在后：
   - 格式示例：[版本矩阵索引] 芯片型号: ESP32-S3 | 模块: SAR ADC | 勘误编号: 3.10 | 故障简述: ADC 采样出现毛刺 | 晶圆版本状态: v0.0(受影响: 是), v0.1(受影响: 是), v0.2(受影响: 否/已修复)

---

## 4. 在线混合检索、Cross-Encoder 精排与生成管线

1. 实体识别与改写：提取目标 chip_model 列表 + 扩展硬件标准术语。
2. Qdrant 双重校验语义缓存 (query_cache Collection)：
   - 命中条件：vector_similarity > 0.94 且 payload.chip_model == query.chip_model，命中则直接返回。
3. 第一阶段：Metadata 硬隔离 + 双路混合召回 + 本地 RRF 初筛 (errata_children Collection)：
   - Filter: must=[FieldCondition(key="chip_model", match=MatchAny(any=target_chips))]
   - Dense 路 (EMBEDDING_MODEL) 召回 Top-20
   - Sparse 路 (BM25 精确匹配寄存器名/十六进制地址/勘误编号) 召回 Top-20
   - 本地 RRF 融合 (score = sum(1 / (60 + rank_i))) 取 Top-15 候选子块
4. 第二阶段：Cross-Encoder 交叉注意力精排 (RERANK_MODEL API)：
   - 将 Query 与 Top-15 候选文本送入 RERANK_MODEL 进行深度语义与版本号比对（若 API 调用异常则优雅降级使用 RRF 分数）。
   - 截取 Rerank Top-5 子块 -> 提取去重后的 parent_id -> 回表 PostgreSQL 拉取完整父块。
   - 置信度门控：若 Top-1 Score < 0.40，触发标准拒答兜底，阻断 LLM 生成。
5. 强约束流式生成 (CHAT_MODEL) + 异步写入语义缓存：
   - 输出结构固定为：【结论与受影响版本】 -> 【故障触发机理】 -> 【官方规避措施 (Workaround)】。
   - 每条核心结论句末必须附带真实溯源锚点：[来源: {chip_model} 勘误表 | 编号: {errata_id} | 页码: P{page_num}]。

---

## 5. 自动化评测体系与四组消融实验 (Evaluation & Ablation)

### 5.1 黄金测试集构建 (scripts/build_eval_dataset.py)
基于已入库的真实父块调用 CHAT_MODEL 逆向合成并校验 120 条高熵硬件测试题（保存在 data/eval/golden_qa.json）：
1. 跨型号同名外设防串台题 (35条)
2. 晶圆版本矩阵状态核对题 (35条)
3. 十六进制寄存器掩码与规避措施题 (30条)
4. 无中生有/跨型号拒答题 (20条)

### 5.2 四组消融实验设计 (scripts/run_ablation_eval.py)
脚本自动依次运行以下 4 组配置，并生成包含完整指标的 data/eval/ablation_report.md：
- Baseline 0 (Closed-Book LLM)：不接检索，直接让 CHAT_MODEL 闭卷作答。
- Exp 1 (Naive RAG)：定长 500 字切分 + 单路 Dense 向量检索。
- Exp 2 (Hybrid + RRF, 无 Reranker 与过滤)：Docling 父子块 + Dense/BM25 + 纯本地 RRF。
- Exp 3 (Full System)：完整架构（Docling 表格重构 + 父子块 + 型号硬过滤 + Hybrid RRF + Cross-Encoder 精排）。

### 5.3 输出核心量化指标
- 检索指标：Hit Rate@5、MRR@5、Cross-Chip Pollution Rate（跨芯片污染率）。
- 生成与抗幻觉指标：Faithfulness（忠实度）、Answer Accuracy、Closed-Book Delta (开卷相对闭卷净增益)、Rejection F1（无答案拒答准确率）。

---

## 6. 项目标准目录结构

- esp32-errata-rag/
  - docker-compose.yml
  - Dockerfile
  - .env
  - .env.example
  - .gitignore
  - requirements.txt
  - SPEC.md
  - data/
    - raw_pdfs/                 (存放 9 份乐鑫官方勘误表原始 PDF)
    - md_git_repo/              (Git 纳管的结构化 Markdown 仓库，支持行级/块级 Git Diff)
    - eval/
      - golden_qa.json          (120 条黄金评测数据集)
      - ablation_report.md      (消融实验自动生成的量化对比报表)
  - src/
    - main.py                   (FastAPI 入口与 API 路由定义)
    - config.py                 (Pydantic Settings 环境变量配置)
    - db/
      - postgres.py             (SQLAlchemy 异步引擎与表模型: documents, parent_chunks, git_sync_logs)
      - qdrant_client.py        (Qdrant 混合索引管理、按 parent_id 删除及双校验语义缓存集合)
    - ingestion/
      - docling_parser.py       (Docling PDF 解析、跨页表格表头缝合与版本矩阵行级展开)
      - metadata_extractor.py   (级联元数据提取: 芯片型号、模块名、勘误编号)
      - chunker.py              (父子分块器与块级 SHA-256 指纹计算)
      - git_ops_pipeline.py     (Git Commit 管理与基于 chunk_hash 的块级增量 Upsert 引擎)
    - retrieval/
      - query_analyzer.py       (芯片型号实体抽取与硬件术语扩展)
      - hybrid_search.py        (Metadata 预过滤 + Dense/Sparse 召回 + 本地 RRF 初筛)
      - reranker.py             (阿里云百炼 Cross-Encoder Rerank API 客户端封装)
      - generator.py            (置信度门控 <0.40 拒答 与强溯源锚点流式生成)
  - scripts/
    - init_db.py                (初始化 PostgreSQL 表与 Qdrant 双集合: 索引 + 缓存)
    - run_etl_and_sync.py       (执行 PDF->MD 转换、Git 提交与首次/增量块级入库)
    - test_chunk_incremental.py (自动化测试: 模拟修改 MD 中单条勘误，验证仅重算 1 个父块)
    - build_eval_dataset.py     (逆向合成 120 条测试题)
    - run_ablation_eval.py      (一键跑完 4 组消融实验并输出 Markdown 报告)

---

## 7. AI Agent 分阶段实施指令 (Milestones)

请严格按以下 4 个阶段推进，每个阶段完成并通过脚本验证后执行一次 git commit：

### Milestone 1：三容器底座与双存储初始化
- 编写 Dockerfile、requirements.txt、.gitignore 与 src/config.py。
- 实现 src/db/postgres.py 与 src/db/qdrant_client.py（创建 errata_children 混合向量集合与 query_cache 语义缓存集合）。
- 启动 postgres 与 qdrant 容器，编写并运行 scripts/init_db.py 验证数据库连接与集合创建成功。

### Milestone 2：Docling 跨页表格解析与块级 GitOps 增量管线
- 实现 src/ingestion/docling_parser.py：调用本地 Docling 将 data/raw_pdfs/ 下的 9 份 PDF 解析为结构化 Markdown，完成跨页表格缝合与版本矩阵行级展开，输出至 data/md_git_repo/ 并自动初始化 Git 仓库提交。
- 实现 src/ingestion/chunker.py 与 git_ops_pipeline.py：按勘误章节切分父子块，计算每个父块的 chunk_hash，实现基于 chunk_hash 的块级增量增删改。
- 运行 scripts/run_etl_and_sync.py 完成 9 本勘误表入库；运行 scripts/test_chunk_incremental.py 模拟修改单个勘误条目，验证系统仅对该单一条目发起 Embedding 更新。

### Milestone 3：混合检索、Cross-Encoder 精排与双校验缓存问答
- 实现 src/retrieval/ 全套模块：完成芯片型号实体路由、Qdrant chip_model 硬过滤下的 Dense+BM25 召回、本地 RRF 初筛 Top-15，以及调用百炼 RERANK_MODEL API 精排截取 Top-5。
- 接入 Qdrant query_cache 双重校验语义缓存（余弦相似度 > 0.94 且 chip_model 一致）与置信度拒答门控（Rerank Score < 0.40）。
- 实现 FastAPI 问答与管理端点，通过测试脚本验证流式输出与 [来源: 芯片型号 | 编号 | 页码] 锚点格式。

### Milestone 4：黄金评测集构建与四组消融实验闭环
- 编写并运行 scripts/build_eval_dataset.py，生成 120 条覆盖四大高难场景的 data/eval/golden_qa.json。
- 编写并运行 scripts/run_ablation_eval.py，跑完 Baseline 0 (闭卷)、Exp 1 (Naive)、Exp 2 (无 Rerank 与过滤)、Exp 3 (Full System) 四组实验，自动输出 data/eval/ablation_report.md。