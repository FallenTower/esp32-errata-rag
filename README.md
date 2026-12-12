# ESP32 全系列芯片勘误表 RAG

面向嵌入式硬件排障的检索增强的问答系统。数据来自乐鑫官方的各芯片中文勘误表，支持 ESP32、ESP32-S2、ESP32-S3、ESP32-S31、ESP32-C2、ESP32-C3、ESP32-C5、ESP32-C6、ESP32-C61、ESP32-H2、ESP32-P4 等型号，也可以在运行时加入新型号，无需改代码或重启服务。

## 核心设计

- **版面还原与跨页表格缝合**：用 Docling 在本地解析 PDF，并自动补齐跨页断表的表头。勘误汇总表除了保留原表，还会把每一行展开成独立的文本句，便于检索。
- **块级增量同步**：解析结果固化为 Markdown 并存入一个独立的 Git 仓库。文档修订后，系统按勘误条目比对 SHA-256，只对内容变化的条目重新向量化。
- **混合召回加精排**：先按芯片型号硬隔离，再用稠密向量和 BM25 两路召回，经 RRF 融合后由 Cross-Encoder 精排，最后回表取出完整条目。
- **置信度门控**：精排最高分低于阈值时直接拒答，不调用生成模型。
- **语义缓存**：相似度达标且目标芯片一致的重复问题直接返回缓存答案。

## 技术栈

| 部分     | 选型                                               |
| ------ | ------------------------------------------------ |
| Web 服务 | Python、FastAPI、Pydantic v2                       |
| 版面解析   | Docling                                          |
| 增量同步   | GitPython、SHA-256                                |
| 存储     | PostgreSQL 16（原文、元数据、同步日志）、Qdrant（向量索引、语义缓存）     |
| 模型     | 阿里云百炼 DashScope：生成、Embedding、Rerank 共用一个 API Key |
| 前端     | 原生 HTML/JS，静态资源随项目提供，不依赖 CDN                     |

## 环境要求

- Docker 与 Docker Compose（用于运行 PostgreSQL 和 Qdrant）
- Python 3.10 或更高版本（Docker 镜像使用 3.11）
- 一个阿里云百炼 API Key
- Git

## 启动流程

以下命令都在项目根目录下执行。

### 1. 克隆项目并配置

```bash
git clone https://github.com/FallenTower/esp32-errata-rag.git
cd esp32-errata-rag
cp .env.example .env
```

编辑 `.env`，至少完成两项：

- 把 `DASHSCOPE_API_KEY` 换成你自己的百炼 API Key。
- 确认 `CHAT_MODEL`、`EMBEDDING_MODEL`、`RERANK_MODEL` 是你有权限调用的模型，并且 `EMBEDDING_DIM` 与向量模型的维度一致。

其余配置（数据库账号密码、检索参数、缓存阈值等）都有可用默认值，说明见 `.env.example` 中的注释。`.env` 已被 `.gitignore` 排除，不会被提交。

### 2. 放入勘误表 PDF

从乐鑫官网（docs.espressif.com/projects/esp-chip-errata/zh_CN/latest/esp32/index.html）下载各芯片的中文勘误表 PDF，放进 `data/raw_pdfs/`。

文件名中需要包含能识别出芯片型号的片段。可识别的形式是 `esp32` 加上可选的后缀，不区分大小写：

- 后缀是一个字母加 1 到 2 位数字，前面可以带 `-` 或 `_`，也可以不带，所以 `esp32-s3`、`esp32_s3`、`esp32s3` 是等价的。
- 不带后缀时视为基础款 `ESP32`。
- 文件名中出现多个型号片段时，以最后一个为准。

```
data/raw_pdfs/
├── esp32-s3_errata.pdf                       → ESP32-S3
├── esp32-c6_errata.pdf                       → ESP32-C6
└── esp-chip-errata-zh_CN-master-esp32p4.pdf  → ESP32-P4
```

文件名里认不出型号的 PDF 不会被解析。一个文件名里只写一个型号，并且型号后面不再紧接字母或数字，例如 `esp32-c3v2.pdf` 会被识别成 `ESP32`，而不是 `ESP32-C3`。

一份 PDF 首次被解析时，系统还会读取 PDF 第一页开头的文本，统计其中出现最多的型号，与文件名的结果核对。两边都识别出型号但不一致时，这份 PDF 会被拒绝入库；正文里没有识别出型号时，以文件名为准。

### 3. 启动数据库

```bash
docker compose up -d postgres qdrant
docker compose ps
```

`postgres` 显示 `healthy` 后继续。两个服务分别映射到宿主机的 5432 和 6333 端口，端口被占用时可以在 `.env` 中修改 `POSTGRES_PORT` 和 `QDRANT_PORT`。

### 4. 创建虚拟环境并安装依赖

```bash
python3 -m venv .venv
source .venv/bin/activate

# docling 依赖 torch，先从 CPU 索引安装，避免下载 CUDA 版本
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 5. 初始化存储

```bash
python scripts/init_db.py
```

这个脚本会在 PostgreSQL 中建表，并在 Qdrant 中创建两个集合，然后逐项校验。全部通过时输出 `ALL PASSED`，退出码为 0。脚本可以重复执行；加 `--reset` 会先删除全部表和集合，数据会丢失，只适合在开发环境中使用。

### 6. 解析文档并入库

```bash
python scripts/run_etl_and_sync.py
```

脚本依次完成三步：用 Docling 把 PDF 解析成 Markdown，提交到 `data/md_git_repo`，再按勘误条目写入 PostgreSQL 和 Qdrant。结束时打印每份文档的解析状态和新增、修改、删除的条目数，并做一次一致性校验。

首次运行需要下载 Docling 的模型权重，耗时较长。之后同一份 PDF 不会再解析，内容有变化的才重新处理。

### 7. 启动问答服务

```bash
uvicorn src.main:app --host 127.0.0.1 --port 8000
```

启动后可以访问：

| 地址                             | 用途                      |
| ------------------------------ | ----------------------- |
| `http://127.0.0.1:8000/ui`     | 聊天页面，带可展开的检索调试面板和文档管理面板 |
| `http://127.0.0.1:8000/docs`   | Swagger 调试界面            |
| `http://127.0.0.1:8000/health` | 健康检查                    |

### 可选：全部用容器运行

`docker-compose.yml` 中还定义了 `rag-api` 服务，可以把问答服务也放进容器：

```bash
docker compose up -d --build
```

这种方式下问答服务同样监听 8000 端口。

## 更新文档

以 `data/raw_pdfs/` 文件夹里的实际内容为准，增删改 PDF 都在这个文件夹里进行，然后触发一次更新：

- 在聊天页打开文档管理面板，点击"更新资料"；或在项目根目录再次运行 `python scripts/run_etl_and_sync.py`，这2种操作等价。

新放入的 PDF 会被解析入库，内容变化的 PDF 会重新入库，文件夹里已经不存在的芯片会从库中移除。被移除文档的 Markdown 会从工作区删除，但历史仍保留在 Markdown 仓库中，把 PDF 放回文件夹再更新一次即可恢复。

如果文件夹里有无法识别型号的 PDF，更新会被拒绝并列出文件名，重命名后再试。

## API 一览

| 方法     | 路径                                        | 说明                       |
| ------ | ----------------------------------------- | ------------------------ |
| POST   | `/api/v1/ask/stream`                      | SSE 流式问答                 |
| POST   | `/api/v1/ask`                             | 非流式问答                    |
| POST   | `/api/v1/retrieve`                        | 只做检索和精排，不调用生成模型，用于排查召回效果 |
| GET    | `/health`                                 | 健康检查                     |
| GET    | `/api/v1/admin/stats`                     | 文档、父块、子块和缓存的统计           |
| GET    | `/api/v1/admin/sync-logs`                 | 同步审计日志                   |
| POST   | `/api/v1/admin/sync`                      | 触发一次块级增量同步               |
| DELETE | `/api/v1/admin/cache`                     | 清理语义缓存                   |
| GET    | `/api/v1/admin/documents`                 | 文档列表，以及本地 PDF 与库的一致性     |
| POST   | `/api/v1/admin/documents/sync`            | 按文件夹中的 PDF 更新库           |
| GET    | `/api/v1/admin/documents/tasks/{task_id}` | 查询后台更新任务的进度和结果           |

请求参数可以在 Swagger 界面中查看。`/api/v1/admin/*` 的鉴权由 `.env` 中的 `ADMIN_TOKEN` 控制：留空时不鉴权，只适合本机开发；服务需要对外暴露时请设置该值，并在请求头中携带 `X-Admin-Token`。

## 脚本

| 脚本                                  | 用途                             |
| ----------------------------------- | ------------------------------ |
| `scripts/init_db.py`                | 初始化并校验 PostgreSQL 表和 Qdrant 集合 |
| `scripts/run_etl_and_sync.py`       | PDF 解析、Git 提交、块级增量入库           |
| `scripts/build_eval_dataset.py`     | 由已入库的条目生成黄金评测集                 |
| `scripts/run_ablation_eval.py`      | 运行消融实验并生成报告                    |
| `scripts/test_chunk_incremental.py` | 验证块级增量同步只重算发生变化的条目             |
| `scripts/test_rag_api.py`           | 检索、精排、缓存、流式问答的端到端测试            |
| `scripts/test_doc_admin.py`         | 文档管理的端到端测试                     |
| `scripts/test_ui.py`                | 聊天页面的端到端测试                     |

测试脚本需要先完成入库。它们默认会自行启动一个临时的服务实例，测试结束后关闭；也可以用 `--base-url` 指向已经运行的服务。

`test_chunk_incremental.py` 和 `test_doc_admin.py` 会临时改动 Markdown 仓库或 PDF 文件夹，并在结束时恢复原状，不建议在有未提交改动时运行。

## 目录结构

```
.
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── SPEC.md                  # 设计规格
├── data/
│   ├── raw_pdfs/            # 原始勘误表 PDF（不纳入版本控制）
│   ├── md_git_repo/         # 解析后的 Markdown，独立的 Git 仓库（不纳入版本控制）
│   └── eval/                # 黄金评测集与消融实验报告
├── scripts/                 # 初始化、入库、评测、测试脚本
├── src/
│   ├── main.py              # FastAPI 入口
│   ├── config.py            # 环境变量配置
│   ├── doc_manager.py       # 文档管理
│   ├── db/                  # PostgreSQL 与 Qdrant 访问
│   ├── ingestion/           # PDF 解析、分块、增量同步
│   ├── retrieval/           # 查询分析、混合检索、精排、生成、缓存
│   └── evaluation/          # 评测框架
└── web/                     # 聊天页面
```

## 此RAG系统的能力评测（只是评测能力，非系统运行必须）

`data/eval/golden_qa.json` 包含 120 道题目，覆盖四类场景：跨型号同名外设防串台、晶圆版本矩阵核对、十六进制寄存器与规避措施、无解问题拒答。其中 100 道有标准答案，20 道应当拒答。

`scripts/run_ablation_eval.py` 在同一套题上对比四种配置。下表是仓库中已生成的报告 `data/eval/ablation_report.md` 的总览，检索指标只统计有解题：

| 配置                | Hit@5  | MRR@5 | 跨芯片污染率 | 忠实度   | 回答准确率 | 拒答准确率  |
| ----------------- | ------ | ----- | ------ | ----- | ----- | ------ |
| 闭卷，不接检索           | —      | —     | —      | —     | 15.6% | 90.0%  |
| 定长切分加单路向量检索       | 75.0%  | 0.526 | 47.8%  | 0.959 | 73.7% | 55.0%  |
| 混合召回加 RRF，不过滤、不精排 | 100.0% | 0.980 | 43.4%  | 1.000 | 90.3% | 100.0% |
| 完整系统              | 100.0% | 0.993 | 0.0%   | 0.998 | 90.2% | 100.0% |

这些数值对应报告中的模型、数据和参数配置，更换之后结果会有差异。完整报告包含分题型的对比和指标定义。

## 说明

- 原始 PDF、解析后的 Markdown 和本地缓存都不纳入版本控制，克隆仓库后需要自行准备 PDF文档后进行导入和更新入库。
- 勘误表的版权归乐鑫所有，使用和再分发请遵循乐鑫的相关条款。
