"""父子分块器与块级 SHA-256 指纹（SPEC §3.1）。

父块 (Parent Chunk) —— 存 PostgreSQL parent_chunks，按 Markdown 二级标题切分：
- 勘误条目     : `## 3.8 [ADC-183] ...`  → errata_id = ADC-183
- 勘误汇总矩阵 : `# 2 勘误表` 整章        → errata_id = summary_matrix
- 芯片版本标识 : `# 1 芯片版本标识` 整章  → errata_id = chip_revision
其余章节（修订历史 / 相关文档 / 免责声明）不入库。
chunk_hash = sha256(content)，content 不含 `<!-- page -->` / `<!-- doc-meta -->` 注释，
因此页码漂移不会改变指纹。

子块 (Child Chunk) —— 存 Qdrant errata_children，用于混合召回：
- 勘误汇总矩阵：每条 [版本矩阵索引] 句子独立成一个子块（天然自包含）
- 其余父块：按段落 / 列表 / 表格块贪心装箱（目标 ~360 字），超长表格按行切分并重复表头，
  每个子块带上下文前缀【芯片 | 模块 | 编号】标题，保证脱离父块后仍可独立检索。
"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass, field
from typing import Optional

from src.config import get_settings
from src.ingestion import metadata_extractor as mx
from src.ingestion.docling_parser import INDEX_TAG, PAGE_MARK_RE, read_doc_meta

# 子块 point id 的命名空间（uuid5 确定性 id：同一父块同一序号重复写入为幂等覆盖）
CHILD_NAMESPACE = uuid.UUID("6f1c9a52-3b8e-4c1d-9a57-0e2f4b7d8c11")

_ERRATA_H2_RE = re.compile(r"^##\s+(?P<section>\d{1,2}(?:\.\d{1,3})+)\s*(?:\[(?P<code>[^\[\]]+)\])?\s*(?P<title>.*)$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。；！？!?;])")


def compute_chunk_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


@dataclass
class ParentChunk:
    parent_id: str
    doc_id: str
    chip_model: str
    module: Optional[str]
    errata_id: str
    title: str
    content: str
    page_num: Optional[int]
    kind: str  # errata | summary_matrix | chip_revision
    chunk_hash: str = ""

    def __post_init__(self) -> None:
        self.chunk_hash = compute_chunk_hash(self.content)


@dataclass
class ChildChunk:
    point_id: str
    parent_id: str
    child_index: int
    text: str


@dataclass
class MarkdownDocument:
    meta: dict
    doc_id: str
    chip_model: str  # 规范化型号字符串（如 ESP32-S3）；是否已登记由 documents 表决定
    parents: list[ParentChunk] = field(default_factory=list)


# =============================================================================
# 父块
# =============================================================================
def _finalize_content(lines: list[str]) -> str:
    out: list[str] = []
    for line in lines:
        line = line.rstrip()
        if line == "" and (not out or out[-1] == ""):
            continue  # 折叠连续空行（页码注释删除后留下的空行）
        out.append(line)
    return "\n".join(out).strip()


def parse_markdown(markdown: str) -> MarkdownDocument:
    meta = read_doc_meta(markdown)
    if not meta.get("doc_id") or not meta.get("chip_model"):
        raise ValueError("Markdown 缺少 doc-meta（doc_id / chip_model）")
    doc_id, chip = meta["doc_id"], str(meta["chip_model"])
    doc = MarkdownDocument(meta=meta, doc_id=doc_id, chip_model=chip)

    seen: dict[str, int] = {}
    page: Optional[int] = None
    chapter = mx.ChapterKind.OTHER
    cur: Optional[dict] = None

    def close() -> None:
        nonlocal cur
        if cur is None:
            return
        content = _finalize_content(cur["lines"])
        errata_id = cur["errata_id"]
        n = seen.get(errata_id, 0) + 1
        seen[errata_id] = n
        if n > 1:
            errata_id = f"{errata_id}~{n}"  # 防御：同一文档内编号重复
        module = cur["module"] or mx.extract_module(content, cur["errata_id"])
        doc.parents.append(ParentChunk(
            parent_id=f"{doc_id}#{errata_id}", doc_id=doc_id, chip_model=chip, module=module,
            errata_id=errata_id, title=cur["title"], content=content, page_num=cur["page"], kind=cur["kind"],
        ))
        cur = None

    for raw in markdown.split("\n")[1:]:
        line = raw.rstrip()
        if (m := PAGE_MARK_RE.match(line.strip())):
            page = int(m.group(1))
            continue
        if line.startswith("# "):
            close()
            title = line[2:].strip()
            chapter = mx.classify_chapter(title)
            if chapter == mx.ChapterKind.SUMMARY:
                cur = dict(kind="summary_matrix", errata_id=mx.SUMMARY_MATRIX_ID, module=mx.SUMMARY_MODULE,
                           title=f"{chip} 勘误汇总表（晶圆版本矩阵）", page=page, lines=[line])
            elif chapter == mx.ChapterKind.CHIP_REVISION:
                cur = dict(kind="chip_revision", errata_id=mx.CHIP_REVISION_ID, module=mx.CHIP_REVISION_MODULE,
                           title=f"{chip} 芯片版本标识", page=page, lines=[line])
            continue
        if line.startswith("## ") and chapter == mx.ChapterKind.ERRATA:
            close()
            m = _ERRATA_H2_RE.match(line)
            if m:
                errata_id = mx.normalize_errata_code(m["code"]) if m["code"] else m["section"]
                cur = dict(kind="errata", errata_id=errata_id, module=None,
                           title=m["title"].strip(), page=page, lines=[line])
            continue
        if cur is not None:
            cur["lines"].append(line)
    close()
    return doc


# =============================================================================
# 子块
# =============================================================================
def _blocks(body: str) -> list[tuple[str, str]]:
    """拆分为 (kind, text) 块：table / list / heading / text。"""
    blocks: list[tuple[str, str]] = []
    table: list[str] = []
    para: list[str] = []

    def flush_para() -> None:
        if para:
            blocks.append(("text", "\n".join(para)))
            para.clear()

    def flush_table() -> None:
        if table:
            blocks.append(("table", "\n".join(table)))
            table.clear()

    for line in body.split("\n"):
        s = line.strip()
        if s.startswith("|"):
            flush_para()
            table.append(s)
            continue
        flush_table()
        if not s:
            flush_para()
        elif s.startswith("#"):
            flush_para()
            blocks.append(("heading", s.lstrip("#").strip()))
        elif re.match(r"^(?:[-*]|\d+[.)])\s", s):
            flush_para()
            blocks.append(("list", line.rstrip()))
        else:
            para.append(s)
    flush_para()
    flush_table()
    return blocks


def _split_long(kind: str, text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    if kind == "table":
        rows = text.split("\n")
        head, body = rows[:2], rows[2:]
        pieces, cur = [], list(head)
        for r in body:
            if len("\n".join(cur + [r])) > max_chars and len(cur) > 2:
                pieces.append("\n".join(cur))
                cur = list(head)
            cur.append(r)
        pieces.append("\n".join(cur))
        return pieces
    pieces, cur = [], ""
    for sent in (s for s in _SENTENCE_SPLIT_RE.split(text) if s):
        while len(sent) > max_chars:  # 无标点的超长句硬切
            pieces.append(sent[:max_chars])
            sent = sent[max_chars:]
        if cur and len(cur) + len(sent) > max_chars:
            pieces.append(cur)
            cur = ""
        cur += sent
    if cur:
        pieces.append(cur)
    return pieces


def context_prefix(parent: ParentChunk) -> str:
    return f"【{parent.chip_model} | {parent.module or '-'} | {parent.errata_id}】{parent.title}"


def split_child_chunks(parent: ParentChunk) -> list[ChildChunk]:
    s = get_settings()
    target, max_chars = s.child_chunk_target_chars, s.child_chunk_max_chars

    if parent.kind == "summary_matrix":
        texts = [ln.strip()[2:] if ln.strip().startswith("- ") else ln.strip()
                 for ln in parent.content.split("\n") if INDEX_TAG in ln]
    else:
        body = parent.content.split("\n", 1)[1] if "\n" in parent.content else ""
        prefix = context_prefix(parent)
        units: list[tuple[str, str]] = []
        for kind, text in _blocks(body):
            units.extend((kind, piece) for piece in _split_long(kind, text, max_chars))
        texts, buf = [], []
        size = 0
        for kind, text in units:
            # 在小节标题处断开（缓冲区已过半时），避免子块以标题结尾
            boundary = kind == "heading" and size >= target // 2
            if buf and (boundary or size + len(text) > target):
                texts.append(prefix + "\n" + "\n".join(buf))
                buf, size = [], 0
            buf.append(text)
            size += len(text) + 1
        if buf:
            texts.append(prefix + "\n" + "\n".join(buf))
        if not texts:
            texts = [prefix]

    return [
        ChildChunk(point_id=str(uuid.uuid5(CHILD_NAMESPACE, f"{parent.parent_id}::{i}")),
                   parent_id=parent.parent_id, child_index=i, text=t)
        for i, t in enumerate(texts)
    ]
