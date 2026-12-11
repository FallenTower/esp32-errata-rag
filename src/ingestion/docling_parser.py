"""Docling PDF → 结构化 Markdown（SPEC §3.3）。

处理流程
--------
1. Docling 本地解析（DocLayNet 版面分析 + TableFormer 表格结构识别，关闭 OCR：官方 PDF 自带文本层）。
   解析结果 (DoclingDocument JSON) 按 PDF SHA-256 缓存到 .cache/docling，渲染逻辑迭代时无需重跑模型。
2. 线性化元素树并规范化文本（修复断行伪空格、断词连字符）。
3. 跨页断表缝合：相邻两页首尾均为表格且列数一致（中间仅隔表题 / 脚注）时，
   用上一页表格的表头（含晶圆版本列 v0.0 / v0.1 ...）接管下一页表格，剔除续表重复表头后合并为一张表。
4. 版本矩阵行级展开：保留“勘误表”章节原 Markdown 表格，并在表后把每一行展开为自包含索引句：
   [版本矩阵索引] 芯片型号: ESP32-S3 | 模块: SAR ADC | 勘误编号: ADC-183 | 故障简述: ... | 晶圆版本状态: v0.0(受影响: 是), ...
   同一索引句同时注入对应勘误条目正文，使每个父块自带“影响晶圆版本”信息。
5. 渲染 Markdown：章 = `#`，勘误条目 = `##`（父块切分边界），条目内小节 = `###`。
   `<!-- page: N -->` 标记物理页码，`<!-- doc-meta: {...} -->` 记录来源 PDF 指纹；
   二者均不计入父块内容与 chunk_hash，页码漂移只触发元数据更新，不触发向量重算。
"""

from __future__ import annotations

import os

from src.config import get_settings

# 必须先于 docling / huggingface_hub 导入：huggingface_hub 在 import 时读取 HF_ENDPOINT
os.environ["HF_ENDPOINT"] = get_settings().hf_endpoint

import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from importlib.metadata import version as pkg_version  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import TYPE_CHECKING, Any, Iterable, Optional  # noqa: E402

from src.config import Settings  # noqa: E402
from src.ingestion import metadata_extractor as mx  # noqa: E402

if TYPE_CHECKING:  # pragma: no cover
    from docling_core.types.doc import DoclingDocument

log = logging.getLogger(__name__)

RENDERER_VERSION = "1"
META_PREFIX = "<!-- doc-meta: "
META_SUFFIX = " -->"
PAGE_MARK_RE = re.compile(r"^<!-- page: (\d+) -->$")
INDEX_TAG = "[版本矩阵索引]"


def page_mark(page: int) -> str:
    return f"<!-- page: {page} -->"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_doc_meta(markdown: str) -> dict[str, Any]:
    """读取 Markdown 首行 doc-meta 注释。"""
    first = markdown.split("\n", 1)[0].strip()
    if first.startswith(META_PREFIX) and first.endswith(META_SUFFIX):
        return json.loads(first[len(META_PREFIX):-len(META_SUFFIX)])
    return {}


# =============================================================================
# 线性化元素
# =============================================================================
@dataclass
class TableBlock:
    rows: list[list[str]]
    header_rows: int
    pages: list[int]
    captions: list[str] = field(default_factory=list)
    footnotes: list[str] = field(default_factory=list)
    fragments: int = 1  # 由几段跨页碎片缝合而成

    @property
    def ncols(self) -> int:
        return len(self.rows[0]) if self.rows else 0

    def footnote_marks(self) -> set[str]:
        return {m.group(1) for f in self.footnotes if (m := re.match(r"^(\d+)\s", f))}


@dataclass
class Block:
    kind: str  # heading | text | list | table | caption | footnote | code
    page: int
    text: str = ""
    marker: str = ""
    enumerated: bool = False
    table: Optional[TableBlock] = None


_SKIP_LABELS = {"page_header", "page_footer", "picture", "chart", "document_index"}


def _table_block(item: Any, page: int) -> Optional[TableBlock]:
    grid = item.data.grid
    rows = [[mx.normalize_text(c.text) for c in row] for row in grid]
    rows = [r for r in rows if any(r)]
    if not rows:
        return None
    header_rows = 0
    for row in grid:
        if any(c.column_header for c in row):
            header_rows += 1
        else:
            break
    if header_rows >= len(rows):
        header_rows = 1
    pages = sorted({p.page_no for p in item.prov}) or [page]
    return TableBlock(rows=rows, header_rows=header_rows, pages=pages)


def linearize(doc: "DoclingDocument") -> list[Block]:
    from docling_core.types.doc import TableItem

    blocks: list[Block] = []
    for item, _level in doc.iterate_items():
        label = getattr(item.label, "value", str(item.label))
        prov = getattr(item, "prov", None) or []
        page = prov[0].page_no if prov else (blocks[-1].page if blocks else 1)
        if isinstance(item, TableItem):
            if (tb := _table_block(item, page)) is not None:
                blocks.append(Block("table", page, table=tb))
            continue
        if label in _SKIP_LABELS:
            continue
        text = mx.normalize_text(getattr(item, "text", "") or "")
        if not text:
            continue
        if label in ("section_header", "title"):
            blocks.append(Block("heading", page, text))
        elif label == "list_item":
            blocks.append(Block("list", page, text, marker=(getattr(item, "marker", "") or "").strip(),
                                enumerated=bool(getattr(item, "enumerated", False))))
        elif label in ("caption", "footnote", "code"):
            blocks.append(Block(label, page, text))
        else:
            blocks.append(Block("text", page, text))
    return blocks


# =============================================================================
# 跨页断表缝合
# =============================================================================
def _is_table_caption(b: Block) -> bool:
    return b.kind == "caption" and b.text.startswith("表")


def _caption_title(text: str) -> str:
    return re.sub(r"^表\s*[\d.]+\s*[:：]\s*", "", text).strip()


def _row_key(row: list[str]) -> tuple[str, ...]:
    # 比较表头时忽略空白与末尾脚注标号（"影响版本 1" == "影响版本"）
    return tuple(re.sub(r"(?<=[^\d.\s])\s*\d$", "", re.sub(r"\s+", "", c)) for c in row)


def _absorb_trailing(blocks: list[Block], start: int, tb: TableBlock) -> int:
    """把紧随表格的表题 / 脚注并入表格，返回下一个未处理块的下标。"""
    k = start
    while k < len(blocks) and (blocks[k].kind == "footnote" or _is_table_caption(blocks[k])):
        b = blocks[k]
        if b.kind == "footnote":
            if b.text not in tb.footnotes:
                tb.footnotes.append(b.text)
        elif _caption_title(b.text) not in {_caption_title(c) for c in tb.captions}:
            tb.captions.append(b.text)
        k += 1
    return k


def _next_caption(blocks: list[Block], start: int) -> Optional[str]:
    k = start
    while k < len(blocks) and (blocks[k].kind == "footnote" or _is_table_caption(blocks[k])):
        if _is_table_caption(blocks[k]):
            return blocks[k].text
        k += 1
    return None


def _is_continuation(prev: TableBlock, nxt: TableBlock, nxt_caption: Optional[str]) -> bool:
    if prev.ncols != nxt.ncols or nxt.pages[0] != prev.pages[-1] + 1:
        return False
    if prev.captions and nxt_caption and _caption_title(prev.captions[0]) != _caption_title(nxt_caption):
        return False  # 两张表题不同的独立表格，不缝合
    return True


def _merge_tables(prev: TableBlock, nxt: TableBlock) -> None:
    header_keys = {_row_key(r) for r in prev.rows[: prev.header_rows]}
    k = 0
    while k < len(nxt.rows) and _row_key(nxt.rows[k]) in header_keys:
        k += 1  # 续表重复表头
    prev.rows.extend(nxt.rows[k:])  # 无表头续表：直接继承上一页表头
    prev.pages.extend(p for p in nxt.pages if p not in prev.pages)
    prev.fragments += nxt.fragments


def stitch_tables(blocks: list[Block]) -> tuple[list[Block], int]:
    out: list[Block] = []
    stitched = 0
    i = 0
    while i < len(blocks):
        b = blocks[i]
        if b.kind != "table" or b.table is None:
            out.append(b)
            i += 1
            continue
        tb = b.table
        j = _absorb_trailing(blocks, i + 1, tb)
        while j < len(blocks) and blocks[j].kind == "table" and blocks[j].table is not None:
            nxt = blocks[j].table
            if not _is_continuation(tb, nxt, _next_caption(blocks, j + 1)):
                break
            _merge_tables(tb, nxt)
            stitched += 1
            j = _absorb_trailing(blocks, j + 1, tb)
        out.append(Block("table", tb.pages[0], table=tb))
        i = j
    return out, stitched


# =============================================================================
# 版本矩阵
# =============================================================================
@dataclass
class MatrixRow:
    errata_id: str
    module: str
    summary: str
    statuses: list[tuple[str, str]]

    @property
    def affected_versions(self) -> set[str]:
        return {v for v, s in self.statuses if s.startswith("是")}

    def index_sentence(self, chip: str) -> str:
        # 字段内的 '|' 会与索引句分隔符冲突：模块名替换为 '/'，故障简述替换为全角 '｜'
        status = ", ".join(f"{v}(受影响: {s})" for v, s in self.statuses)
        module, summary = self.module.replace("|", "/"), self.summary.replace("|", "｜")
        return (f"{INDEX_TAG} 芯片型号: {chip} | 模块: {module} | 勘误编号: {self.errata_id} "
                f"| 故障简述: {summary} | 晶圆版本状态: {status}")


def _header_texts(tb: TableBlock, marks: set[str]) -> list[list[str]]:
    return [[mx.strip_footnote_mark(tb.rows[r][c], marks) for r in range(tb.header_rows)]
            for c in range(tb.ncols)]


def extract_matrix(tb: TableBlock) -> Optional[list[MatrixRow]]:
    """识别勘误汇总表（类别 / 勘误编号 / 描述 / 晶圆版本列），逐行抽取为 MatrixRow。"""
    if tb.header_rows == 0:
        return None
    marks = tb.footnote_marks()
    cols = _header_texts(tb, marks)

    def find(keyword: str) -> Optional[int]:
        return next((c for c, texts in enumerate(cols) if any(keyword in t for t in texts)), None)

    cat_c, code_c, desc_c = find("类别"), find("勘误编号"), find("描述")
    ver_cols = [(c, v) for c, texts in enumerate(cols) if (v := mx.version_label(texts[-1]))]
    if desc_c is None or not ver_cols:
        return None

    rows: list[MatrixRow] = []
    last_category = ""
    for r in tb.rows[tb.header_rows:]:
        code, summary = mx.split_code_prefixed(r[desc_c])
        if not code and code_c is not None:
            code = mx.normalize_errata_code(r[code_c]) or None
        if not code:
            continue
        category = (r[cat_c] if cat_c is not None else "") or last_category
        last_category = category
        module = mx.clean_module(category, code, marks) or mx.code_prefix(code) or "未分类"
        statuses = [(v, mx.version_status(r[c])) for c, v in ver_cols]
        rows.append(MatrixRow(code, module, summary, statuses))

    # 纵向合并单元格修正：同一类别覆盖多个不同前缀的勘误编号时按前缀拆分
    i = 0
    while i < len(rows):
        j = i
        while j + 1 < len(rows) and rows[j + 1].module == rows[i].module:
            j += 1
        group = rows[i:j + 1]
        if (split := mx.split_merged_category(rows[i].module, [g.errata_id for g in group])):
            for g in group:
                g.module = split.get(g.errata_id, g.module)
        i = j + 1
    return rows or None


# =============================================================================
# Markdown 渲染
# =============================================================================
def _esc(cell: str) -> str:
    return cell.replace("|", "\\|")


def render_table(tb: TableBlock) -> list[str]:
    marks = tb.footnote_marks()
    hdr_n = tb.header_rows or 1
    header = []
    for c in range(tb.ncols):
        parts: list[str] = []
        for r in range(hdr_n):
            t = mx.strip_footnote_mark(tb.rows[r][c], marks)
            if t and t not in parts:
                parts.append(t)
        header.append(" ".join(parts))
    lines = ["| " + " | ".join(_esc(h) for h in header) + " |", "|" + "|".join(["---"] * tb.ncols) + "|"]
    for row in tb.rows[hdr_n:]:
        lines.append("| " + " | ".join(_esc(mx.strip_footnote_mark(x, marks)) for x in row) + " |")
    return lines


def _footnote_line(text: str) -> str:
    m = re.match(r"^(\d+)\s+(.*)$", text)
    return f"> 注{m.group(1)}: {m.group(2)}" if m else f"> 注: {text}"


@dataclass
class RenderStats:
    tables: int = 0
    stitched_tables: int = 0
    matrix_rows: int = 0
    errata_entries: int = 0
    injected_index: int = 0
    version_mismatch: int = 0  # 版本矩阵“受影响版本”与条目正文“影响版本：”行不一致的条目数


class _Writer:
    """按块拼接 Markdown：块间空行；连续列表项不空行；页码标记不打断列表。"""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.last_kind = ""
        self.page: Optional[int] = None

    def block(self, lines: Iterable[str], kind: str, page: Optional[int] = None) -> None:
        if page is not None and page != self.page and not (kind == "list" and self.last_kind == "list"):
            self._gap()
            self.lines.append(page_mark(page))
            self.page = page
            self.last_kind = "page"
        if not (kind == "list" and self.last_kind == "list"):
            self._gap()
        self.lines.extend(lines)
        self.last_kind = kind

    def _gap(self) -> None:
        if self.lines and self.lines[-1] != "":
            self.lines.append("")

    def text(self) -> str:
        return "\n".join(self.lines).rstrip() + "\n"


def render_markdown(doc: "DoclingDocument", *, chip: str, meta: dict[str, Any]) -> tuple[str, RenderStats]:
    blocks = linearize(doc)
    blocks, stitched = stitch_tables(blocks)
    stats = RenderStats(tables=sum(b.kind == "table" for b in blocks), stitched_tables=stitched)

    # ---- 标题：首页、首章之前的标题块 ----
    start = next((i for i, b in enumerate(blocks) if b.kind == "heading"
                  and (m := mx.CHAPTER_HEADING_RE.match(b.text)) and m["num"] == "1"), 0)
    title_parts = [b.text for b in blocks[:start] if b.page == 1 and b.kind in ("heading", "text")]
    title = " ".join(title_parts) or f"{chip} 系列芯片勘误表"
    if (vm := re.search(r"(v\d+\.\d+)", title)):
        meta["doc_version"] = vm.group(1)
    body = blocks[start:]

    # ---- 预扫描：勘误汇总章节中的版本矩阵 ----
    matrix: dict[str, MatrixRow] = {}
    chapter = mx.ChapterKind.OTHER
    for b in body:
        if b.kind == "heading" and mx.CHAPTER_HEADING_RE.match(b.text):
            chapter = mx.classify_chapter(b.text)
        elif b.kind == "table" and b.table and chapter == mx.ChapterKind.SUMMARY:
            for row in extract_matrix(b.table) or []:
                matrix[row.errata_id.upper()] = row
    stats.matrix_rows = len(matrix)

    # ---- 渲染 ----
    w = _Writer()
    w.block([META_PREFIX + json.dumps(meta, ensure_ascii=False) + META_SUFFIX], "meta")
    w.block([f"# {title}"], "heading")
    chapter = mx.ChapterKind.OTHER
    in_entry = in_sub = False
    pending: Optional[str] = None  # 等待注入版本矩阵索引句的勘误编号

    def flush_pending(page: int) -> None:
        nonlocal pending
        if pending and (row := matrix.get(pending.upper())):
            w.block([f"> {row.index_sentence(chip)}"], "index", page)
            stats.injected_index += 1
        pending = None

    for b in body:
        if b.kind == "heading":
            t = b.text
            flush_pending(b.page)
            if mx.CHAPTER_HEADING_RE.match(t):
                chapter = mx.classify_chapter(t)
                in_entry = in_sub = False
                w.block([f"# {t}"], "heading", b.page)
            elif chapter == mx.ChapterKind.ERRATA and (h := mx.parse_errata_heading(t)):
                in_entry, in_sub = True, False
                stats.errata_entries += 1
                w.block([f"## {h.section} [{h.errata_id}] {h.title}"], "heading", b.page)
                pending = h.errata_id
            elif chapter == mx.ChapterKind.ERRATA and mx.SUBSECTION_HEADING_RE.match(t):
                in_entry, in_sub = True, False  # 无勘误编号的条目，以章节号作为编号
                stats.errata_entries += 1
                w.block([f"## {t}"], "heading", b.page)
            elif mx.SUBSECTION_HEADING_RE.match(t):
                in_sub = True
                w.block([f"### {t}"], "heading", b.page)
            elif t.endswith(("：", ":")) or len(t) > 40:
                w.block([f"**{t}**"], "text", b.page)  # 被误判为标题的引导句
            else:
                w.block([f"{'###' if in_entry or not in_sub else '####'} {t}"], "heading", b.page)
            continue

        if pending and not (b.kind == "text" and b.text.startswith("影响版本")):
            flush_pending(b.page)

        if b.kind == "table" and b.table is not None:
            tb = b.table
            lines = render_table(tb)
            lines += [""] + [f"*{c}*" for c in tb.captions] if tb.captions else []
            if tb.footnotes:
                lines += [""] + [_footnote_line(f) for f in tb.footnotes]
            w.block(lines, "table", b.page)
            if chapter == mx.ChapterKind.SUMMARY and (rows := extract_matrix(tb)):
                w.block(["**版本矩阵行级展开索引**（由勘误汇总表逐行自动生成）"], "text")
                w.block([f"- {r.index_sentence(chip)}" for r in rows], "list")
                w.last_kind = "index"
        elif b.kind == "list":
            if b.enumerated:
                prefix = (b.marker if re.fullmatch(r"\d+[.)]", b.marker) else "1.") + " "
            elif b.marker in ("-", "–", "—") and w.last_kind == "list":
                prefix = "  - "
            else:
                prefix = "- "
            w.block([prefix + b.text], "list", b.page)
        elif b.kind == "caption" or (b.kind == "text" and re.match(r"^图\s*\d", b.text)):
            w.block([f"*{b.text}*"], "caption", b.page)
        elif b.kind == "footnote":
            w.block([_footnote_line(b.text)], "footnote", b.page)
        elif b.kind == "code":
            w.block(["```text", b.text, "```"], "code", b.page)
        else:
            w.block([b.text], "text", b.page)
            if pending and b.text.startswith("影响版本"):
                # 交叉校验：TableFormer 列对齐结果 vs 条目正文声明的影响版本
                declared = {v.lower() for v in mx.VERSION_IN_TEXT_RE.findall(b.text)}
                row = matrix.get(pending.upper())
                if row and declared != row.affected_versions:
                    stats.version_mismatch += 1
                    log.warning("[%s] %s 版本矩阵 %s 与正文影响版本 %s 不一致", chip, pending,
                                sorted(row.affected_versions), sorted(declared))
                flush_pending(b.page)
    flush_pending(w.page or 1)
    return w.text(), stats


# =============================================================================
# 解析入口
# =============================================================================
@dataclass
class ParseResult:
    pdf_path: Path
    doc_id: str
    chip_model: str
    md_path: Path
    pdf_sha256: str
    pages: int = 0
    seconds: float = 0.0
    status: str = "parsed"  # parsed | cached | skipped | failed
    stats: dict[str, int] = field(default_factory=dict)
    error: str = ""  # status == failed 时的失败原因


class DoclingParser:
    def __init__(self, settings: Optional[Settings] = None, use_cache: bool = True) -> None:
        self.settings = settings or get_settings()
        self.use_cache = use_cache
        self._converter: Any = None
        self.docling_version = pkg_version("docling")

    # ---- Docling ----
    def _get_converter(self) -> Any:
        if self._converter is None:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import (
                AcceleratorOptions,
                PdfPipelineOptions,
                TableFormerMode,
            )
            from docling.document_converter import DocumentConverter, PdfFormatOption

            opts = PdfPipelineOptions()
            opts.do_ocr = False  # 官方数字版 PDF 自带文本层
            opts.do_table_structure = True
            opts.table_structure_options.mode = TableFormerMode.ACCURATE
            opts.table_structure_options.do_cell_matching = True
            opts.generate_page_images = False
            opts.accelerator_options = AcceleratorOptions(num_threads=self.settings.docling_num_threads, device="cpu")
            self._converter = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
            )
        return self._converter

    def _cache_path(self, pdf_sha: str) -> Path:
        return self.settings.docling_cache_dir / f"{pdf_sha[:24]}-docling{self.docling_version}.json"

    def load_document(self, pdf_path: Path, pdf_sha: str) -> tuple["DoclingDocument", bool]:
        """返回 (DoclingDocument, 是否命中缓存)。"""
        from docling_core.types.doc import DoclingDocument

        cache = self._cache_path(pdf_sha)
        if self.use_cache and cache.exists():
            return DoclingDocument.load_from_json(cache), True
        result = self._get_converter().convert(str(pdf_path))
        doc = result.document
        cache.parent.mkdir(parents=True, exist_ok=True)
        doc.save_as_json(cache)
        return doc, False

    # ---- 单文档 ----
    def parse(self, pdf_path: Path, force: bool = False) -> ParseResult:
        t0 = time.perf_counter()
        pdf_path = Path(pdf_path)
        chip = mx.chip_model_from_filename(pdf_path)
        if chip is None:
            raise ValueError(f"{pdf_path.name}: 文件名中无法识别芯片型号")
        doc_id = mx.doc_id_for(chip)
        md_path = self.settings.md_git_repo_dir / f"{doc_id}.md"
        pdf_sha = sha256_file(pdf_path)
        result = ParseResult(pdf_path, doc_id, chip, md_path, pdf_sha)

        if not force and md_path.exists():
            meta = read_doc_meta(md_path.read_text(encoding="utf-8"))
            if meta.get("pdf_sha256") == pdf_sha and meta.get("renderer") == RENDERER_VERSION:
                result.status, result.pages = "skipped", int(meta.get("page_count", 0))
                result.seconds = time.perf_counter() - t0
                return result

        doc, cached = self.load_document(pdf_path, pdf_sha)
        head_text = " ".join(getattr(it, "text", "") for it, _ in doc.iterate_items(page_no=1))
        chip = mx.resolve_chip_model(pdf_path, head_text)  # 文件名与正文交叉校验
        meta: dict[str, Any] = {
            "doc_id": doc_id,
            "chip_model": chip,
            "source_pdf": pdf_path.name,
            "pdf_sha256": pdf_sha,
            "page_count": len(doc.pages),
            "parser": f"docling {self.docling_version}",
            "renderer": RENDERER_VERSION,
        }
        markdown, stats = render_markdown(doc, chip=chip, meta=meta)
        from src.ingestion.chunker import parse_markdown  # 局部导入：chunker 依赖本模块，避免循环导入
        if not parse_markdown(markdown).parents:
            # 写入前拦截：空壳 Markdown 一旦进入仓库，之后的每次同步都会失败
            raise ValueError("PDF 未解析出任何勘误条目（文件可能已损坏，或不是勘误表文档）")
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(markdown, encoding="utf-8", newline="\n")

        result.status = "cached" if cached else "parsed"
        result.pages = len(doc.pages)
        result.stats = stats.__dict__.copy()
        result.seconds = time.perf_counter() - t0
        return result

    # ---- 批量 ----
    def parse_all(self, only: Optional[set[str]] = None, force: bool = False) -> list[ParseResult]:
        pdfs = sorted(self.settings.raw_pdf_dir.glob("*.pdf"))
        if not pdfs:
            raise FileNotFoundError(f"{self.settings.raw_pdf_dir} 下没有 PDF")
        results = []
        for pdf in pdfs:
            chip = mx.chip_model_from_filename(pdf)
            if only and (chip is None or chip not in only):
                continue
            try:
                res = self.parse(pdf, force=force)
            except Exception as exc:  # noqa: BLE001 - 单份解析失败不中断其他文档，库里保留其旧版本
                doc_id = mx.doc_id_for(chip) if chip else pdf.stem
                res = ParseResult(pdf_path=pdf, doc_id=doc_id, chip_model=chip or "-", pdf_sha256="",
                                  md_path=self.settings.md_git_repo_dir / f"{doc_id}.md", status="failed",
                                  error=f"{type(exc).__name__}: {exc}")
                log.error("[%s] %s 解析失败: %s", res.chip_model, pdf.name, res.error)
            log.info("[%s] %-18s %-7s pages=%-3d %.1fs %s", res.chip_model, res.doc_id, res.status,
                     res.pages, res.seconds, res.stats or "")
            results.append(res)
        return results
