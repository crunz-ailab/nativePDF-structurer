"""将已经完成阅读顺序排序的页面原子格式化为稳定Markdown块。

模块输出标题、
图题、文字行、视觉原子和主题分隔线；它不读取PDF几何，也不调整元素顺序。

关键不变量:
    非文本原子独占段落；``---`` 前后使用块级空行；同一阅读行的文本按稳定
    硬换行规则或可选自然段落重排规则输出。

Format ordered page atoms as stable Markdown blocks.

Consumes atoms whose reading order is already determined and emits headings,
captions, text rows, visual atoms, and thematic separators. This module does
not inspect PDF geometry or change element ordering.
"""

from __future__ import annotations

from collections import defaultdict
import re
import statistics

from .text_normalization import (
    escape_markdown_inline_html,
    escape_markdown_text_line,
)


_LIST_START_RE = re.compile(
    r"^(?:[•●○▪■□◆◇➢·\-*+]\s|\d+[.)、]\s|[（(]\d+[)）])"
)
_TOC_LEADER_RE = re.compile(r"(?:\.\s*){3,}\d+\s*$")
_TERMINAL_PUNCT_RE = re.compile(r"[。！？.!?：:；;]$")


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3000 <= code <= 0x303F
        or 0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0xFF00 <= code <= 0xFFEF
    )


def _join_paragraph_fragments(left: str, right: str) -> str:
    if not left:
        return right
    if not right:
        return left
    if (
        len(left) >= 2
        and left[-1] == "-"
        and left[-2].islower()
        and right[0].islower()
    ):
        return f"{left[:-1]}{right}"
    if _is_cjk_char(left[-1]) and _is_cjk_char(right[0]):
        return f"{left}{right}"
    return f"{left} {right}"


def _row_bbox(elements: list[dict]) -> tuple[float, float, float, float] | None:
    boxes = []
    for element in elements:
        raw = element.get("gaptree_bbox") or element.get("bbox")
        if raw is None:
            continue
        try:
            x0, y0, x1, y1 = (float(v) for v in raw)
        except (TypeError, ValueError):
            continue
        boxes.append((x0, y0, x1, y1))
    if not boxes:
        return None
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _row_font_size(elements: list[dict]) -> float | None:
    sizes = [
        float(element["effective_font_size"])
        for element in elements
        if element.get("effective_font_size")
    ]
    return statistics.median(sizes) if sizes else None


def _should_merge_paragraph_rows(
    prev_item: dict,
    next_item: dict,
    *,
    median_line_height: float,
    reference_width_by_node: dict[int | None, float],
) -> bool:
    if prev_item["kind"] != "text" or next_item["kind"] != "text":
        return False
    prev_node = prev_item["node_index"]
    next_node = next_item["node_index"]
    if prev_node is not None and next_node is not None and prev_node != next_node:
        return False

    prev_text = prev_item["text"]
    next_text = next_item["text"]
    if _LIST_START_RE.match(next_text):
        return False
    if _TOC_LEADER_RE.search(prev_text) or _TOC_LEADER_RE.search(next_text):
        return False

    prev_size = prev_item["font_size"]
    next_size = next_item["font_size"]
    if (
        prev_size is not None
        and next_size is not None
        and abs(prev_size - next_size) > 1.0
    ):
        return False

    prev_bbox = prev_item["bbox"]
    next_bbox = next_item["bbox"]
    if prev_bbox is None or next_bbox is None:
        return False

    vertical_gap = next_bbox[1] - prev_bbox[3]
    if vertical_gap < -median_line_height * 0.5:
        return False
    if vertical_gap > max(median_line_height * 0.75, 4.0):
        return False

    # If the previous line ends with terminal punctuation and is noticeably
    # shorter than the node's normal line width, treat it as end-of-paragraph.
    prev_width = prev_bbox[2] - prev_bbox[0]
    ref_width = reference_width_by_node.get(prev_node, 0.0)
    if (
        _TERMINAL_PUNCT_RE.search(prev_text)
        and ref_width > 0
        and prev_width < ref_width * 0.82
    ):
        return False

    # Short standalone labels (much narrower than column width) should not
    # swallow the following paragraph unless they are clearly wrapped lines.
    if (
        ref_width > 0
        and prev_width < ref_width * 0.45
        and not _LIST_START_RE.match(prev_text)
        and (next_bbox[2] - next_bbox[0]) > prev_width * 1.4
    ):
        return False

    return True


def format_sorted_lines_as_markdown(
    sorted_lines: list[dict],
    *,
    reflow_paragraphs: bool = False,
) -> str:
    """将排序后的文本行生成 Markdown。

    同一虚拟阅读行里的多个块以空格拼接；默认每个逻辑阅读行使用 Markdown
    硬换行，启用 ``reflow_paragraphs`` 时按几何间距与标点合并自然段落。
    """
    if not sorted_lines:
        return ""

    rows: dict[int, list[dict]] = defaultdict(list)

    for line in sorted_lines:
        rows[line["virtual_row_index"]].append(line)

    output_items: list[dict] = []

    for row_index in sorted(rows):
        row_elements = rows[row_index]
        figure_caption_elements = [
            element
            for element in row_elements
            if element.get("kind", "text") == "text"
            and element.get("figure_role") == "figure_caption"
        ]
        if (
            len(row_elements) == 1
            and len(figure_caption_elements) == 1
        ):
            caption_text = " ".join(
                figure_caption_elements[0].get("text", "").split()
            ).strip()
            if caption_text:
                escaped_caption = escape_markdown_inline_html(caption_text)
                output_items.append(
                    {
                        "kind": "caption",
                        "text": f"**{escaped_caption}**",
                        "bbox": _row_bbox(row_elements),
                        "node_index": row_elements[0].get("gaptree_node_index"),
                        "font_size": _row_font_size(row_elements),
                    }
                )
                continue

        row_heading_elements = [
            element
            for element in row_elements
            if element.get("kind", "text") == "text"
            and element.get("heading_level")
        ]
        if (
            len(row_elements) == 1
            and len(row_heading_elements) == 1
        ):
            heading_element = row_heading_elements[0]
            heading_level = int(
                heading_element["heading_level"]
            )
            heading_text = " ".join(
                str(
                    heading_element.get(
                        "heading_text_override",
                        heading_element["text"],
                    )
                ).split()
            ).strip()
            if heading_text:
                escaped_heading = escape_markdown_inline_html(heading_text)
                output_items.append(
                    {
                        "kind": "heading",
                        "text": f"{'#' * heading_level} {escaped_heading}",
                        "bbox": _row_bbox(row_elements),
                        "node_index": heading_element.get("gaptree_node_index"),
                        "font_size": _row_font_size(row_elements),
                    }
                )
                continue

        text_buffer: list[str] = []
        text_elements: list[dict] = []

        for element in row_elements:
            if element.get("kind", "text") != "text":
                buffered_text = " ".join(text_buffer).strip()
                if buffered_text:
                    output_items.append(
                        {
                            "kind": "text",
                            "text": escape_markdown_text_line(
                                buffered_text,
                                in_visual_quote=False,
                            ),
                            "bbox": _row_bbox(text_elements),
                            "node_index": text_elements[0].get(
                                "gaptree_node_index"
                            ),
                            "font_size": _row_font_size(text_elements),
                        }
                    )
                text_buffer = []
                text_elements = []
                if element.get("kind") == "text_separator":
                    output_items.append(
                        {
                            "kind": "separator",
                            "text": "---",
                            "bbox": _row_bbox([element]),
                            "node_index": element.get("gaptree_node_index"),
                            "font_size": None,
                        }
                    )
                else:
                    output_items.append(
                        {
                            "kind": "non_text",
                            "text": element["text"],
                            "bbox": _row_bbox([element]),
                            "node_index": element.get("gaptree_node_index"),
                            "font_size": None,
                        }
                    )
                continue

            text_buffer.append(element["text"])
            text_elements.append(element)

        buffered_text = " ".join(text_buffer).strip()
        if buffered_text:
            output_items.append(
                {
                    "kind": "text",
                    "text": escape_markdown_text_line(
                        buffered_text,
                        in_visual_quote=False,
                    ),
                    "bbox": _row_bbox(text_elements),
                    "node_index": text_elements[0].get("gaptree_node_index"),
                    "font_size": _row_font_size(text_elements),
                }
            )

    if not reflow_paragraphs:
        markdown_blocks: list[str] = []
        current_text_rows: list[str] = []

        for item in output_items:
            if item["kind"] == "separator":
                if current_text_rows:
                    markdown_blocks.append(
                        "  \n".join(current_text_rows)
                    )
                    current_text_rows = []
                if not markdown_blocks or markdown_blocks[-1] != "---":
                    markdown_blocks.append("---")
                continue
            current_text_rows.append(item["text"])

        if current_text_rows:
            markdown_blocks.append("  \n".join(current_text_rows))

        return "\n\n".join(markdown_blocks)

    text_heights = [
        item["bbox"][3] - item["bbox"][1]
        for item in output_items
        if item["kind"] == "text"
        and item["bbox"] is not None
        and item["bbox"][3] > item["bbox"][1]
    ]
    median_line_height = (
        statistics.median(text_heights) if text_heights else 10.0
    )
    widths_by_node: dict[int | None, list[float]] = defaultdict(list)
    for item in output_items:
        if item["kind"] == "text" and item["bbox"] is not None:
            widths_by_node[item["node_index"]].append(
                item["bbox"][2] - item["bbox"][0]
            )
    reference_width_by_node = {
        node_index: sorted(widths)[int(len(widths) * 0.75)]
        for node_index, widths in widths_by_node.items()
        if widths
    }

    markdown_blocks = []
    current_paragraph_text: str | None = None
    last_text_item: dict | None = None

    def flush_paragraph() -> None:
        nonlocal current_paragraph_text, last_text_item
        if current_paragraph_text:
            markdown_blocks.append(current_paragraph_text)
        current_paragraph_text = None
        last_text_item = None

    for item in output_items:
        kind = item["kind"]
        if kind == "separator":
            flush_paragraph()
            if not markdown_blocks or markdown_blocks[-1] != "---":
                markdown_blocks.append("---")
            continue
        if kind != "text":
            flush_paragraph()
            markdown_blocks.append(item["text"])
            continue

        if last_text_item is not None and _should_merge_paragraph_rows(
            last_text_item,
            item,
            median_line_height=median_line_height,
            reference_width_by_node=reference_width_by_node,
        ):
            current_paragraph_text = _join_paragraph_fragments(
                current_paragraph_text or "",
                item["text"],
            )
            last_text_item = item
        else:
            flush_paragraph()
            current_paragraph_text = item["text"]
            last_text_item = item

    flush_paragraph()
    return "\n\n".join(markdown_blocks)
