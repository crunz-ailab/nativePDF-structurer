"""检测数字原生PDF中重复出现的页眉与页尾结构。

本模块结合全书确定性分层奇偶配对采样、页面尺寸分桶、奇偶页分桶与灰色地带
自适应二次补采，从原生图片、合并后的矢量drawing以及受控的页边重复原生文字
/顺序页码中学习文档级页眉与页尾模板，并返回确认排除带、矢量drawing索引及
图片bbox审计记录。

处理流程:
    1. 按页面尺寸分桶并执行全书确定性分层奇偶配对采样（单次加载页面并复用
       ``page_dict`` 与 ``drawings_cache``）。
    2. 对页眉与页尾对称提取完整落入页边带内的原生图片与矢量drawing，排除背景
       图框并合并同基线相邻矢量碎片，记录外侧页边偏移以支持双面镜像。
    3. 独立学习图形模板与低字号重复文字/顺序页码模板；支持全页与奇偶页分桶
       支持度，必要时对灰色区间执行确定性二次补采。
    4. 对单对象页眉施加严格页边高度与非标题横幅护栏，防止误伤目录/产品标题。
    5. 逐页匹配并返回排除矩形（文字模板在同行混有正文时自动退化为紧致行框）、
       确认移除的drawing索引与图片bbox审计信息。

关键不变量:
    * 采样基于整份文档保持确定性一致，与 ``--pages`` 子区间及 ``--workers`` 无关。
    * 页眉与页尾模板独立启用，支持度硬下限默认不低于 3 页（防止短文档误判）。
    * 不执行OCR、VLM或机器学习推理。

Detect repeated header and footer structures in digital-native PDFs.

This module combines whole-document deterministic stratified odd/even pair
sampling, page-size bucketing, parity bucketing, and deterministic gray-zone
second-pass top-up sampling to learn document-level header and footer templates
from native images, merged vector drawings, and guarded repeated edge text or
sequential page numbers.

Processing flow:
    1. Bucket document pages by rounded size and draw deterministic stratified
       adjacent odd/even sample pairs (loading each sampled page once and
       reusing ``page_dict`` and ``drawings_cache``).
    2. Symmetrically extract images and vector drawings fully enclosed in the
       header/footer edge bands, drop page-sized backgrounds, merge adjacent
       same-baseline drawing fragments, and record outer-edge offsets for
       mirrored duplex layouts.
    3. Learn graphic templates and small-font repeated text / sequential
       page-number templates independently, with full-document and odd/even
       parity support and optional deterministic gray-zone second-pass top-up.
    4. Guard single-object graphic headers with a strict edge ratio and
       non-title-banner text checks so catalog/product banners stay intact.
    5. Match each page and return exclusion rectangles (tight line boxes when
       co-row non-template body text is present), exact drawing indices, and
       confirmed image bounding boxes for audit and selective filtering.

Key invariants:
    * Sampling is deterministic across the whole document regardless of
      ``--pages`` slicing or ``--workers`` count.
    * Header and footer templates are enabled independently with a default
      minimum support floor of 3 pages to avoid short-document false positives.
    * Performs no OCR, VLM, or ML inference.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable

import pymupdf as fitz

from .geometry import rect_area
from .text_normalization import normalize_cjk_radicals
from .visual_assets import extract_source_image_blocks

DEFAULT_MAX_SAMPLE_PAGES = 24
DEFAULT_MIN_PAGE_SUPPORT_FLOOR = 3
DEFAULT_SINGLE_OBJECT_HEADER_MAX_PAGE_RATIO = 0.09
DEFAULT_PARITY_MIN_SUPPORT_RATIO = 0.70
DEFAULT_ADAPTIVE_SECOND_PASS_MAX_EXTRA = 12
DEFAULT_TEXT_EDGE_PAGE_RATIO_BY_EDGE: dict[str, float] = {
    "header": 0.08,
    "footer": 0.10,
}

_MAX_TEXT_TEMPLATE_CHARS = 120
_TEXT_LINE_MAX_BODY_FONT_RATIO = 1.15
_TEXT_LINE_MAX_BODY_FONT_DELTA = 1.0
_SINGLE_HEADER_SMALL_FONT_RATIO = 1.25
_SINGLE_HEADER_SMALL_FONT_DELTA = 1.5
_SINGLE_HEADER_ANCHOR_MIN_WIDTH_RATIO = 0.40
_MASKED_TEXT_MIN_SUPPORT_RATIO = 0.55

_WHITESPACE_RE = re.compile(r"\s+")
_INTEGER_TOKEN_RE = re.compile(r"\d+")
_ALPHA_OR_CJK_RE = re.compile(r"[A-Za-z\u3400-\u9fff\uf900-\ufaff]")
_DECOR_CLASS = r"[\s\-—–─━_=•·|/\\()\[\]{}]*"
_STANDALONE_PAGE_NUMBER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"^{_DECOR_CLASS}(?:page|p\.?)\s*(\d{{1,4}})"
        rf"(?:\s*(?:/|of)\s*\d{{1,4}})?{_DECOR_CLASS}$",
        re.IGNORECASE,
    ),
    re.compile(
        rf"^{_DECOR_CLASS}第\s*(\d{{1,4}})\s*页"
        rf"(?:\s*[/|]\s*(?:共\s*)?\d{{1,4}}\s*页)?{_DECOR_CLASS}$"
    ),
    re.compile(
        rf"^{_DECOR_CLASS}(\d{{1,4}})\s*/\s*\d{{1,4}}{_DECOR_CLASS}$"
    ),
    re.compile(rf"^{_DECOR_CLASS}(\d{{1,4}}){_DECOR_CLASS}$"),
)
_STANDALONE_ROMAN_PAGE_NUMBER_RE = re.compile(
    rf"^{_DECOR_CLASS}(?:(?:page|p\.?)\s*)?"
    rf"([xX]{{0,3}}(?:[iI][xXvV]|[vV]?[iI]{{0,3}})){_DECOR_CLASS}$"
)
_STANDALONE_CHAPTER_PAGE_NUMBER_RE = re.compile(
    rf"^{_DECOR_CLASS}(?:(?:page|p\.?)\s*)?"
    rf"([A-Za-z]|\d{{1,2}})\s*[-–—]\s*(\d{{1,4}}){_DECOR_CLASS}$"
)
_EMBEDDED_PAGE_NUMBER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:page|p\.?)\s*(\d{1,4})(?:\s*(?:/|of)\s*\d{1,4})?\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"第\s*(\d{1,4})\s*页(?:\s*[/|]\s*(?:共\s*)?\d{1,4}\s*页)?\s*$"
    ),
    re.compile(
        r"(?:[|•·—–─]\s*|\s{2,})(\d{1,4})(?:\s*/\s*\d{1,4})?\s*$"
    ),
    re.compile(
        r"^\s*(\d{1,4})(?:\s*/\s*\d{1,4})?(?:\s*[|•·—–─]|\s{2,})"
    ),
)
_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10}
_ROMAN_NUMERAL_TABLE: tuple[tuple[int, str], ...] = (
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
)
VALID_PAGE_NUMBER_OUTPUT_MODES = frozenset({"json", "field", "inline"})


def page_size_bucket_key(page_rect: fitz.Rect) -> str:
    """Return a canonical rounded ``WxH`` key for page-size bucketing.

    返回按整数点四舍五入后的页面尺寸分桶键 ``WxH``。
    """

    rect = fitz.Rect(page_rect).normalize()
    return f"{round(rect.width)}x{round(rect.height)}"


def _annotate_outer_edge_position(
    candidate: dict,
    page_rect: fitz.Rect,
) -> dict:
    bbox = fitz.Rect(candidate["bbox"]).normalize()
    left_edge_offset = bbox.x0 - page_rect.x0
    right_edge_offset = page_rect.x1 - bbox.x1
    outer_side = (
        "left" if left_edge_offset <= right_edge_offset else "right"
    )
    outer_offset = min(left_edge_offset, right_edge_offset)
    return {
        **candidate,
        "bbox": bbox,
        "height": bbox.height,
        "width": bbox.width,
        "x0": bbox.x0,
        "horizontal_position_mode": "outer_edge",
        "outer_side": outer_side,
        "outer_offset": outer_offset,
    }


def select_header_footer_sample_pages(
    page_numbers: list[int],
    *,
    max_sample_pages: int = DEFAULT_MAX_SAMPLE_PAGES,
    minimum_page_support_floor: int = DEFAULT_MIN_PAGE_SUPPORT_FLOOR,
    sample_start_page: int = 1,
    document_page_count: int | None = None,
    phase_offset: float = 0.5,
    exclude_pages: set[int] | None = None,
) -> list[int]:
    """Select deterministic stratified adjacent odd/even sample page pairs.

    在给定页码桶内执行确定性分层相邻奇偶配对采样。页数不足支持度下限时
    返回空列表；页数不超过采样预算时全量采样；超出预算时按层均匀抽取相
    邻两页 ``(eligible[i], eligible[i+1])``，天然兼顾奇偶双面页版式。
    """

    ordered = sorted({int(p) for p in page_numbers if int(p) >= 1})
    floor = max(1, int(minimum_page_support_floor))
    if len(ordered) < floor or max_sample_pages <= 0:
        return []

    eligible = list(ordered)
    trimmed = [p for p in eligible if p >= max(1, int(sample_start_page))]
    if (
        document_page_count is not None
        and document_page_count > 1
        and trimmed
        and trimmed[-1] == document_page_count
    ):
        candidate_trimmed = trimmed[:-1]
        if len(candidate_trimmed) >= max(floor, 3):
            trimmed = candidate_trimmed
    if len(trimmed) >= max(floor, 3):
        eligible = trimmed

    if exclude_pages:
        eligible = [p for p in eligible if p not in exclude_pages]
        if not eligible:
            return []

    if len(eligible) <= max_sample_pages:
        return eligible

    pair_count = max(1, max_sample_pages // 2)
    span = len(eligible) - 1
    selected: list[int] = []
    seen: set[int] = set()

    for stratum in range(pair_count):
        position = (stratum + phase_offset) * span / pair_count
        anchor_idx = max(0, min(int(position), len(eligible) - 2))
        for candidate_idx in (anchor_idx, anchor_idx + 1):
            page_no = eligible[candidate_idx]
            if page_no not in seen:
                seen.add(page_no)
                selected.append(page_no)

    if len(selected) < max_sample_pages:
        step = max(1, len(eligible) // max_sample_pages)
        for idx in range(0, len(eligible), step):
            page_no = eligible[idx]
            if page_no not in seen:
                seen.add(page_no)
                selected.append(page_no)
                if len(selected) >= max_sample_pages:
                    break

    return sorted(selected[:max_sample_pages])


def merge_edge_drawing_candidates(
    candidates: list[dict],
    page_rect: fitz.Rect,
    *,
    edge: str,
    height_tolerance_points: float,
    x_tolerance_points: float,
) -> list[dict]:
    """Merge adjacent same-baseline edge drawings into composite candidates.

    把页眉或页尾同基线的相邻 ``drawing`` 合并为可审计的复合候选，并为图片与
    矢量候选统一补充 ``outer_edge`` 外侧页边偏移，以支持双面镜像匹配。
    """

    if edge not in {"header", "footer"}:
        raise ValueError(f"unsupported edge: {edge}")

    drawing_candidates = [
        candidate
        for candidate in candidates
        if candidate["kind"] == "drawing"
    ]
    non_drawing_candidates = [
        _annotate_outer_edge_position(candidate, page_rect)
        for candidate in candidates
        if candidate["kind"] != "drawing"
    ]
    ordered_drawings = sorted(
        drawing_candidates,
        key=lambda candidate: (
            candidate["bbox"].x0,
            candidate["bbox"].y0,
            candidate["bbox"].x1,
        ),
    )
    groups: list[list[dict]] = []
    group_max_x1: list[float] = []

    for candidate in ordered_drawings:
        candidate_rect = fitz.Rect(candidate["bbox"]).normalize()
        if not groups:
            groups.append([candidate])
            group_max_x1.append(candidate_rect.x1)
            continue

        previous = groups[-1][-1]
        previous_rect = fitz.Rect(previous["bbox"]).normalize()
        horizontal_gap = max(
            0.0,
            candidate_rect.x0 - group_max_x1[-1],
        )
        same_baseline = (
            abs(
                candidate_rect.y0
                + candidate_rect.y1
                - previous_rect.y0
                - previous_rect.y1
            )
            / 2.0
            <= height_tolerance_points
        )
        similar_height = (
            abs(candidate_rect.height - previous_rect.height)
            <= height_tolerance_points
        )

        if (
            horizontal_gap <= x_tolerance_points
            and same_baseline
            and similar_height
        ):
            groups[-1].append(candidate)
            group_max_x1[-1] = max(group_max_x1[-1], candidate_rect.x1)
        else:
            groups.append([candidate])
            group_max_x1.append(candidate_rect.x1)

    merged_candidates: list[dict] = []

    for group in groups:
        group_rect = fitz.Rect(group[0]["bbox"]).normalize()

        for member in group[1:]:
            group_rect |= fitz.Rect(member["bbox"]).normalize()

        left_edge_offset = group_rect.x0 - page_rect.x0
        right_edge_offset = page_rect.x1 - group_rect.x1
        outer_side = (
            "left"
            if left_edge_offset <= right_edge_offset
            else "right"
        )
        outer_offset = min(left_edge_offset, right_edge_offset)
        edge_offset = (
            group_rect.y0 - page_rect.y0
            if edge == "header"
            else page_rect.y1 - group_rect.y1
        )
        member_indices = sorted(
            {
                int(index)
                for member in group
                for index in member.get(
                    "source_drawing_indices",
                    [member.get("source_drawing_index")],
                )
                if index is not None
            }
        )

        if len(group) == 1:
            content_signature = group[0]["content_signature"]
        else:
            width = max(group_rect.width, 1e-6)
            height = max(group_rect.height, 1e-6)
            signature_payload = {
                "member_count": len(group),
                "members": [
                    {
                        "signature": member["content_signature"],
                        "relative_bbox": [
                            round(
                                (member["bbox"].x0 - group_rect.x0) / width,
                                4,
                            ),
                            round(
                                (member["bbox"].y0 - group_rect.y0) / height,
                                4,
                            ),
                            round(
                                (member["bbox"].x1 - group_rect.x0) / width,
                                4,
                            ),
                            round(
                                (member["bbox"].y1 - group_rect.y0) / height,
                                4,
                            ),
                        ],
                    }
                    for member in group
                ],
            }
            content_signature = hashlib.sha256(
                json.dumps(
                    signature_payload,
                    ensure_ascii=True,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()

        merged_candidates.append(
            {
                "kind": "drawing",
                "bbox": group_rect,
                "content_signature": content_signature,
                "height": group_rect.height,
                "width": group_rect.width,
                "x0": group_rect.x0,
                "edge_offset": edge_offset,
                "source_drawing_index": (
                    member_indices[0]
                    if len(member_indices) == 1
                    else None
                ),
                "source_drawing_indices": member_indices,
                "composite_member_count": len(group),
                "horizontal_position_mode": "outer_edge",
                "outer_side": outer_side,
                "outer_offset": outer_offset,
            }
        )

    return [*non_drawing_candidates, *merged_candidates]


def merge_footer_drawing_candidates(
    candidates: list[dict],
    page_rect: fitz.Rect,
    *,
    height_tolerance_points: float,
    x_tolerance_points: float,
) -> list[dict]:
    """把页尾同基线的相邻drawing合并为可审计的复合候选。"""

    return merge_edge_drawing_candidates(
        candidates=candidates,
        page_rect=page_rect,
        edge="footer",
        height_tolerance_points=height_tolerance_points,
        x_tolerance_points=x_tolerance_points,
    )


def _rect_is_finite(rect: fitz.Rect) -> bool:
    return all(math.isfinite(value) for value in (rect.x0, rect.y0, rect.x1, rect.y1))


def extract_header_footer_candidates(
    page: fitz.Page,
    page_dict: dict,
    edge: str,
    drawings: list[dict],
    *,
    edge_page_ratio_by_edge: dict[str, float],
    edge_tolerance_points: float,
    candidate_count: int,
    max_background_area_page_ratio: float,
    image_content_signature: Callable[[bytes | None], str | None],
    drawing_content_signature: Callable[[dict], str],
    height_tolerance_points: float,
    x_tolerance_points: float,
    source_image_blocks: list[dict] | None = None,
) -> list[dict]:
    """提取页眉或页尾附近完整落入页边带的原生图片与矢量候选。"""

    if edge not in {"header", "footer"}:
        raise ValueError(f"unsupported edge: {edge}")

    page_rect = fitz.Rect(page.rect).normalize()
    edge_limit = page_rect.height * edge_page_ratio_by_edge[edge]
    page_area = rect_area(page_rect)
    candidates: list[dict] = []

    def candidate_edge_offset(bbox: fitz.Rect) -> float | None:
        if not _rect_is_finite(bbox):
            return None
        if bbox.width <= 0 and bbox.height <= 0:
            return None
        if edge == "header":
            edge_offset = bbox.y0 - page_rect.y0
            if edge_offset < -edge_tolerance_points or edge_offset > edge_limit:
                return None
            if bbox.y1 > page_rect.y0 + edge_limit + edge_tolerance_points:
                return None
            return edge_offset
        edge_offset = page_rect.y1 - bbox.y1
        if edge_offset < -edge_tolerance_points or edge_offset > edge_limit:
            return None
        if bbox.y0 < page_rect.y1 - edge_limit - edge_tolerance_points:
            return None
        return edge_offset

    def is_background_rect(bbox: fitz.Rect) -> bool:
        return (
            page_area > 0
            and rect_area(bbox) / page_area >= max_background_area_page_ratio
        )

    def add_candidate(
        kind: str,
        bbox: fitz.Rect,
        content_signature: str | None,
        source_drawing_index: int | None = None,
    ) -> None:
        if content_signature is None:
            return

        edge_offset = candidate_edge_offset(bbox)
        if edge_offset is None:
            return

        candidates.append(
            {
                "kind": kind,
                "bbox": bbox,
                "content_signature": content_signature,
                "height": bbox.height,
                "width": bbox.width,
                "x0": bbox.x0,
                "edge_offset": edge_offset,
                "source_drawing_index": source_drawing_index,
                "source_drawing_indices": (
                    [source_drawing_index]
                    if source_drawing_index is not None
                    else []
                ),
                "composite_member_count": 1,
            }
        )

    image_blocks = (
        source_image_blocks
        if source_image_blocks is not None
        else extract_source_image_blocks(page_dict)
    )
    for image in image_blocks:
        image_bbox = fitz.Rect(image["bbox"]).normalize()
        if is_background_rect(image_bbox):
            continue
        if candidate_edge_offset(image_bbox) is None:
            continue
        add_candidate(
            kind="image",
            bbox=image_bbox,
            content_signature=image_content_signature(
                image.get("image_bytes")
            ),
        )

    for drawing_index, drawing in enumerate(drawings):
        drawing_rect = fitz.Rect(drawing["rect"]).normalize()
        if drawing_rect.width <= 0 and drawing_rect.height <= 0:
            continue
        if is_background_rect(drawing_rect):
            continue
        if candidate_edge_offset(drawing_rect) is None:
            continue

        add_candidate(
            kind="drawing",
            bbox=drawing_rect,
            content_signature=drawing_content_signature(drawing),
            source_drawing_index=drawing_index,
        )

    prepared_candidates = merge_edge_drawing_candidates(
        candidates=candidates,
        page_rect=page_rect,
        edge=edge,
        height_tolerance_points=height_tolerance_points,
        x_tolerance_points=x_tolerance_points,
    )
    return sorted(
        prepared_candidates,
        key=lambda candidate: (
            candidate["edge_offset"],
            candidate["x0"],
            candidate["height"],
            candidate["kind"],
        ),
    )[:candidate_count]


def _normalize_edge_text(raw_text: str) -> str:
    return _WHITESPACE_RE.sub(
        " ", normalize_cjk_radicals(raw_text)
    ).strip()


def _roman_to_int(token: str) -> int | None:
    upper = token.upper()
    if not upper or len(upper) > 8:
        return None
    total = 0
    prev = 0
    for ch in reversed(upper):
        val = _ROMAN_VALUES.get(ch)
        if val is None:
            return None
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    if not (1 <= total <= 39):
        return None
    rem = total
    rebuilt: list[str] = []
    for unit, sym in _ROMAN_NUMERAL_TABLE:
        while rem >= unit:
            rebuilt.append(sym)
            rem -= unit
    if "".join(rebuilt) != upper:
        return None
    return total


def _parse_standalone_page_number_info(
    normalized_text: str,
) -> tuple[str, int, str] | None:
    """Return ``(series_key, numeric_value, display_label)`` if standalone."""

    if not normalized_text or len(normalized_text) > 24:
        return None
    for pattern in _STANDALONE_PAGE_NUMBER_PATTERNS:
        match = pattern.match(normalized_text)
        if match is not None:
            value = int(match.group(1))
            return ("arabic", value, str(value))
    chapter_match = _STANDALONE_CHAPTER_PAGE_NUMBER_RE.match(normalized_text)
    if chapter_match is not None:
        prefix = chapter_match.group(1)
        value = int(chapter_match.group(2))
        if value >= 1:
            return (f"chapter:{prefix.upper()}", value, f"{prefix}-{value}")
    roman_match = _STANDALONE_ROMAN_PAGE_NUMBER_RE.match(normalized_text)
    if roman_match is not None:
        token = roman_match.group(1)
        if token and (token.islower() or token.isupper()):
            roman_val = _roman_to_int(token)
            if roman_val is not None:
                return ("roman", roman_val, token)
    return None


def _parse_standalone_page_number(normalized_text: str) -> int | None:
    info = _parse_standalone_page_number_info(normalized_text)
    return info[1] if info is not None else None


def _extract_embedded_page_number(normalized_text: str) -> str | None:
    if not normalized_text:
        return None
    for pattern in _EMBEDDED_PAGE_NUMBER_PATTERNS:
        match = pattern.search(normalized_text)
        if match is not None:
            value = int(match.group(1))
            if not (1900 <= value <= 2099):
                return str(value)
    return None


def _mask_digits_template(normalized_text: str) -> str | None:
    if not _INTEGER_TOKEN_RE.search(normalized_text):
        return None
    if len(_ALPHA_OR_CJK_RE.findall(normalized_text)) < 2:
        return None
    return _INTEGER_TOKEN_RE.sub("<#>", normalized_text)


def _text_signature(mode: str, key: str) -> str:
    return hashlib.sha256(f"{mode}:{key}".encode("utf-8")).hexdigest()


def _extract_horizontal_page_text_lines(
    page_dict: dict,
    page_rect: fitz.Rect,
) -> list[dict]:
    lines: list[dict] = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            direction = line.get("dir", (1.0, 0.0))
            if (
                isinstance(direction, (tuple, list))
                and len(direction) >= 2
                and abs(float(direction[0])) < 0.9
            ):
                continue
            spans = line.get("spans", [])
            raw_text = "".join(str(span.get("text", "")) for span in spans)
            normalized_text = _normalize_edge_text(raw_text)
            if not normalized_text:
                continue
            bbox = fitz.Rect(line["bbox"]).normalize()
            if not _rect_is_finite(bbox):
                continue
            font_sizes = [
                float(span.get("size", 0.0))
                for span in spans
                if str(span.get("text", "")).strip()
                and float(span.get("size", 0.0)) > 0.0
            ]
            max_font_size = max(font_sizes, default=0.0)
            left_offset = bbox.x0 - page_rect.x0
            right_offset = page_rect.x1 - bbox.x1
            lines.append(
                {
                    "text": normalized_text,
                    "bbox": bbox,
                    "height": bbox.height,
                    "width": bbox.width,
                    "x0": bbox.x0,
                    "center_x": (bbox.x0 + bbox.x1) / 2.0,
                    "center_y": (bbox.y0 + bbox.y1) / 2.0,
                    "font_size": max_font_size,
                    "outer_side": (
                        "left" if left_offset <= right_offset else "right"
                    ),
                    "outer_offset": min(left_offset, right_offset),
                    "page_center_x": (page_rect.x0 + page_rect.x1) / 2.0,
                }
            )
    return lines


def _estimate_body_median_font_size(
    page_lines_list: list[tuple[fitz.Rect, list[dict]]],
) -> float:
    weighted_sizes: list[float] = []
    fallback_sizes: list[float] = []
    for page_rect, lines in page_lines_list:
        top_body = page_rect.y0 + page_rect.height * 0.12
        bot_body = page_rect.y1 - page_rect.height * 0.12
        for line in lines:
            fs = line["font_size"]
            if fs <= 0.0:
                continue
            rounded = round(fs, 1)
            fallback_sizes.append(rounded)
            if line["bbox"].y0 >= top_body and line["bbox"].y1 <= bot_body:
                weight = max(1, min(len(line["text"]), 40))
                weighted_sizes.extend([rounded] * weight)
    pool = weighted_sizes or fallback_sizes
    if not pool:
        return 10.0
    pool.sort()
    return pool[len(pool) // 2]


def _extract_edge_text_candidates(
    lines: list[dict],
    page_rect: fitz.Rect,
    *,
    edge: str,
    text_edge_ratio: float,
    edge_tolerance_points: float,
    max_font_size: float | None = None,
) -> list[dict]:
    edge_limit = page_rect.height * text_edge_ratio
    candidates: list[dict] = []

    for line in lines:
        text = line["text"]
        if len(text) > _MAX_TEXT_TEMPLATE_CHARS:
            continue
        if (
            max_font_size is not None
            and line["font_size"] > 0.0
            and line["font_size"] > max_font_size
        ):
            continue
        bbox = line["bbox"]
        if edge == "header":
            edge_offset = bbox.y0 - page_rect.y0
            if (
                edge_offset < -edge_tolerance_points
                or edge_offset > edge_limit
                or bbox.y1 > page_rect.y0 + edge_limit + edge_tolerance_points
            ):
                continue
        else:
            edge_offset = page_rect.y1 - bbox.y1
            if (
                edge_offset < -edge_tolerance_points
                or edge_offset > edge_limit
                or bbox.y0 < page_rect.y1 - edge_limit - edge_tolerance_points
            ):
                continue

        base = {
            "kind": "text",
            "bbox": bbox,
            "height": bbox.height,
            "width": bbox.width,
            "x0": bbox.x0,
            "center_x": line["center_x"],
            "page_center_x": line["page_center_x"],
            "edge_offset": edge_offset,
            "font_size": line["font_size"],
            "outer_side": line["outer_side"],
            "outer_offset": line["outer_offset"],
            "horizontal_position_mode": "text_edge",
            "source_drawing_index": None,
            "source_drawing_indices": [],
            "composite_member_count": 1,
            "raw_text": text,
        }
        page_num_info = _parse_standalone_page_number_info(text)
        if page_num_info is not None:
            series_key, page_num_value, page_num_label = page_num_info
            candidates.append(
                {
                    **base,
                    "text_match_mode": "page_number",
                    "text_template": "<PAGE_NUMBER>",
                    "page_number_series": series_key,
                    "page_number_value": page_num_value,
                    "page_number_label": page_num_label,
                    "content_signature": _text_signature(
                        "page_number", "<PAGE_NUMBER>"
                    ),
                }
            )
            continue

        if len(text) >= 2 and _ALPHA_OR_CJK_RE.search(text):
            candidates.append(
                {
                    **base,
                    "text_match_mode": "exact",
                    "text_template": text,
                    "page_number_value": None,
                    "content_signature": _text_signature("exact", text),
                }
            )
            masked = _mask_digits_template(text)
            if masked is not None:
                candidates.append(
                    {
                        **base,
                        "text_match_mode": "masked",
                        "text_template": masked,
                        "page_number_value": None,
                        "content_signature": _text_signature("masked", masked),
                    }
                )

    return candidates


def _text_candidates_match(
    first: dict,
    second: dict,
    *,
    height_tolerance_points: float,
    x_tolerance_points: float,
    edge_tolerance_points: float,
) -> bool:
    if (
        first.get("kind") != "text"
        or second.get("kind") != "text"
        or first.get("text_match_mode") != second.get("text_match_mode")
        or first.get("content_signature") != second.get("content_signature")
    ):
        return False
    if (
        abs(first["edge_offset"] - second["edge_offset"])
        > edge_tolerance_points
    ):
        return False
    font_tol = max(height_tolerance_points * 1.5, 1.5)
    if (
        first.get("font_size", 0.0) > 0.0
        and second.get("font_size", 0.0) > 0.0
        and abs(first["font_size"] - second["font_size"]) > font_tol
    ):
        return False
    if (
        abs(first["height"] - second["height"])
        > max(height_tolerance_points * 2.5, 3.0)
    ):
        return False

    pos_tol = max(x_tolerance_points * 2.0, 4.0)
    center_tol = max(x_tolerance_points * 3.0, 6.0)
    first_centered = (
        abs(first["center_x"] - first["page_center_x"]) <= center_tol
    )
    second_centered = (
        abs(second["center_x"] - second["page_center_x"]) <= center_tol
    )
    if first_centered and second_centered:
        return True
    if abs(first["x0"] - second["x0"]) <= pos_tol:
        return True
    if abs(first["outer_offset"] - second["outer_offset"]) <= pos_tol:
        return True
    return False


def _is_sequential_page_number_cluster(
    members: list[dict],
    minimum_support: int,
) -> bool:
    by_page: dict[int, tuple[str, int, str]] = {}
    for member in members:
        value = member.get("page_number_value")
        if value is not None:
            series = str(member.get("page_number_series", "arabic"))
            label = str(member.get("page_number_label", value))
            by_page[int(member["page_number"])] = (series, int(value), label)
    if len(by_page) < minimum_support:
        return False
    if len({item[2] for item in by_page.values()}) < minimum_support:
        return False
    ordered_pairs = sorted(by_page.items())
    if len(ordered_pairs) < 2:
        return False
    good_transitions = 0
    total_transitions = 0
    for (p_a, (s_a, v_a, _)), (p_b, (s_b, v_b, _)) in zip(
        ordered_pairs, ordered_pairs[1:]
    ):
        if s_a != s_b:
            continue
        total_transitions += 1
        delta_page = p_b - p_a
        delta_val = v_b - v_a
        if delta_val > 0 and abs(delta_val - delta_page) <= 2:
            good_transitions += 1
    if total_transitions == 0:
        return False
    return good_transitions / total_transitions >= 0.80


def _resolve_cluster_parity(
    member_pages: set[int],
    sample_pages: list[int],
    *,
    support_ratio: float,
    minimum_page_support_floor: int,
    enable_parity_buckets: bool,
) -> tuple[str | None, int, float]:
    """Return ``(parity, required_support, best_ratio)`` for a cluster."""

    floor = max(1, int(minimum_page_support_floor))
    total_count = len(sample_pages)
    if total_count == 0:
        return None, floor, 0.0
    all_required = max(floor, math.ceil(total_count * support_ratio))
    all_ratio = len(member_pages) / total_count
    parity_ratio_threshold = max(
        support_ratio, DEFAULT_PARITY_MIN_SUPPORT_RATIO
    )
    if enable_parity_buckets:
        odd_hits = sum(1 for p in member_pages if p % 2 == 1)
        even_hits = len(member_pages) - odd_hits
        odd_count = sum(1 for p in sample_pages if p % 2 == 1)
        even_count = total_count - odd_count
        if odd_hits > 0 and even_hits == 0 and odd_count >= floor:
            odd_required = max(
                floor, math.ceil(odd_count * parity_ratio_threshold)
            )
            if odd_hits >= odd_required:
                return "odd", odd_required, odd_hits / odd_count
        if even_hits > 0 and odd_hits == 0 and even_count >= floor:
            even_required = max(
                floor, math.ceil(even_count * parity_ratio_threshold)
            )
            if even_hits >= even_required:
                return "even", even_required, even_hits / even_count

    if len(member_pages) >= all_required:
        return "all", all_required, all_ratio

    best_ratio = all_ratio
    if not enable_parity_buckets:
        return None, all_required, best_ratio

    for parity_label, remainder in (("odd", 1), ("even", 0)):
        parity_samples = [p for p in sample_pages if p % 2 == remainder]
        if len(parity_samples) < floor:
            continue
        parity_hits = sum(1 for p in member_pages if p % 2 == remainder)
        parity_required = max(
            floor, math.ceil(len(parity_samples) * parity_ratio_threshold)
        )
        observed_ratio = parity_hits / len(parity_samples)
        best_ratio = max(best_ratio, observed_ratio)
        if parity_hits >= parity_required:
            return parity_label, parity_required, observed_ratio

    return None, all_required, best_ratio


def _template_matches_page_parity(
    template: dict,
    page_number: int | None,
) -> bool:
    parity = template.get("parity", "all")
    if page_number is None or parity == "all":
        return True
    if parity == "odd":
        return page_number % 2 == 1
    if parity == "even":
        return page_number % 2 == 0
    return True


def _single_object_header_passes_text_guard(
    cluster: dict,
    page_lines_by_number: dict[int, list[dict]],
    page_rect_by_number: dict[int, fitz.Rect],
    *,
    body_median_font_size: float,
    band_padding_points: float,
    strict_header_ratio: float,
    edge_tolerance_points: float,
) -> bool:
    """Reject deep/title-banner single header rules so catalog titles remain.

    对单对象页眉模板施加严格页边高度与非标题横幅校验，避免把产品目录标题
    下方的横线误判为可剔除的页眉带。
    """

    rep = cluster["representative"]
    rep_pages = sorted({int(m["page_number"]) for m in cluster["members"]})
    if not rep_pages:
        return False

    sample_rect = page_rect_by_number[rep_pages[0]]
    strict_limit = (
        sample_rect.y0
        + sample_rect.height * strict_header_ratio
        + edge_tolerance_points
    )
    if rep["bbox"].y1 > strict_limit:
        return False

    small_font_limit = max(
        body_median_font_size * _SINGLE_HEADER_SMALL_FONT_RATIO,
        body_median_font_size + _SINGLE_HEADER_SMALL_FONT_DELTA,
    )
    page_texts: list[str] = []
    line_counts: list[int] = []
    small_font_pages = 0

    for member in cluster["members"]:
        pno = int(member["page_number"])
        p_rect = page_rect_by_number[pno]
        band_y1 = min(
            p_rect.y1,
            float(member["bbox"].y1) + band_padding_points,
        )
        band = fitz.Rect(p_rect.x0, p_rect.y0, p_rect.x1, band_y1)
        inside_lines: list[dict] = []
        for line in page_lines_by_number.get(pno, []):
            line_rect = line["bbox"]
            area = rect_area(line_rect)
            if area <= 0.0:
                continue
            inter = line_rect & band
            if not inter.is_empty and rect_area(inter) / area >= 0.50:
                inside_lines.append(line)
        if not inside_lines:
            continue
        inside_lines.sort(key=lambda item: (round(item["bbox"].y0, 2), item["bbox"].x0))
        line_counts.append(len(inside_lines))
        max_fs = max((item["font_size"] for item in inside_lines), default=0.0)
        if max_fs <= small_font_limit:
            small_font_pages += 1
        page_texts.append(" | ".join(item["text"] for item in inside_lines))

    nonempty_count = len(page_texts)
    if nonempty_count < 2:
        return True

    if small_font_pages / nonempty_count >= 0.80:
        return True

    compact_pages = sum(1 for count in line_counts if count <= 2)
    if compact_pages / nonempty_count < 0.80:
        return False

    freq = Counter(page_texts)
    distinct_ratio = len(freq) / nonempty_count
    repeated_pages = sum(count for count in freq.values() if count >= 2)
    repeat_page_ratio = repeated_pages / nonempty_count
    max_freq = max(freq.values())
    required_max_freq = 3 if nonempty_count >= 8 else 2

    return (
        distinct_ratio <= 0.50
        and repeat_page_ratio >= 0.65
        and max_freq >= required_max_freq
    )


def header_footer_candidates_match(
    first: dict,
    second: dict,
    *,
    height_tolerance_points: float,
    x_tolerance_points: float,
    edge_tolerance_points: float,
) -> bool:
    """判断两个图片/矢量/文字候选是否为同一重复页眉或页尾对象。"""

    if first.get("kind") == "text" or second.get("kind") == "text":
        return _text_candidates_match(
            first,
            second,
            height_tolerance_points=height_tolerance_points,
            x_tolerance_points=x_tolerance_points,
            edge_tolerance_points=edge_tolerance_points,
        )

    uses_outer_edge_position = (
        first.get("horizontal_position_mode") == "outer_edge"
        and second.get("horizontal_position_mode") == "outer_edge"
    )
    horizontal_position_matches = (
        abs(first["outer_offset"] - second["outer_offset"])
        <= x_tolerance_points
        if uses_outer_edge_position
        else abs(first["x0"] - second["x0"]) <= x_tolerance_points
    )
    width_matches = (
        abs(first.get("width", 0.0) - second.get("width", 0.0))
        <= x_tolerance_points
        if uses_outer_edge_position
        else True
    )
    return (
        first["kind"] == second["kind"]
        and abs(first["height"] - second["height"])
        <= height_tolerance_points
        and horizontal_position_matches
        and width_matches
        and abs(first["edge_offset"] - second["edge_offset"])
        <= edge_tolerance_points
        and first["content_signature"] == second["content_signature"]
    )


def _empty_edge_template(
    *,
    sample_page_numbers: list[int] | None = None,
    minimum_page_support: int = 0,
    minimum_matched_objects: int = 0,
    page_size_key: str | None = None,
) -> dict:
    return {
        "enabled": False,
        "sample_page_numbers": list(sample_page_numbers or []),
        "minimum_page_support": minimum_page_support,
        "minimum_matched_objects": minimum_matched_objects,
        "cooccurring_pages": [],
        "templates": [],
        "text_templates": [],
        "text_cooccurring_pages": [],
        "page_size_key": page_size_key,
        "second_pass_added_pages": [],
    }


def _evaluate_bucket_templates(
    sample_page_numbers: list[int],
    detection_edges: list[str],
    graphic_candidates_by_edge: dict[str, dict[int, list[dict]]],
    text_lines_by_page: dict[int, list[dict]],
    page_rect_by_page: dict[int, fitz.Rect],
    *,
    page_size_key: str,
    candidate_count: int,
    minimum_matched_objects_by_edge: dict[str, int],
    minimum_support_ratio_by_edge: dict[str, float],
    minimum_page_support_floor: int,
    height_tolerance_points: float,
    x_tolerance_points: float,
    edge_tolerance_points: float,
    enable_text_templates: bool,
    text_edge_page_ratio_by_edge: dict[str, float],
    single_object_header_max_page_ratio: float,
    enable_parity_buckets: bool,
    band_padding_points: float,
) -> tuple[dict[str, dict], bool]:
    """Build edge templates for one page-size bucket and flag gray-zone edges."""

    floor = max(1, int(minimum_page_support_floor))
    body_median_fs = _estimate_body_median_font_size(
        [
            (page_rect_by_page[pno], text_lines_by_page.get(pno, []))
            for pno in sample_page_numbers
        ]
    )
    max_text_fs = max(
        body_median_fs * _TEXT_LINE_MAX_BODY_FONT_RATIO,
        body_median_fs + _TEXT_LINE_MAX_BODY_FONT_DELTA,
    )
    bucket_results: dict[str, dict] = {}
    needs_second_pass = False

    for edge in detection_edges:
        support_ratio = minimum_support_ratio_by_edge[edge]
        minimum_page_support = max(
            floor,
            math.ceil(len(sample_page_numbers) * support_ratio),
        )
        minimum_matched_objects = minimum_matched_objects_by_edge[edge]

        if len(sample_page_numbers) < floor:
            bucket_results[edge] = _empty_edge_template(
                sample_page_numbers=sample_page_numbers,
                minimum_page_support=minimum_page_support,
                minimum_matched_objects=minimum_matched_objects,
                page_size_key=page_size_key,
            )
            continue

        # 1. Cluster graphic candidates (drawings + images).
        clusters: list[dict] = []
        for page_number in sample_page_numbers:
            for candidate in graphic_candidates_by_edge[edge].get(
                page_number, []
            ):
                matching_cluster = next(
                    (
                        cluster
                        for cluster in clusters
                        if header_footer_candidates_match(
                            candidate,
                            cluster["representative"],
                            height_tolerance_points=height_tolerance_points,
                            x_tolerance_points=x_tolerance_points,
                            edge_tolerance_points=edge_tolerance_points,
                        )
                    ),
                    None,
                )
                if matching_cluster is None:
                    clusters.append(
                        {
                            "representative": candidate,
                            "members": [
                                {"page_number": page_number, **candidate}
                            ],
                        }
                    )
                    continue
                if any(
                    member["page_number"] == page_number
                    for member in matching_cluster["members"]
                ):
                    continue
                matching_cluster["members"].append(
                    {"page_number": page_number, **candidate}
                )

        stable_clusters: list[dict] = []
        best_subthreshold_ratio = 0.0
        for cluster in clusters:
            member_pages = {
                int(member["page_number"]) for member in cluster["members"]
            }
            parity, required_support, observed_ratio = _resolve_cluster_parity(
                member_pages,
                sample_page_numbers,
                support_ratio=support_ratio,
                minimum_page_support_floor=floor,
                enable_parity_buckets=enable_parity_buckets,
            )
            if parity is None:
                best_subthreshold_ratio = max(
                    best_subthreshold_ratio, observed_ratio
                )
                continue
            relevant_pages = sorted(
                p
                for p in member_pages
                if parity == "all"
                or (parity == "odd" and p % 2 == 1)
                or (parity == "even" and p % 2 == 0)
            )
            stable_clusters.append(
                {
                    **cluster,
                    "parity": parity,
                    "required_support": required_support,
                    "relevant_pages": relevant_pages,
                }
            )

        stable_clusters.sort(
            key=lambda cluster: (
                0 if cluster["parity"] == "all" else 1,
                -len(cluster["relevant_pages"]),
                cluster["representative"]["edge_offset"],
                cluster["representative"]["x0"],
            )
        )
        selected_clusters = stable_clusters[:candidate_count]

        def _compute_cooccurring(
            candidate_clusters: list[dict],
            req_objects: int,
        ) -> list[int]:
            page_match_counts: Counter = Counter()
            for cluster in candidate_clusters:
                for pno in cluster["relevant_pages"]:
                    page_match_counts[pno] += 1
            return sorted(
                pno
                for pno, count in page_match_counts.items()
                if count >= req_objects
            )

        effective_min_matched = minimum_matched_objects
        cooccurring_pages = _compute_cooccurring(
            selected_clusters, effective_min_matched
        )
        graphic_enabled = False
        if len(selected_clusters) >= effective_min_matched:
            # Either global co-occurrence meets minimum_page_support, or a
            # parity group meets its own parity support requirement.
            co_set = set(cooccurring_pages)
            co_parity, _, _ = _resolve_cluster_parity(
                co_set,
                sample_page_numbers,
                support_ratio=support_ratio,
                minimum_page_support_floor=floor,
                enable_parity_buckets=enable_parity_buckets,
            )
            graphic_enabled = co_parity is not None

        # Promote high-confidence single-object header inside strict top band.
        if (
            not graphic_enabled
            and edge == "header"
            and minimum_matched_objects > 1
            and selected_clusters
        ):
            guarded_clusters = [
                cluster
                for cluster in selected_clusters
                if _single_object_header_passes_text_guard(
                    cluster,
                    text_lines_by_page,
                    page_rect_by_page,
                    body_median_font_size=body_median_fs,
                    band_padding_points=band_padding_points,
                    strict_header_ratio=single_object_header_max_page_ratio,
                    edge_tolerance_points=edge_tolerance_points,
                )
            ]
            if guarded_clusters:
                selected_clusters = guarded_clusters[:candidate_count]
                effective_min_matched = 1
                cooccurring_pages = _compute_cooccurring(
                    selected_clusters, 1
                )
                co_parity, _, _ = _resolve_cluster_parity(
                    set(cooccurring_pages),
                    sample_page_numbers,
                    support_ratio=support_ratio,
                    minimum_page_support_floor=floor,
                    enable_parity_buckets=enable_parity_buckets,
                )
                graphic_enabled = co_parity is not None

        graphic_templates: list[dict] = []
        if graphic_enabled:
            for cluster in selected_clusters:
                rep = dict(cluster["representative"])
                rep["parity"] = cluster["parity"]
                if edge == "header" and effective_min_matched > 1:
                    sample_rect = page_rect_by_page[cluster["relevant_pages"][0]]
                    wide_or_composite = (
                        rep.get("width", 0.0)
                        >= sample_rect.width
                        * _SINGLE_HEADER_ANCHOR_MIN_WIDTH_RATIO
                        or int(rep.get("composite_member_count", 1)) >= 2
                    )
                    rep["allow_single_anchor_match"] = bool(
                        wide_or_composite
                        and _single_object_header_passes_text_guard(
                            cluster,
                            text_lines_by_page,
                            page_rect_by_page,
                            body_median_font_size=body_median_fs,
                            band_padding_points=band_padding_points,
                            strict_header_ratio=(
                                single_object_header_max_page_ratio
                            ),
                            edge_tolerance_points=edge_tolerance_points,
                        )
                    )
                graphic_templates.append(rep)

        # 2. Cluster guarded repeated edge text & sequential page numbers.
        text_templates: list[dict] = []
        text_cooccurring_pages: list[int] = []
        if enable_text_templates:
            text_clusters: list[dict] = []
            text_edge_ratio = text_edge_page_ratio_by_edge.get(
                edge, DEFAULT_TEXT_EDGE_PAGE_RATIO_BY_EDGE[edge]
            )
            for page_number in sample_page_numbers:
                page_text_candidates = _extract_edge_text_candidates(
                    text_lines_by_page.get(page_number, []),
                    page_rect_by_page[page_number],
                    edge=edge,
                    text_edge_ratio=text_edge_ratio,
                    edge_tolerance_points=edge_tolerance_points,
                    max_font_size=max_text_fs,
                )
                for candidate in page_text_candidates:
                    matching_cluster = next(
                        (
                            cluster
                            for cluster in text_clusters
                            if _text_candidates_match(
                                candidate,
                                cluster["representative"],
                                height_tolerance_points=height_tolerance_points,
                                x_tolerance_points=x_tolerance_points,
                                edge_tolerance_points=edge_tolerance_points,
                            )
                        ),
                        None,
                    )
                    if matching_cluster is None:
                        text_clusters.append(
                            {
                                "representative": candidate,
                                "members": [
                                    {"page_number": page_number, **candidate}
                                ],
                            }
                        )
                        continue
                    if any(
                        member["page_number"] == page_number
                        for member in matching_cluster["members"]
                    ):
                        continue
                    matching_cluster["members"].append(
                        {"page_number": page_number, **candidate}
                    )

            exact_covered_positions: list[tuple[float, str]] = []
            mode_order = {"exact": 0, "page_number": 1, "masked": 2}
            text_clusters.sort(
                key=lambda cluster: (
                    mode_order.get(
                        cluster["representative"]["text_match_mode"], 9
                    ),
                    -len({m["page_number"] for m in cluster["members"]}),
                    cluster["representative"]["edge_offset"],
                )
            )
            matched_text_pages: set[int] = set()
            for cluster in text_clusters:
                rep = cluster["representative"]
                mode = rep["text_match_mode"]
                cluster_support_ratio = (
                    max(support_ratio, _MASKED_TEXT_MIN_SUPPORT_RATIO)
                    if mode == "masked"
                    else support_ratio
                )
                member_pages = {
                    int(m["page_number"]) for m in cluster["members"]
                }
                parity, required_support, observed_ratio = (
                    _resolve_cluster_parity(
                        member_pages,
                        sample_page_numbers,
                        support_ratio=cluster_support_ratio,
                        minimum_page_support_floor=floor,
                        enable_parity_buckets=enable_parity_buckets,
                    )
                )
                if parity is None:
                    best_subthreshold_ratio = max(
                        best_subthreshold_ratio, observed_ratio
                    )
                    continue

                relevant_members = [
                    m
                    for m in cluster["members"]
                    if parity == "all"
                    or (parity == "odd" and int(m["page_number"]) % 2 == 1)
                    or (parity == "even" and int(m["page_number"]) % 2 == 0)
                ]
                if mode == "masked":
                    distinct_raw = {m["raw_text"] for m in relevant_members}
                    if len(distinct_raw) < 2:
                        continue
                    if any(
                        abs(rep["edge_offset"] - ex_offset)
                        <= edge_tolerance_points
                        and _mask_digits_template(ex_text)
                        == rep["text_template"]
                        for ex_offset, ex_text in exact_covered_positions
                    ):
                        continue
                elif mode == "page_number":
                    if not _is_sequential_page_number_cluster(
                        relevant_members, required_support
                    ):
                        continue
                elif mode == "exact":
                    exact_covered_positions.append(
                        (rep["edge_offset"], rep["text_template"])
                    )

                template_entry = dict(rep)
                template_entry["parity"] = parity
                template_entry["max_font_size"] = round(max_text_fs, 3)
                text_templates.append(template_entry)
                matched_text_pages.update(
                    int(m["page_number"]) for m in relevant_members
                )

            text_cooccurring_pages = sorted(matched_text_pages)

        edge_enabled = bool(graphic_enabled or text_templates)
        if not edge_enabled and (
            support_ratio * 0.65 <= best_subthreshold_ratio < support_ratio
        ):
            needs_second_pass = True

        combined_cooccurring = sorted(
            set(cooccurring_pages if graphic_enabled else []).union(
                text_cooccurring_pages
            )
        )
        bucket_results[edge] = {
            "enabled": edge_enabled,
            "sample_page_numbers": list(sample_page_numbers),
            "minimum_page_support": minimum_page_support,
            "minimum_matched_objects": effective_min_matched,
            "cooccurring_pages": combined_cooccurring,
            "templates": graphic_templates,
            "text_templates": text_templates,
            "text_cooccurring_pages": text_cooccurring_pages,
            "page_size_key": page_size_key,
            "body_median_font_size": round(body_median_fs, 3),
            "second_pass_added_pages": [],
        }

    return bucket_results, needs_second_pass


def build_header_footer_templates(
    document: fitz.Document,
    drawings_cache: dict[int, list[dict]],
    *,
    sample_start_page: int,
    sample_max_page: int,
    candidate_count: int,
    detect_footer: bool,
    minimum_matched_objects_by_edge: dict[str, int],
    minimum_support_ratio_by_edge: dict[str, float],
    edge_page_ratio_by_edge: dict[str, float],
    edge_tolerance_points: float,
    height_tolerance_points: float,
    x_tolerance_points: float,
    max_background_area_page_ratio: float,
    image_content_signature: Callable[[bytes | None], str | None],
    drawing_content_signature: Callable[[dict], str],
    max_sample_pages: int | None = None,
    minimum_page_support_floor: int = DEFAULT_MIN_PAGE_SUPPORT_FLOOR,
    enable_text_templates: bool = True,
    text_edge_page_ratio_by_edge: dict[str, float] | None = None,
    single_object_header_max_page_ratio: float = (
        DEFAULT_SINGLE_OBJECT_HEADER_MAX_PAGE_RATIO
    ),
    enable_parity_buckets: bool = True,
    enable_size_buckets: bool = True,
    adaptive_second_pass_max_extra: int = (
        DEFAULT_ADAPTIVE_SECOND_PASS_MAX_EXTRA
    ),
    band_padding_points: float = 2.0,
) -> dict[str, dict]:
    """从整份文档构建确定性的页眉、页尾图形与文字模板。

    Build deterministic whole-document header and footer templates grouped by
    rounded page size, using stratified adjacent odd/even pair sampling.
    """

    source_page_count = int(document.page_count)
    detection_edges = ["header", "footer"] if detect_footer else ["header"]
    resolved_max_samples = (
        int(max_sample_pages)
        if max_sample_pages is not None
        else max(
            DEFAULT_MAX_SAMPLE_PAGES,
            int(sample_max_page) - max(1, int(sample_start_page)) + 1,
        )
    )
    resolved_text_ratios = (
        dict(text_edge_page_ratio_by_edge)
        if text_edge_page_ratio_by_edge is not None
        else dict(DEFAULT_TEXT_EDGE_PAGE_RATIO_BY_EDGE)
    )
    floor = max(1, int(minimum_page_support_floor))

    if source_page_count <= 0:
        empty = {
            "header": _empty_edge_template(),
            "footer": _empty_edge_template(),
            "by_page_size": {},
            "sampling_strategy": "whole_document_stratified_pairs",
        }
        return empty

    # Bucket all document pages by rounded page size (metadata-only rect scan).
    pages_by_size: dict[str, list[int]] = defaultdict(list)
    if enable_size_buckets:
        for page_index in range(source_page_count):
            page = document.load_page(page_index)
            key = page_size_bucket_key(page.rect)
            pages_by_size[key].append(page_index + 1)
    else:
        first_rect = document.load_page(0).rect
        pages_by_size[page_size_bucket_key(first_rect)] = list(
            range(1, source_page_count + 1)
        )

    ordered_size_keys = sorted(
        pages_by_size,
        key=lambda key: (-len(pages_by_size[key]), key),
    )

    by_page_size: dict[str, dict[str, dict]] = {}

    for size_key in ordered_size_keys:
        bucket_pages = pages_by_size[size_key]
        sample_page_numbers = select_header_footer_sample_pages(
            bucket_pages,
            max_sample_pages=resolved_max_samples,
            minimum_page_support_floor=floor,
            sample_start_page=sample_start_page,
            document_page_count=source_page_count,
            phase_offset=0.5,
        )

        graphic_candidates_by_edge: dict[str, dict[int, list[dict]]] = {
            edge: {} for edge in detection_edges
        }
        text_lines_by_page: dict[int, list[dict]] = {}
        page_rect_by_page: dict[int, fitz.Rect] = {}

        def _load_sample_pages(target_pages: list[int]) -> None:
            for page_number in target_pages:
                if page_number in page_rect_by_page:
                    continue
                page = document.load_page(page_number - 1)
                page_rect = fitz.Rect(page.rect).normalize()
                page_rect_by_page[page_number] = page_rect
                page_dict = page.get_text("dict", sort=False)
                if page.number in drawings_cache:
                    page_drawings = drawings_cache[page.number]
                else:
                    page_drawings = page.get_drawings()
                    drawings_cache[page.number] = page_drawings
                source_images = extract_source_image_blocks(page_dict)
                text_lines_by_page[page_number] = (
                    _extract_horizontal_page_text_lines(page_dict, page_rect)
                )
                for edge in detection_edges:
                    graphic_candidates_by_edge[edge][page_number] = (
                        extract_header_footer_candidates(
                            page=page,
                            page_dict=page_dict,
                            edge=edge,
                            drawings=page_drawings,
                            edge_page_ratio_by_edge=edge_page_ratio_by_edge,
                            edge_tolerance_points=edge_tolerance_points,
                            candidate_count=candidate_count,
                            max_background_area_page_ratio=(
                                max_background_area_page_ratio
                            ),
                            image_content_signature=image_content_signature,
                            drawing_content_signature=drawing_content_signature,
                            height_tolerance_points=height_tolerance_points,
                            x_tolerance_points=x_tolerance_points,
                            source_image_blocks=source_images,
                        )
                    )

        _load_sample_pages(sample_page_numbers)
        bucket_results, needs_second_pass = _evaluate_bucket_templates(
            sample_page_numbers=sample_page_numbers,
            detection_edges=detection_edges,
            graphic_candidates_by_edge=graphic_candidates_by_edge,
            text_lines_by_page=text_lines_by_page,
            page_rect_by_page=page_rect_by_page,
            page_size_key=size_key,
            candidate_count=candidate_count,
            minimum_matched_objects_by_edge=minimum_matched_objects_by_edge,
            minimum_support_ratio_by_edge=minimum_support_ratio_by_edge,
            minimum_page_support_floor=floor,
            height_tolerance_points=height_tolerance_points,
            x_tolerance_points=x_tolerance_points,
            edge_tolerance_points=edge_tolerance_points,
            enable_text_templates=enable_text_templates,
            text_edge_page_ratio_by_edge=resolved_text_ratios,
            single_object_header_max_page_ratio=(
                single_object_header_max_page_ratio
            ),
            enable_parity_buckets=enable_parity_buckets,
            band_padding_points=band_padding_points,
        )

        # Deterministic gray-zone adaptive second pass when an edge sits near
        # threshold and unsampled pages remain in this size bucket.
        if (
            needs_second_pass
            and adaptive_second_pass_max_extra > 0
            and len(sample_page_numbers) < len(bucket_pages)
        ):
            extra_pages = select_header_footer_sample_pages(
                bucket_pages,
                max_sample_pages=adaptive_second_pass_max_extra,
                minimum_page_support_floor=1,
                sample_start_page=sample_start_page,
                document_page_count=source_page_count,
                phase_offset=0.0,
                exclude_pages=set(sample_page_numbers),
            )
            if extra_pages:
                _load_sample_pages(extra_pages)
                expanded_samples = sorted(
                    set(sample_page_numbers).union(extra_pages)
                )
                bucket_results, _ = _evaluate_bucket_templates(
                    sample_page_numbers=expanded_samples,
                    detection_edges=detection_edges,
                    graphic_candidates_by_edge=graphic_candidates_by_edge,
                    text_lines_by_page=text_lines_by_page,
                    page_rect_by_page=page_rect_by_page,
                    page_size_key=size_key,
                    candidate_count=candidate_count,
                    minimum_matched_objects_by_edge=(
                        minimum_matched_objects_by_edge
                    ),
                    minimum_support_ratio_by_edge=(
                        minimum_support_ratio_by_edge
                    ),
                    minimum_page_support_floor=floor,
                    height_tolerance_points=height_tolerance_points,
                    x_tolerance_points=x_tolerance_points,
                    edge_tolerance_points=edge_tolerance_points,
                    enable_text_templates=enable_text_templates,
                    text_edge_page_ratio_by_edge=resolved_text_ratios,
                    single_object_header_max_page_ratio=(
                        single_object_header_max_page_ratio
                    ),
                    enable_parity_buckets=enable_parity_buckets,
                    band_padding_points=band_padding_points,
                )
                for edge in detection_edges:
                    bucket_results[edge]["second_pass_added_pages"] = list(
                        extra_pages
                    )

        if not detect_footer:
            bucket_results["footer"] = _empty_edge_template(
                page_size_key=size_key
            )

        by_page_size[size_key] = bucket_results

    primary_key = ordered_size_keys[0]
    results: dict[str, dict] = {
        "header": by_page_size[primary_key]["header"],
        "footer": by_page_size[primary_key]["footer"],
        "by_page_size": by_page_size,
        "primary_page_size_key": primary_key,
        "page_size_counts": {
            key: len(pages_by_size[key]) for key in ordered_size_keys
        },
        "sampling_strategy": "whole_document_stratified_pairs",
    }
    return results


def _text_band_has_unrelated_body_text(
    proposed_band: fitz.Rect,
    all_lines: list[dict],
    matched_line_bboxes: list[fitz.Rect],
    matched_center_ys: list[float],
    *,
    height_tolerance_points: float,
) -> bool:
    baseline_tol = max(height_tolerance_points * 3.0, 4.0)
    for line in all_lines:
        line_rect = line["bbox"]
        area = rect_area(line_rect)
        if area <= 0.0:
            continue
        inter = line_rect & proposed_band
        if inter.is_empty or rect_area(inter) / area < 0.30:
            continue
        if any(
            not (line_rect & m_rect).is_empty
            and rect_area(line_rect & m_rect) / area >= 0.80
            for m_rect in matched_line_bboxes
        ):
            continue
        is_same_row_page_number = (
            _parse_standalone_page_number(line["text"]) is not None
            and any(
                abs(line["center_y"] - cy) <= baseline_tol
                for cy in matched_center_ys
            )
        )
        if is_same_row_page_number:
            continue
        return True
    return False


def _resolve_page_templates(
    templates: dict[str, dict],
    page_rect: fitz.Rect,
) -> tuple[dict[str, dict], str | None]:
    by_size = templates.get("by_page_size")
    if isinstance(by_size, dict) and by_size:
        size_key = page_size_bucket_key(page_rect)
        bucket = by_size.get(size_key)
        if bucket is None:
            return {}, size_key
        return bucket, size_key
    return templates, None


def detect_page_header_footer_bands(
    page: fitz.Page,
    page_dict: dict,
    templates: dict[str, dict],
    drawings: list[dict],
    *,
    detect_footer: bool,
    minimum_matched_objects_by_edge: dict[str, int],
    band_padding_points: float,
    edge_page_ratio_by_edge: dict[str, float],
    edge_tolerance_points: float,
    candidate_count: int,
    max_background_area_page_ratio: float,
    image_content_signature: Callable[[bytes | None], str | None],
    drawing_content_signature: Callable[[dict], str],
    height_tolerance_points: float,
    x_tolerance_points: float,
    page_number: int | None = None,
    text_edge_page_ratio_by_edge: dict[str, float] | None = None,
) -> tuple[list[fitz.Rect], dict]:
    """返回本页需要在后续图像、矢量、公式和文本流中排除的页眉/页尾带。"""

    page_rect = fitz.Rect(page.rect).normalize()
    if page_number is None:
        raw_page_index = getattr(page, "number", None)
        if isinstance(raw_page_index, int):
            page_number = raw_page_index + 1

    resolved_templates, size_key = _resolve_page_templates(templates, page_rect)
    resolved_text_ratios = (
        dict(text_edge_page_ratio_by_edge)
        if text_edge_page_ratio_by_edge is not None
        else dict(DEFAULT_TEXT_EDGE_PAGE_RATIO_BY_EDGE)
    )

    bands: list[fitz.Rect] = []
    record: dict[str, object] = {
        "page_size_key": size_key or page_size_bucket_key(page_rect),
        "printed_page_number": None,
        "printed_page_number_raw": None,
        "printed_page_number_edge": None,
        "printed_page_number_bbox": None,
        "printed_page_number_source": None,
        "printed_page_number_standalone": False,
        "header": {
            "matched_object_count": 0,
            "matched_text_count": 0,
            "band": None,
            "band_mode": None,
            "exclusion_rects": [],
            "matched_drawing_indices": [],
            "matched_drawing_bboxes": [],
            "matched_image_bboxes": [],
            "matched_texts": [],
            "matched_page_number": None,
        },
        "footer": {
            "matched_object_count": 0,
            "matched_text_count": 0,
            "band": None,
            "band_mode": None,
            "exclusion_rects": [],
            "matched_drawing_indices": [],
            "matched_drawing_bboxes": [],
            "matched_image_bboxes": [],
            "matched_texts": [],
            "matched_page_number": None,
        },
    }

    detection_edges = ["header", "footer"] if detect_footer else ["header"]
    source_image_blocks: list[dict] | None = None
    horizontal_text_lines: list[dict] | None = None

    for edge in detection_edges:
        edge_templates = resolved_templates.get(edge, {})
        if not edge_templates.get("enabled"):
            continue

        graphic_template_list = [
            template
            for template in edge_templates.get("templates", [])
            if _template_matches_page_parity(template, page_number)
        ]
        text_template_list = [
            template
            for template in edge_templates.get("text_templates", [])
            if _template_matches_page_parity(template, page_number)
        ]

        # 1. Match graphic templates.
        matched_graphic: list[dict] = []
        matched_template_refs: list[dict] = []
        if graphic_template_list:
            if source_image_blocks is None:
                source_image_blocks = extract_source_image_blocks(page_dict)
            candidates = extract_header_footer_candidates(
                page=page,
                page_dict=page_dict,
                edge=edge,
                drawings=drawings,
                edge_page_ratio_by_edge=edge_page_ratio_by_edge,
                edge_tolerance_points=edge_tolerance_points,
                candidate_count=candidate_count,
                max_background_area_page_ratio=max_background_area_page_ratio,
                image_content_signature=image_content_signature,
                drawing_content_signature=drawing_content_signature,
                height_tolerance_points=height_tolerance_points,
                x_tolerance_points=x_tolerance_points,
                source_image_blocks=source_image_blocks,
            )
            used_template_indices: set[int] = set()
            for candidate in candidates:
                for template_index, template in enumerate(
                    graphic_template_list
                ):
                    if template_index in used_template_indices:
                        continue
                    if header_footer_candidates_match(
                        candidate,
                        template,
                        height_tolerance_points=height_tolerance_points,
                        x_tolerance_points=x_tolerance_points,
                        edge_tolerance_points=edge_tolerance_points,
                    ):
                        matched_graphic.append(candidate)
                        matched_template_refs.append(template)
                        used_template_indices.add(template_index)
                        break

        minimum_matched_objects = int(
            edge_templates.get(
                "minimum_matched_objects",
                minimum_matched_objects_by_edge[edge],
            )
        )
        single_anchor_ok = (
            edge == "header"
            and len(matched_graphic) >= 1
            and any(
                bool(ref.get("allow_single_anchor_match"))
                for ref in matched_template_refs
            )
        )
        graphic_confirmed = (
            len(matched_graphic) >= minimum_matched_objects or single_anchor_ok
        )
        record[edge]["matched_object_count"] = len(matched_graphic)

        graphic_band: fitz.Rect | None = None
        if graphic_confirmed:
            matched_drawing_candidates = [
                candidate
                for candidate in matched_graphic
                if candidate["kind"] == "drawing"
                and candidate.get("source_drawing_indices")
            ]
            matched_image_candidates = [
                candidate
                for candidate in matched_graphic
                if candidate["kind"] == "image"
            ]
            record[edge]["matched_drawing_indices"] = sorted(
                {
                    int(index)
                    for candidate in matched_drawing_candidates
                    for index in candidate.get("source_drawing_indices", [])
                }
            )
            record[edge]["matched_drawing_bboxes"] = [
                [round(value, 3) for value in candidate["bbox"]]
                for candidate in matched_drawing_candidates
            ]
            record[edge]["matched_image_bboxes"] = [
                [round(value, 3) for value in candidate["bbox"]]
                for candidate in matched_image_candidates
            ]
            record[edge]["matched_composite_member_counts"] = [
                int(candidate.get("composite_member_count", 1))
                for candidate in matched_drawing_candidates
            ]
            record[edge]["matched_outer_sides"] = [
                candidate.get("outer_side")
                for candidate in matched_graphic
                if candidate.get("outer_side") is not None
            ]
            if edge == "header":
                graphic_band = fitz.Rect(
                    page_rect.x0,
                    page_rect.y0,
                    page_rect.x1,
                    min(
                        page_rect.y1,
                        max(c["bbox"].y1 for c in matched_graphic)
                        + band_padding_points,
                    ),
                )
            else:
                graphic_band = fitz.Rect(
                    page_rect.x0,
                    max(
                        page_rect.y0,
                        min(c["bbox"].y0 for c in matched_graphic)
                        - band_padding_points,
                    ),
                    page_rect.x1,
                    page_rect.y1,
                )

        # 2. Match guarded repeated edge text / page-number templates.
        matched_text_candidates: list[dict] = []
        if text_template_list:
            if horizontal_text_lines is None:
                horizontal_text_lines = _extract_horizontal_page_text_lines(
                    page_dict, page_rect
                )
            max_allowed_fs = max(
                (
                    float(t["max_font_size"])
                    for t in text_template_list
                    if t.get("max_font_size") is not None
                ),
                default=None,
            )
            text_candidates = _extract_edge_text_candidates(
                horizontal_text_lines,
                page_rect,
                edge=edge,
                text_edge_ratio=resolved_text_ratios.get(
                    edge, DEFAULT_TEXT_EDGE_PAGE_RATIO_BY_EDGE[edge]
                ),
                edge_tolerance_points=edge_tolerance_points,
                max_font_size=max_allowed_fs,
            )
            used_text_line_keys: set[tuple[float, float, float, float]] = set()
            for candidate in text_candidates:
                line_key = tuple(round(v, 3) for v in candidate["bbox"])
                if line_key in used_text_line_keys:
                    continue
                if any(
                    _text_candidates_match(
                        candidate,
                        template,
                        height_tolerance_points=height_tolerance_points,
                        x_tolerance_points=x_tolerance_points,
                        edge_tolerance_points=edge_tolerance_points,
                    )
                    for template in text_template_list
                ):
                    matched_text_candidates.append(candidate)
                    used_text_line_keys.add(line_key)

        record[edge]["matched_text_count"] = len(matched_text_candidates)
        record[edge]["matched_texts"] = [
            candidate["raw_text"] for candidate in matched_text_candidates
        ]

        edge_exclusion_rects: list[fitz.Rect] = []
        full_band = fitz.Rect(graphic_band) if graphic_band is not None else None
        band_mode: str | None = "graphic_full_width" if full_band is not None else None

        if matched_text_candidates:
            assert horizontal_text_lines is not None
            matched_bboxes = [c["bbox"] for c in matched_text_candidates]
            matched_center_ys = [
                (bbox.y0 + bbox.y1) / 2.0 for bbox in matched_bboxes
            ]
            if edge == "header":
                proposed_text_band = fitz.Rect(
                    page_rect.x0,
                    page_rect.y0,
                    page_rect.x1,
                    min(
                        page_rect.y1,
                        max(b.y1 for b in matched_bboxes) + band_padding_points,
                    ),
                )
            else:
                proposed_text_band = fitz.Rect(
                    page_rect.x0,
                    max(
                        page_rect.y0,
                        min(b.y0 for b in matched_bboxes) - band_padding_points,
                    ),
                    page_rect.x1,
                    page_rect.y1,
                )

            already_inside_graphic = (
                full_band is not None
                and all(full_band.contains(bbox) for bbox in matched_bboxes)
            )
            if not already_inside_graphic:
                has_unrelated = _text_band_has_unrelated_body_text(
                    proposed_text_band,
                    horizontal_text_lines,
                    matched_bboxes,
                    matched_center_ys,
                    height_tolerance_points=height_tolerance_points,
                )
                if not has_unrelated:
                    full_band = (
                        full_band | proposed_text_band
                        if full_band is not None
                        else proposed_text_band
                    )
                    band_mode = (
                        "graphic_and_text_full_width"
                        if graphic_band is not None
                        else "text_full_width"
                    )
                else:
                    for bbox in matched_bboxes:
                        tight = fitz.Rect(
                            max(page_rect.x0, bbox.x0 - band_padding_points),
                            max(page_rect.y0, bbox.y0 - band_padding_points),
                            min(page_rect.x1, bbox.x1 + band_padding_points),
                            min(page_rect.y1, bbox.y1 + band_padding_points),
                        )
                        edge_exclusion_rects.append(tight)
                    band_mode = (
                        "graphic_full_plus_tight_text"
                        if graphic_band is not None
                        else "text_tight_lines"
                    )

        if full_band is not None:
            edge_exclusion_rects.insert(0, full_band)

        if not edge_exclusion_rects:
            continue

        bands.extend(edge_exclusion_rects)
        summary_rect = fitz.Rect(edge_exclusion_rects[0])
        for extra_rect in edge_exclusion_rects[1:]:
            summary_rect |= extra_rect
        record[edge]["band"] = [round(value, 3) for value in summary_rect]
        record[edge]["band_mode"] = band_mode
        record[edge]["exclusion_rects"] = [
            [round(value, 3) for value in rect]
            for rect in edge_exclusion_rects
        ]

        # Identify the printed page number inside this confirmed edge band.
        page_number_entry: dict[str, object] | None = None
        template_pn_matches = [
            candidate
            for candidate in matched_text_candidates
            if candidate.get("text_match_mode") == "page_number"
        ]
        if template_pn_matches:
            chosen = template_pn_matches[0]
            page_number_entry = {
                "value": str(
                    chosen.get(
                        "page_number_label",
                        chosen.get("page_number_value", chosen["raw_text"]),
                    )
                ),
                "raw_text": chosen["raw_text"],
                "bbox": [round(value, 3) for value in chosen["bbox"]],
                "source": "template",
                "standalone": True,
            }
        elif full_band is not None:
            if horizontal_text_lines is None:
                horizontal_text_lines = _extract_horizontal_page_text_lines(
                    page_dict, page_rect
                )
            exact_bboxes = [
                c["bbox"]
                for c in matched_text_candidates
                if c.get("text_match_mode") == "exact"
            ]
            fallback_hits: list[tuple[dict, tuple[str, int, str]]] = []
            for line in horizontal_text_lines:
                line_rect = line["bbox"]
                area = rect_area(line_rect)
                if area <= 0.0:
                    continue
                inter = line_rect & full_band
                if inter.is_empty or rect_area(inter) / area < 0.50:
                    continue
                if any(
                    not (line_rect & ex_rect).is_empty
                    and rect_area(line_rect & ex_rect) / area >= 0.80
                    for ex_rect in exact_bboxes
                ):
                    continue
                info = _parse_standalone_page_number_info(line["text"])
                if info is None:
                    continue
                series_key, num_val, _ = info
                if series_key == "arabic" and 1900 <= num_val <= 2099:
                    continue
                fallback_hits.append((line, info))
            if len(fallback_hits) == 1:
                chosen_line, (_, _, label) = fallback_hits[0]
                page_number_entry = {
                    "value": label,
                    "raw_text": chosen_line["text"],
                    "bbox": [round(value, 3) for value in chosen_line["bbox"]],
                    "source": "band_fallback",
                    "standalone": True,
                }
        if page_number_entry is None:
            for candidate in matched_text_candidates:
                if candidate.get("text_match_mode") != "masked":
                    continue
                embedded = _extract_embedded_page_number(candidate["raw_text"])
                if embedded is not None:
                    page_number_entry = {
                        "value": embedded,
                        "raw_text": candidate["raw_text"],
                        "bbox": [
                            round(value, 3) for value in candidate["bbox"]
                        ],
                        "source": "masked_template",
                        "standalone": False,
                    }
                    break
        record[edge]["matched_page_number"] = page_number_entry

    # Prefer footer printed page number over header when both edges report one.
    for preferred_edge in ("footer", "header"):
        entry = record[preferred_edge].get("matched_page_number")
        if isinstance(entry, dict) and entry.get("value"):
            record["printed_page_number"] = entry["value"]
            record["printed_page_number_raw"] = entry["raw_text"]
            record["printed_page_number_edge"] = preferred_edge
            record["printed_page_number_bbox"] = entry["bbox"]
            record["printed_page_number_source"] = entry["source"]
            record["printed_page_number_standalone"] = bool(
                entry.get("standalone", True)
            )
            break

    return bands, record


def preserved_page_number_line_rects(
    header_footer_record: dict,
    page_rect: fitz.Rect,
    *,
    padding_points: float = 1.0,
) -> list[fitz.Rect]:
    """Return tight padded rects of standalone printed page-number lines.

    仅返回已识别的独立印刷页码行外框，供 ``page_number_output_mode='inline'``
    在文本重排阶段从页眉/页尾排除带中白名单放行。
    """

    normalized_page = fitz.Rect(page_rect).normalize()
    rects: list[fitz.Rect] = []
    for edge in ("footer", "header"):
        edge_record = header_footer_record.get(edge, {})
        entry = edge_record.get("matched_page_number")
        if not isinstance(entry, dict) or not entry.get("standalone", False):
            continue
        raw_bbox = entry.get("bbox")
        if not raw_bbox:
            continue
        rect = fitz.Rect(raw_bbox).normalize()
        padded = fitz.Rect(
            max(normalized_page.x0, rect.x0 - padding_points),
            max(normalized_page.y0, rect.y0 - padding_points),
            min(normalized_page.x1, rect.x1 + padding_points),
            min(normalized_page.y1, rect.y1 + padding_points),
        )
        if padded.width > 0 and padded.height > 0:
            rects.append(padded)
    return rects


def confirmed_header_footer_image_exclusion_rects(
    header_footer_record: dict,
    page_rect: fitz.Rect,
    *,
    padding_points: float = 1.0,
) -> list[fitz.Rect]:
    """Return tight padded rects for confirmed matched header/footer images.

    仅返回已确认命中的重复页眉/页尾位图外框，供原图与视觉区阶段精确排除，
    避免把整页宽 ``band`` 误用于正文表格或图形裁剪。
    """

    normalized_page = fitz.Rect(page_rect).normalize()
    rects: list[fitz.Rect] = []
    for edge in ("header", "footer"):
        edge_record = header_footer_record.get(edge, {})
        for raw_bbox in edge_record.get("matched_image_bboxes", []):
            rect = fitz.Rect(raw_bbox).normalize()
            padded = fitz.Rect(
                max(normalized_page.x0, rect.x0 - padding_points),
                max(normalized_page.y0, rect.y0 - padding_points),
                min(normalized_page.x1, rect.x1 + padding_points),
                min(normalized_page.y1, rect.y1 + padding_points),
            )
            if padded.width > 0 and padded.height > 0:
                rects.append(padded)
    return rects


def filter_confirmed_header_footer_drawings(
    drawings: list[dict],
    header_footer_record: dict,
) -> tuple[list[dict], dict]:
    """移除已确认重复页眉/页尾矢量，并返回过滤审计信息。"""

    matched_indices: set[int] = set()
    matched_by_edge: dict[str, list[int]] = {}

    for edge in ("header", "footer"):
        edge_record = header_footer_record.get(edge, {})
        indices = [
            int(index)
            for index in edge_record.get("matched_drawing_indices", [])
        ]
        matched_by_edge[edge] = indices
        matched_indices.update(indices)

    filtered_drawings = [
        drawing
        for drawing_index, drawing in enumerate(drawings)
        if drawing_index not in matched_indices
    ]

    header_footer_record["vector_filter"] = {
        "removed_drawing_count": len(matched_indices),
        "remaining_drawing_count": len(filtered_drawings),
        "removed_drawing_indices_by_edge": matched_by_edge,
        "removed_drawing_bboxes_by_edge": {
            edge: [
                [round(value, 3) for value in drawing["rect"]]
                for index, drawing in enumerate(drawings)
                if index in set(indices)
            ]
            for edge, indices in matched_by_edge.items()
        },
    }
    return filtered_drawings, header_footer_record


def extract_header_text_for_markdown(
    text_lines: list[dict],
    header_band: fitz.Rect | list[fitz.Rect] | None,
    *,
    overlap_threshold: float,
) -> tuple[str, list[dict]]:
    """提取页眉带（或紧致页眉行框列表）内原生文字，供可选Markdown字段使用。"""

    if header_band is None:
        return "", []
    header_rects = (
        [fitz.Rect(rect).normalize() for rect in header_band]
        if isinstance(header_band, list)
        else [fitz.Rect(header_band).normalize()]
    )
    if not header_rects:
        return "", []

    selected_lines: list[dict] = []
    seen: set[tuple[str, tuple[float, float, float, float]]] = set()
    for line in text_lines:
        line_rect = fitz.Rect(line["bbox"]).normalize()
        line_area = rect_area(line_rect)
        if line_area <= 0:
            continue
        if not any(
            not (line_rect & rect).is_empty
            and rect_area(line_rect & rect) / line_area >= overlap_threshold
            for rect in header_rects
        ):
            continue

        normalized_text = re.sub(r"\s+", " ", line["text"]).strip()
        if not normalized_text:
            continue
        key = (
            normalized_text,
            tuple(round(value, 3) for value in line_rect),
        )
        if key in seen:
            continue
        seen.add(key)
        selected_lines.append({**line, "text": normalized_text})

    selected_lines.sort(
        key=lambda line: (
            round(line["bbox"].y0, 3),
            round(line["bbox"].x0, 3),
        )
    )
    return (
        " ".join(line["text"] for line in selected_lines).strip(),
        selected_lines,
    )
