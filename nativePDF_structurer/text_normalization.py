"""执行面向RAG的CJK康熙部首规范化与最小必要Markdown转义。

模块在不引入全量NFKC误伤工程符号的前提下，将康熙部首区（U+2F00–U+2FD5）
与部首补充区（U+2E80–U+2EFF）中的独立汉字部首映射为标准统一表意文字，并仅
转义会破坏Markdown结构的块级行首触发器与行内类HTML尖括号标签。

Normalize CJK Kangxi radicals and apply minimal Markdown escaping for RAG.

Maps standalone CJK radical code points in ``U+2F00–U+2FD5`` and
``U+2E80–U+2EFF`` to standard CJK Unified Ideographs without running full NFKC
on engineering symbols (such as ``m²``, ``℃``, and ``①``). Applies minimal
block-level and HTML-tag Markdown escaping while preserving inline model codes.
"""

from __future__ import annotations

import re
import unicodedata


# Official Unicode CJKRadicals.txt standalone unified ideograph equivalents
# for CJK Radicals Supplement (U+2E80–U+2EFF), where NFKC does not decompose
# C-Simplified and variant standalone radicals.
CJK_RADICAL_SUPPLEMENT_MAP: dict[str, str] = {
    "\u2e9c": "\u65e5",  # ⺜ -> 日
    "\u2e9d": "\u6708",  # ⺝ -> 月
    "\u2e9f": "\u6bcd",  # ⺟ -> 母
    "\u2ea0": "\u6c11",  # ⺠ -> 民
    "\u2ea9": "\u738b",  # ⺩ -> 王
    "\u2eb6": "\u7f8a",  # ⺶ -> 羊
    "\u2ec4": "\u897f",  # ⻄ -> 西
    "\u2ec5": "\u89c1",  # ⻅ -> 见
    "\u2ec6": "\u89d2",  # ⻆ -> 角
    "\u2ec7": "\u89d2",  # ⻇ -> 角
    "\u2ec9": "\u8d1d",  # ⻉ -> 贝
    "\u2ecb": "\u8f66",  # ⻋ -> 车
    "\u2ed1": "\u9577",  # ⻑ -> 長
    "\u2ed3": "\u957f",  # ⻓ -> 长
    "\u2ed4": "\u95e8",  # ⻔ -> 门
    "\u2ed8": "\u9752",  # ⻘ -> 青
    "\u2ed9": "\u97e6",  # ⻙ -> 韦
    "\u2eda": "\u9875",  # ⻚ -> 页
    "\u2edb": "\u98ce",  # ⻛ -> 风
    "\u2edc": "\u98de",  # ⻜ -> 飞
    "\u2ee2": "\u9a6c",  # ⻢ -> 马
    "\u2ee3": "\u9aa8",  # ⻣ -> 骨
    "\u2ee4": "\u9b3c",  # ⻤ -> 鬼
    "\u2ee5": "\u9c7c",  # ⻥ -> 鱼
    "\u2ee6": "\u9e1f",  # ⻦ -> 鸟
    "\u2ee7": "\u5364",  # ⻧ -> 卤
    "\u2ee8": "\u9ea6",  # ⻨ -> 麦
    "\u2ee9": "\u9ec4",  # ⻩ -> 黄
    "\u2eea": "\u9efe",  # ⻪ -> 黾
    "\u2eeb": "\u6589",  # ⻫ -> 斉
    "\u2eec": "\u9f50",  # ⻬ -> 齐
    "\u2eed": "\u6b6f",  # ⻭ -> 歯
    "\u2eee": "\u9f7f",  # ⻮ -> 齿
    "\u2eef": "\u7adc",  # ⻯ -> 竜
    "\u2ef0": "\u9f99",  # ⻰ -> 龙
    "\u2ef1": "\u9f9c",  # ⻱ -> 龜
    "\u2ef2": "\u4e80",  # ⻲ -> 亀
    "\u2ef3": "\u9f9f",  # ⻳ -> 龟
}

_KANGXI_BASE_MAP: dict[str, str] = {
    chr(cp): unicodedata.normalize("NFKC", chr(cp))
    for cp in range(0x2F00, 0x2FD6)
}

_RADICAL_TRANSLATION_TC = str.maketrans(
    {**CJK_RADICAL_SUPPLEMENT_MAP, **_KANGXI_BASE_MAP}
)
_RADICAL_TRANSLATION_SC = str.maketrans(
    {
        **CJK_RADICAL_SUPPLEMENT_MAP,
        **_KANGXI_BASE_MAP,
        "\u2f3e": "\u6237",  # ⼾ -> 户 (Simplified Chinese CJKsc font glyph)
    }
)

_RADICAL_RANGE_RE = re.compile(r"[\u2e80-\u2eff\u2f00-\u2fd5]")
_TRADITIONAL_HINT_CHARS = frozenset(
    "須訂還體電發動說時對這經國為萬與從來書會機業關點進開無實後間當長門見頁風馬魚鳥齊齒龍龜"
)
_SIMPLIFIED_HINT_CHARS = frozenset(
    "须订还体电发动说时对这经国为万与从来书会机业关点进开无实后间当长门见页风马鱼鸟齐齿龙龟"
)

_SC_FONT_MARKERS = (
    "cjksc",
    "sanssc",
    "serifsc",
    "pingfangsc",
    "simsun",
    "simhei",
    "yahei",
    "gb1",
    "gb2312",
    "gbk",
    "songstd",
    "heistd",
)
_TC_FONT_MARKERS = (
    "cjktc",
    "cjkhk",
    "sanstc",
    "seriftc",
    "pingfangtc",
    "mingliu",
    "pmingliu",
    "big5",
    "cns1",
)

_SETEXT_OR_RULE_LINE_RE = re.compile(r"^([=-])\1*$")
_ATX_HEADING_PREFIX_RE = re.compile(r"^#{1,6}(?=\s|$)")
_CODE_FENCE_PREFIX_RE = re.compile(r"^(?:`{3,}|~{3,})")
_VISUAL_LIST_PREFIX_RE = re.compile(r"^([-+*])(?:\s+|$)")
_HTML_TAG_RE = re.compile(
    r"<(/?[A-Za-z][A-Za-z0-9:-]*"
    r"(?:\s+[A-Za-z_:][A-Za-z0-9_.:-]*\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s\"'=<>`]+))*"
    r"\s*/?)>"
)


def font_prefers_simplified_door(font_name: str | None) -> bool | None:
    """Infer whether ``U+2F3E`` (⼾) maps to Simplified ``户`` from font name."""

    if not font_name:
        return None
    lowered = font_name.lower()
    if any(marker in lowered for marker in _TC_FONT_MARKERS):
        return False
    if any(marker in lowered for marker in _SC_FONT_MARKERS):
        return True
    return None


def _infer_simplified_door(text: str) -> bool:
    """Infer Simplified vs Traditional ``⼾`` when font context is unavailable."""

    if "\u2f3e" not in text:
        return True
    tc_hits = sum(ch in _TRADITIONAL_HINT_CHARS for ch in text)
    sc_hits = sum(ch in _SIMPLIFIED_HINT_CHARS for ch in text)
    if tc_hits > sc_hits:
        return False
    return True


def normalize_cjk_radicals(
    text: str,
    *,
    prefer_simplified_door: bool | None = None,
) -> str:
    """Normalize Kangxi/Supplement CJK radicals without full NFKC side effects."""

    if not text or not _RADICAL_RANGE_RE.search(text):
        return text
    use_sc = (
        prefer_simplified_door
        if prefer_simplified_door is not None
        else _infer_simplified_door(text)
    )
    table = (
        _RADICAL_TRANSLATION_SC if use_sc else _RADICAL_TRANSLATION_TC
    )
    return text.translate(table)


def normalize_table_data_cjk_radicals(
    table_data: list[list[str | None]],
) -> list[list[str | None]]:
    """Normalize CJK radical code points across every non-null table cell."""

    return [
        [
            normalize_cjk_radicals(cell)
            if isinstance(cell, str)
            else cell
            for cell in row
        ]
        for row in table_data
    ]


def escape_markdown_inline_html(text: str) -> str:
    """Escape HTML-like ``<tag>`` sequences while leaving comparisons intact."""

    if not text or "<" not in text:
        return text
    return _HTML_TAG_RE.sub(r"\\<\1>", text)


def escape_markdown_text_line(
    text: str,
    *,
    in_visual_quote: bool = False,
) -> str:
    """Apply minimal necessary Markdown escaping to one plain text line.

    Escapes only block-level line-start triggers (standalone ``=``/``-`` lines,
    leading ``#`` headings, ``>`` quotes, code fences, and inside visual quotes
    leading ``-``/``+``/``*`` markers) plus inline HTML-like ``<tag>`` tags.
    Inline ``=``, ``_``, and ``-`` characters are intentionally preserved so
    part numbers and engineering parameters remain searchable in RAG.
    """

    if not text:
        return text

    escaped = escape_markdown_inline_html(text)

    if _SETEXT_OR_RULE_LINE_RE.match(escaped):
        return f"\\{escaped}"
    if _ATX_HEADING_PREFIX_RE.match(escaped):
        return f"\\{escaped}"
    if escaped.startswith(">"):
        return f"\\{escaped}"
    if _CODE_FENCE_PREFIX_RE.match(escaped):
        return f"\\{escaped}"
    if in_visual_quote and _VISUAL_LIST_PREFIX_RE.match(escaped):
        return f"\\{escaped}"

    return escaped
