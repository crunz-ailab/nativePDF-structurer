"""Tests for CJK Kangxi radical normalization and minimal Markdown escaping."""

from __future__ import annotations

import unittest

from nativePDF_structurer.layout_geometry import format_markdown_pdf_page_title
from nativePDF_structurer.text_normalization import (
    escape_markdown_inline_html,
    escape_markdown_text_line,
    font_prefers_simplified_door,
    normalize_cjk_radicals,
    normalize_table_data_cjk_radicals,
)


class TextNormalizationTests(unittest.TestCase):
    """Protect RAG-oriented radical normalization and minimal escaping rules."""

    def test_normalizes_kangxi_and_supplement_radicals_without_touching_symbols(
        self,
    ) -> None:
        raw = "⽤⼾重要须知：进⾏尺⼨检查，罗克⻙尔⾃动化冷却⻛扇请参⻅第9 ⻚，六⻆螺钉（⻩⾊）"
        self.assertEqual(
            normalize_cjk_radicals(raw),
            "用户重要须知：进行尺寸检查，罗克韦尔自动化冷却风扇请参见第9 页，六角螺钉（黄色）",
        )

        # Engineering symbols that full NFKC would corrupt MUST remain intact.
        symbols = "面积 25 m²，温度 40 ℃，步骤 ① ②，公差 ±0.2 mm，2×3"
        self.assertEqual(normalize_cjk_radicals(symbols), symbols)

    def test_door_radical_respects_font_and_traditional_context(self) -> None:
        self.assertIs(font_prefers_simplified_door("NotoSansCJKsc-Bold"), True)
        self.assertIs(font_prefers_simplified_door("NotoSansCJKtc-Regular"), False)
        self.assertIsNone(font_prefers_simplified_door("Arial"))

        self.assertEqual(
            normalize_cjk_radicals("⽤⼾", prefer_simplified_door=True),
            "用户",
        )
        self.assertEqual(
            normalize_cjk_radicals("⽤⼾", prefer_simplified_door=False),
            "用戶",
        )
        self.assertEqual(
            normalize_cjk_radicals("客⼾須知"),
            "客戶須知",
        )

    def test_table_data_normalization_preserves_none_cells(self) -> None:
        raw = [["冷却⻛扇", None], ["进⾏检查", "10 m²"]]
        self.assertEqual(
            normalize_table_data_cjk_radicals(raw),
            [["冷却风扇", None], ["进行检查", "10 m²"]],
        )

    def test_minimal_markdown_escaping_handles_triggers_and_keeps_model_codes(
        self,
    ) -> None:
        # Setext H1/H2 & HR line triggers
        self.assertEqual(escape_markdown_text_line("="), "\\=")
        self.assertEqual(escape_markdown_text_line("==="), "\\===")
        self.assertEqual(escape_markdown_text_line("-"), "\\-")
        self.assertEqual(escape_markdown_text_line("---"), "\\---")

        # Leading ATX heading, quote, fence
        self.assertEqual(escape_markdown_text_line("# Heading"), "\\# Heading")
        self.assertEqual(escape_markdown_text_line("#1 Pin"), "#1 Pin")
        self.assertEqual(escape_markdown_text_line("> 24 V"), "\\> 24 V")
        self.assertEqual(escape_markdown_text_line("```python"), "\\```python")

        # Visual-region leading list markers (negative tolerances & polarities)
        self.assertEqual(
            escape_markdown_text_line("- 0.4", in_visual_quote=True),
            "\\- 0.4",
        )
        self.assertEqual(
            escape_markdown_text_line("+ 1.0", in_visual_quote=True),
            "\\+ 1.0",
        )
        self.assertEqual(
            escape_markdown_text_line("* note", in_visual_quote=True),
            "\\* note",
        )
        # Body prose list marker is NOT blindly escaped
        self.assertEqual(
            escape_markdown_text_line("- item", in_visual_quote=False),
            "- item",
        )

        # Inline model codes & engineering equations stay intact
        self.assertEqual(
            escape_markdown_text_line("6000-TG100E_ZH-P h=6 a=b"),
            "6000-TG100E_ZH-P h=6 a=b",
        )
        self.assertEqual(
            escape_markdown_text_line("I<In and U>Un"),
            "I<In and U>Un",
        )
        # HTML-like tags ARE escaped
        self.assertEqual(
            escape_markdown_inline_html("Press <Enter> or <br/> now"),
            "Press \\<Enter> or \\<br/> now",
        )

    def test_page_title_keeps_physical_page_provenance(self) -> None:
        self.assertEqual(
            format_markdown_pdf_page_title(
                7,
                {"title": "前言"},
                include_page_number=True,
            ),
            "## 前言 (Page 7)",
        )
        self.assertEqual(
            format_markdown_pdf_page_title(
                7,
                {"title": "前言"},
                include_page_number=False,
            ),
            "## 前言",
        )
        self.assertEqual(
            format_markdown_pdf_page_title(7, None),
            "## Page 7",
        )


if __name__ == "__main__":
    unittest.main()
