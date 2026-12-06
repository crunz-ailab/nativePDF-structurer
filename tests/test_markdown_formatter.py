from __future__ import annotations

import unittest

from nativePDF_structurer.markdown_formatter import (
    format_sorted_lines_as_markdown,
)


class MarkdownFormatterTests(unittest.TestCase):
    def test_joins_text_in_same_virtual_row(self) -> None:
        markdown = format_sorted_lines_as_markdown(
            [
                {"virtual_row_index": 1, "kind": "text", "text": "左"},
                {"virtual_row_index": 1, "kind": "text", "text": "右"},
            ]
        )

        self.assertEqual(markdown, "左 右")

    def test_formats_caption_and_heading_rows(self) -> None:
        markdown = format_sorted_lines_as_markdown(
            [
                {
                    "virtual_row_index": 1,
                    "kind": "text",
                    "text": "图 1 设备",
                    "figure_role": "figure_caption",
                },
                {
                    "virtual_row_index": 2,
                    "kind": "text",
                    "text": "原始标题",
                    "heading_level": 2,
                    "heading_text_override": "章节 标题",
                },
            ]
        )

        self.assertEqual(markdown, "**图 1 设备**  \n## 章节 标题")

    def test_deduplicates_text_separators(self) -> None:
        markdown = format_sorted_lines_as_markdown(
            [
                {"virtual_row_index": 1, "kind": "text", "text": "前文"},
                {
                    "virtual_row_index": 2,
                    "kind": "text_separator",
                    "text": "---",
                },
                {
                    "virtual_row_index": 3,
                    "kind": "text_separator",
                    "text": "---",
                },
                {"virtual_row_index": 4, "kind": "text", "text": "后文"},
            ]
        )

        self.assertEqual(markdown, "前文\n\n---\n\n后文")

    def test_minimal_escaping_preserves_inline_model_codes(self) -> None:
        markdown = format_sorted_lines_as_markdown(
            [
                {"virtual_row_index": 1, "kind": "text", "text": "型号 6000-TG100E_ZH-P h=6"},
                {"virtual_row_index": 2, "kind": "text", "text": "="},
                {"virtual_row_index": 3, "kind": "text", "text": "> 100 V"},
                {"virtual_row_index": 4, "kind": "text", "text": "# 注意"},
                {"virtual_row_index": 5, "kind": "text", "text": "使用 <Note> 标签"},
            ]
        )

        self.assertEqual(
            markdown,
            "型号 6000-TG100E_ZH-P h=6  \n\\=  \n\\> 100 V  \n\\# 注意  \n使用 \\<Note> 标签",
        )

    def test_reflow_paragraphs_merges_wrapped_cjk_and_splits_bullets(self) -> None:
        markdown = format_sorted_lines_as_markdown(
            [
                {
                    "virtual_row_index": 1,
                    "kind": "text",
                    "text": "本手册提供变频器的主要组件测",
                    "bbox": (40, 100, 340, 110),
                    "gaptree_node_index": 1,
                    "effective_font_size": 10.0,
                },
                {
                    "virtual_row_index": 2,
                    "kind": "text",
                    "text": "试程序以及硬件更换程序。",
                    "bbox": (40, 113, 180, 123),
                    "gaptree_node_index": 1,
                    "effective_font_size": 10.0,
                },
                {
                    "virtual_row_index": 3,
                    "kind": "text",
                    "text": "• 第一条注意事项",
                    "bbox": (40, 126, 150, 136),
                    "gaptree_node_index": 1,
                    "effective_font_size": 10.0,
                },
            ],
            reflow_paragraphs=True,
        )

        self.assertEqual(
            markdown,
            "本手册提供变频器的主要组件测试程序以及硬件更换程序。\n\n• 第一条注意事项",
        )


if __name__ == "__main__":
    unittest.main()
