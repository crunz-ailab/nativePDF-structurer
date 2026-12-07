from __future__ import annotations

import unittest

import pymupdf as fitz

from nativePDF_structurer.page_reflow import (
    append_reflowed_text_to_markdown,
    build_reflowed_page_text,
)


class PageReflowTests(unittest.TestCase):
    @staticmethod
    def _inside(*, line_rect, excluded_table_rects):
        return any(
            fitz.Rect(rect).contains(fitz.Rect(line_rect))
            for rect in excluded_table_rects
        )

    @staticmethod
    def _sort(*, elements, source_angle, page_rect):
        ordered = sorted(
            elements,
            key=lambda item: (
                item["bbox"].y0,
                item["bbox"].x0,
            ),
        )
        result = []
        for row_index, element in enumerate(ordered, start=1):
            result.append(
                {
                    **element,
                    "virtual_row_index": row_index,
                    "virtual_x": element["bbox"].x0,
                }
            )
        return result, {
            "row_count": len(result),
            "cut_count": 0,
            "node_count": len(result),
            "cuts": [],
            "nodes": [],
        }

    def test_build_reflowed_page_text_preserves_metadata_and_sections(self) -> None:
        lines = [
            {
                "kind": "text",
                "text": "页眉",
                "angle": 0,
                "bbox": fitz.Rect(10, 10, 30, 18),
            },
            {
                "kind": "text",
                "text": "正文",
                "angle": 0,
                "bbox": fitz.Rect(10, 40, 30, 48),
            },
            {
                "kind": "text_separator",
                "text": "---",
                "angle": 0,
                "bbox": fitz.Rect(10, 50, 30, 51),
            },
            {
                "kind": "text",
                "text": "旋转说明",
                "angle": 90,
                "bbox": fitz.Rect(50, 40, 58, 80),
            },
        ]

        metadata, grouped = build_reflowed_page_text(
            text_lines=lines,
            page_rect=fitz.Rect(0, 0, 100, 100),
            excluded_header_footer_rects=[fitz.Rect(0, 0, 100, 20)],
            excluded_table_rects=[],
            excluded_visual_region_rects=[],
            excluded_formula_rects=[],
            line_is_inside_any_table=self._inside,
            sort_elements_with_gap_tree=self._sort,
        )

        self.assertEqual(metadata["skipped_header_footer_text_line_count"], 1)
        self.assertEqual(metadata["direction_groups"][0]["angle"], 0)
        self.assertEqual(metadata["direction_groups"][1]["angle"], 90)
        self.assertIn("正文", grouped["0"])
        self.assertIn("---", grouped["0"])
        self.assertIn("旋转说明", grouped["90"])

    def test_preserved_header_footer_rects_keep_only_page_number_line(self) -> None:
        lines = [
            {
                "kind": "text",
                "text": "正文段落",
                "angle": 0,
                "bbox": fitz.Rect(10, 40, 80, 50),
            },
            {
                "kind": "text",
                "text": "重复页尾版权",
                "angle": 0,
                "bbox": fitz.Rect(20, 92, 65, 97),
            },
            {
                "kind": "text",
                "text": "48",
                "angle": 0,
                "bbox": fitz.Rect(85, 92, 95, 97),
            },
        ]
        metadata, grouped = build_reflowed_page_text(
            text_lines=lines,
            page_rect=fitz.Rect(0, 0, 100, 100),
            excluded_header_footer_rects=[fitz.Rect(0, 90, 100, 100)],
            excluded_table_rects=[],
            excluded_visual_region_rects=[],
            excluded_formula_rects=[],
            line_is_inside_any_table=self._inside,
            sort_elements_with_gap_tree=self._sort,
            preserved_header_footer_rects=[fitz.Rect(84, 91, 96, 98)],
        )
        self.assertEqual(metadata["skipped_header_footer_text_line_count"], 1)
        self.assertEqual(metadata["preserved_header_footer_text_line_count"], 1)
        self.assertIn("正文段落", grouped["0"])
        self.assertIn("48", grouped["0"])
        self.assertNotIn("重复页尾版权", grouped["0"])

    def test_append_reflowed_text_uses_stable_direction_order(self) -> None:
        page_markdown: list[str] = []

        append_reflowed_text_to_markdown(
            page_markdown,
            {
                "90": "逆时针",
                "0": "正常",
                "180": "倒置",
                "-90": "顺时针",
            },
        )

        self.assertEqual(
            page_markdown,
            [
                "",
                "### 页面文本",
                "",
                "正常",
                "",
                "### 旋转说明文本（顺时针转正后）",
                "",
                "顺时针",
                "",
                "### 旋转说明文本（逆时针转正后）",
                "",
                "逆时针",
                "",
                "### 倒置文本（旋转 180°后）",
                "",
                "倒置",
            ],
        )


if __name__ == "__main__":
    unittest.main()
