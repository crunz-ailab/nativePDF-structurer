from __future__ import annotations
import re
import unittest
import pymupdf as fitz
from nativePDF_structurer.figure_captions import classify_figure_caption_roles

class FigureCaptionTests(unittest.TestCase):
    def test_assigns_adjacent_caption(self) -> None:
        line = {"text": "图 1 - 示例", "bbox": fitz.Rect(10, 32, 60, 40), "angle": 0, "block_line_count": 1}
        records = classify_figure_caption_roles(
            text_lines=[line],
            visual_records=[{"bbox": [10, 10, 60, 30], "claim_id": "v:1", "region_number": 1}],
            excluded_rects=[],
            page_rect=fitz.Rect(0, 0, 100, 100),
            label_pattern=re.compile(r"^图\s*\d+"),
            max_text_characters=120,
            max_vertical_gap_multiplier=4.0,
            max_vertical_gap_points=24.0,
            rect_is_mostly_inside_any=lambda **_: False,
        )
        self.assertEqual(records[0]["target_claim_id"], "v:1")
        self.assertEqual(records[0]["target_kind"], "visual_region")
        self.assertEqual(line["figure_role"], "figure_caption")

    def test_assigns_adjacent_caption_to_source_image(self) -> None:
        line = {"text": "图 4 - 维护确认参数", "bbox": fitz.Rect(10, 5, 120, 15), "angle": 0, "block_line_count": 1}
        records = classify_figure_caption_roles(
            text_lines=[line],
            visual_records=[],
            source_image_records=[
                {
                    "render_bbox": [10, 20, 120, 80],
                    "claim_id": "page#21:source_image#4",
                    "mode": "direct_copy",
                    "output_path": "source_images/page_021_image_04.png",
                    "claim_resolution": {"active": True},
                }
            ],
            excluded_rects=[],
            page_rect=fitz.Rect(0, 0, 200, 200),
            label_pattern=re.compile(r"^图\s*\d+"),
            max_text_characters=120,
            max_vertical_gap_multiplier=4.0,
            max_vertical_gap_points=24.0,
            rect_is_mostly_inside_any=lambda **_: False,
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["target_claim_id"], "page#21:source_image#4")
        self.assertEqual(records[0]["target_kind"], "source_image")
        self.assertEqual(line["figure_role"], "figure_caption")

if __name__ == "__main__": unittest.main()
