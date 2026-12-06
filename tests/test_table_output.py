from __future__ import annotations

import types
import unittest
from pathlib import Path

import pymupdf as fitz

from nativePDF_structurer.table_output import (
    emit_table_candidate,
    infer_table_rotation,
    materialize_surviving_table_artifacts,
    normalize_table_shape,
    rotate_table_data,
    table_to_markdown,
    # save_rotated_table_image,
    # write_table_csv,
)


def candidate_fixture(**overrides):
    table = types.SimpleNamespace(
        bbox=(10, 10, 40, 30),
        detection_source="pymupdf_native",
    )
    candidate = {
        "table": table,
        "table_number": 1,
        "display_table_number": 1,
        "extracted_raw": [["a"]],
        "extracted_reflowed": [["a"]],
        "rotation_info": {"degrees": 0},
        "rotation_degrees": 0,
        "csv_name": "page_001_table_01.csv",
        "csv_path": Path("tables/page_001_table_01.csv"),
        "raw_row_count": 1,
        "raw_column_count": 1,
        "reflowed_row_count": 1,
        "reflowed_column_count": 1,
        "table_cell_count": 1,
        "exceeds_threshold": False,
        "force_markdown_table": False,
        "should_render_table_image": False,
        "table_has_complex_visual_content": False,
        "table_visual_metadata": {},
        "claimed_by_visual_region": False,
        "will_emit_if_unclaimed": False,
        "is_anomalous_single_value_table": False,
        "nonempty_cell_count": 1,
    }
    candidate.update(overrides)
    return candidate


class TableOutputTests(unittest.TestCase):
    def test_table_serializers_are_owned_by_table_output(self):
        self.assertEqual(
            table_to_markdown([["a|b", "line\nnext"]]),
            "| a\\|b | line<br>next |\n| --- | --- |",
        )

    def test_table_shape_and_rotation_helpers(self):
        self.assertEqual(
            normalize_table_shape([["a"], ["b", "c"]]),
            [["a", None], ["b", "c"]],
        )
        self.assertEqual(
            rotate_table_data([["a", "b"], ["c", "d"]], -90),
            [["c", "a"], ["d", "b"]],
        )
        self.assertEqual(
            rotate_table_data([["a", "b"], ["c", "d"]], 90),
            [["b", "d"], ["a", "c"]],
        )

    def test_infers_dominant_table_rotation(self):
        result = infer_table_rotation(
            [
                {"angle": 90, "text": "abcdef", "bbox": fitz.Rect(0, 0, 20, 20)},
                {"angle": 0, "text": "a", "bbox": fitz.Rect(0, 0, 20, 20)},
            ],
            fitz.Rect(0, 0, 20, 20),
            minimum_direction_text_chars=5,
            rotation_dominance_threshold=0.70,
        )
        self.assertEqual(result["suggested_rotation_degrees"], 90)
        self.assertEqual(result["status"], "rotation_detected")

    def common_kwargs(self):
        return {
            "page": types.SimpleNamespace(rect=fitz.Rect(0, 0, 100, 100)),
            "page_number": 1,
            "tables_dir": Path("tables"),
            "table_images_dir": Path("table_images_auto_rotated"),
            "table_image_dpi": 200,
            "table_to_markdown": lambda table: "| a |",
            "padded_table_candidate_clip": lambda **kwargs: fitz.Rect(kwargs["bbox"]),
            "save_rotated_table_image": lambda **_: (100, 50),
        }

    def test_claimed_table_emits_record_only(self):
        csv_calls = []
        result = emit_table_candidate(
            candidate=candidate_fixture(claimed_by_visual_region=True),
            write_table_csv=lambda **kwargs: csv_calls.append(kwargs),
            **self.common_kwargs(),
        )
        self.assertEqual(csv_calls, [])
        self.assertIsNone(result["markdown_element"])
        self.assertFalse(result["embedded"])
        self.assertTrue(result["record"]["claimed_by_visual_region"])

    def test_small_table_keeps_csv_without_markdown(self):
        csv_calls = []
        result = emit_table_candidate(
            candidate=candidate_fixture(),
            write_table_csv=lambda **kwargs: csv_calls.append(kwargs),
            **self.common_kwargs(),
        )
        self.assertEqual(len(csv_calls), 1)
        self.assertIsNone(result["markdown_element"])
        self.assertFalse(result["record"]["emitted"])

    def test_rendered_table_builds_png_markdown(self):
        class Page:
            rect = fitz.Rect(0, 0, 100, 100)

            def __init__(self):
                self.calls = []

            def get_pixmap(self, **kwargs):
                self.calls.append(kwargs)
                return object()

        page = Page()
        kwargs = self.common_kwargs()
        kwargs["page"] = page
        result = emit_table_candidate(
            candidate=candidate_fixture(
                should_render_table_image=True,
                will_emit_if_unclaimed=True,
                exceeds_threshold=True,
            ),
            write_table_csv=lambda **_: None,
            **kwargs,
        )
        self.assertEqual(page.calls[0]["dpi"], 200)
        self.assertTrue(result["embedded"])
        self.assertEqual(result["markdown_element"]["mode"], "rendered_table")
        self.assertIsNotNone(result["record"]["image_path"])

    def test_forced_markdown_table(self):
        result = emit_table_candidate(
            candidate=candidate_fixture(
                force_markdown_table=True,
                will_emit_if_unclaimed=True,
            ),
            write_table_csv=lambda **_: None,
            **self.common_kwargs(),
        )
        self.assertEqual(
            result["markdown_element"]["mode"],
            "pure_text_markdown_table",
        )
        self.assertFalse(result["embedded"])

    def test_table_to_markdown_optional_header_detection(self):
        numeric_first_row = [["10", "20"], ["30", "40"]]
        self.assertEqual(
            table_to_markdown(numeric_first_row, detect_header=False),
            "| 10 | 20 |\n| --- | --- |\n| 30 | 40 |",
        )
        self.assertEqual(
            table_to_markdown(numeric_first_row, detect_header=True),
            "| Col 1 | Col 2 |\n| --- | --- |\n| 10 | 20 |\n| 30 | 40 |",
        )
        text_header_row = [["Model", "Rating"], ["10", "20"]]
        self.assertEqual(
            table_to_markdown(text_header_row, detect_header=True),
            "| **Model** | **Rating** |\n| --- | --- |\n| 10 | 20 |",
        )

    def test_deferred_table_artifacts_write_only_surviving_emitted_tables(self):
        class Page:
            rect = fitz.Rect(0, 0, 100, 100)

            def __init__(self):
                self.calls = []

            def get_pixmap(self, **kwargs):
                self.calls.append(kwargs)
                return object()

        page = Page()
        csv_calls = []
        img_calls = []
        kwargs = self.common_kwargs()
        kwargs["page"] = page
        kwargs["save_rotated_table_image"] = lambda **kw: (
            img_calls.append(kw) or (120, 60)
        )

        # Surviving table
        surviving = emit_table_candidate(
            candidate=candidate_fixture(
                table_number=1,
                should_render_table_image=True,
                will_emit_if_unclaimed=True,
                exceeds_threshold=True,
            ),
            write_table_csv=lambda **kw: csv_calls.append(kw),
            defer_artifact_write=True,
            **kwargs,
        )
        # Suppressed table (not in surviving markdown_elements)
        suppressed = emit_table_candidate(
            candidate=candidate_fixture(
                table_number=2,
                csv_name="page_001_table_02.csv",
                csv_path=Path("tables/page_001_table_02.csv"),
                should_render_table_image=True,
                will_emit_if_unclaimed=True,
                exceeds_threshold=True,
            ),
            write_table_csv=lambda **kw: csv_calls.append(kw),
            defer_artifact_write=True,
            **kwargs,
        )
        # Small non-emitted table
        non_emitted = emit_table_candidate(
            candidate=candidate_fixture(
                table_number=3,
                csv_name="page_001_table_03.csv",
                csv_path=Path("tables/page_001_table_03.csv"),
            ),
            write_table_csv=lambda **kw: csv_calls.append(kw),
            defer_artifact_write=True,
            **kwargs,
        )

        # Nothing written yet!
        self.assertEqual(csv_calls, [])
        self.assertEqual(img_calls, [])
        self.assertEqual(page.calls, [])
        self.assertIsNone(non_emitted["record"]["csv_path"])

        surviving["markdown_element"]["claim_id"] = "page#1:table#1"
        suppressed["record"]["claim_resolution"] = {"active": False}

        written_count, _ = materialize_surviving_table_artifacts(
            page=page,
            table_records=[
                surviving["record"],
                suppressed["record"],
                non_emitted["record"],
            ],
            table_markdown_elements=[surviving["markdown_element"]],
            table_image_dpi=200,
            padded_table_candidate_clip=kwargs["padded_table_candidate_clip"],
            save_rotated_table_image=kwargs["save_rotated_table_image"],
            write_table_csv=lambda **kw: csv_calls.append(kw),
        )
        self.assertEqual(written_count, 2)
        self.assertEqual(len(csv_calls), 1)
        self.assertEqual(len(img_calls), 1)
        self.assertEqual(len(page.calls), 1)
        self.assertEqual(surviving["record"]["image_width"], 120)
        self.assertEqual(surviving["record"]["image_height"], 60)


if __name__ == "__main__":
    unittest.main()
