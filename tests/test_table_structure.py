from __future__ import annotations

import contextlib
import io
import tempfile
import types
import unittest
from pathlib import Path

import pymupdf as fitz

from nativePDF_structurer.config import RunConfig
from nativePDF_structurer.inventory import PageInventory
from nativePDF_structurer.pipeline import run
from nativePDF_structurer.table_structure import (
    TableStructureDependencies,
    classify_table_visual_dominance,
    configure_table_container_claim,
    drawing_is_table_container_structure,
    evaluate_table_grid_evidence,
    merge_horizontal_rules_for_table_skeleton,
    refine_table_claim_confidence,
    table_cell_boundary_positions,
    unique_rule_positions,
)


class TableStructurePolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dependencies = TableStructureDependencies(
            alignment_tolerance_points=3.0,
            skeleton_horizontal_gap_points=1.0,
            drawing_axis_rule=lambda drawing, _: drawing.get("rule"),
        )

    def test_unique_rule_positions_groups_with_tolerance(self) -> None:
        rules = [
            {"position": 0.0},
            {"position": 1.0},
            {"position": 10.0},
        ]

        self.assertEqual(
            unique_rule_positions(rules, tolerance=3.0),
            [0.5, 10.0],
        )

    def test_horizontal_skeleton_merge_respects_one_point_gap(self) -> None:
        rules = [
            {
                "orientation": "h",
                "position": 10.0,
                "rect": fitz.Rect(0, 10, 5, 10),
                "element_id": "d:0",
            },
            {
                "orientation": "h",
                "position": 10.0,
                "rect": fitz.Rect(6, 10, 10, 10),
                "element_id": "d:1",
            },
            {
                "orientation": "h",
                "position": 10.0,
                "rect": fitz.Rect(20, 10, 25, 10),
                "element_id": "d:2",
            },
        ]

        merged = merge_horizontal_rules_for_table_skeleton(
            rules,
            dependencies=self.dependencies,
        )

        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["rect"], fitz.Rect(0, 10, 10, 10))
        self.assertEqual(merged[0]["element_ids"], ["d:0", "d:1"])
        self.assertEqual(merged[1]["element_ids"], ["d:2"])

    def test_container_structure_uses_cell_boundaries(self) -> None:
        table = types.SimpleNamespace(
            cells=[
                (0, 0, 10, 10),
                (10, 0, 20, 10),
            ]
        )
        self.assertEqual(
            table_cell_boundary_positions(table),
            ([0.0, 10.0, 20.0], [0.0, 10.0]),
        )
        boundary_line = {
            # "rect": fitz.Rect(0, 0, 20, 0),
            "rect": fitz.Rect(0, 0, 20, 0.5),
            "rule": {
                "orientation": "h",
                # "position": 0.0,
                # "rect": fitz.Rect(0, 0, 20, 0),
                "position": 0.25,
                "rect": fitz.Rect(0, 0, 20, 0.5),
            },
        }
        internal_box = {
            # "rect": fitz.Rect(3, 3, 7, 7),
            "rect": fitz.Rect(4, 4, 6, 6),
            "fill": (0.5, 0.5, 0.5),
            # "items": [("re", fitz.Rect(3, 3, 7, 7), 1)],
            "items": [("re", fitz.Rect(4, 4, 6, 6), 1)],
        }

        self.assertTrue(
            drawing_is_table_container_structure(
                drawing=boundary_line,
                table=table,
                table_bbox=fitz.Rect(0, 0, 20, 10),
                page_rect=fitz.Rect(0, 0, 100, 100),
                dependencies=self.dependencies,
            )
        )
        self.assertFalse(
            drawing_is_table_container_structure(
                drawing=internal_box,
                table=table,
                table_bbox=fitz.Rect(0, 0, 20, 10),
                page_rect=fitz.Rect(0, 0, 100, 100),
                dependencies=self.dependencies,
            )
        )

    def test_full_table_claim_owns_bbox_content(self) -> None:
        drawing = {
            "rect": fitz.Rect(0, 0, 20, 0),
            "rule": {
                "orientation": "h",
                "position": 0.0,
                "rect": fitz.Rect(0, 0, 20, 0),
            },
        }
        image = {"bbox": fitz.Rect(5, 2, 15, 8)}
        inventory = PageInventory(
            page_number=1,
            page_rect=fitz.Rect(0, 0, 100, 100),
            drawings=[drawing],
            image_blocks=[image],
            text_lines=[],
        )
        table = types.SimpleNamespace(cells=[(0, 0, 20, 10)])
        candidate = {
            "table_number": 1,
            "table": table,
            "bbox": fitz.Rect(0, 0, 20, 10),
            "raw_row_count": 2,
            "raw_column_count": 2,
            "nonempty_cell_count": 2,
            "table_owns_full_visual_bbox": True,
        }
        claim = {
            "claimed_element_ids": ["d:0"],
            "feature_element_ids": ["d:0"],
            "input_element_ids": ["d:0"],
            "metadata": {},
            "reason_codes": [],
        }

        result = configure_table_container_claim(
            claim=claim,
            candidate=candidate,
            page_inventory=inventory,
            page_rect=inventory.page_rect,
            dependencies=self.dependencies,
        )

        self.assertTrue(result["logical_table_container"])
        self.assertEqual(result["container_element_id"], "tc:0")
        self.assertEqual(
            claim["claimed_element_ids"],
            ["d:0", "i:0", "tc:0"],
        )
        self.assertEqual(result["internal_visual_drawing_ids"], [])

    def test_confidence_refinement_preserves_source_score(self) -> None:
        claim = {"confidence": 0.85, "metadata": {}}
        candidate = {
            "table_cell_count": 4,
            "nonempty_cell_count": 2,
            "table_visual_metadata": {
                "image_block_count": 1,
                "non_rule_drawing_count": 8,
            },
        }

        refine_table_claim_confidence(claim, candidate)

        self.assertEqual(claim["confidence"], 0.85)
        self.assertEqual(claim["metadata"]["semantic_fill_ratio"], 0.75)
        self.assertFalse(
            claim["metadata"]["confidence_used_for_ownership"]
        )

    def test_visual_dominance_rejects_sparse_cad_and_exploded_fake_tables(
        self,
    ) -> None:
        cad_valid, cad_audit = classify_table_visual_dominance(
            table_structure_audit={
                "structurally_valid": True,
                "raw_row_count": 34,
                "raw_column_count": 9,
                "nonempty_cell_count": 12,
                "multi_value_row_count": 1,
            },
            table_visual_metadata={
                "image_block_count": 0,
                "non_rule_drawing_count": 80,
            },
            skeleton_drawing_count=0,
        )
        self.assertFalse(cad_valid)
        self.assertEqual(
            cad_audit["rejection_reason"],
            "sparse_vector_dominated_non_table",
        )

        # Rule B uses a fixed lower bound (>= 8) instead of scaling with grid_cell_count.
        exploded_valid, exploded_audit = classify_table_visual_dominance(
            table_structure_audit={
                "structurally_valid": True,
                "raw_row_count": 4,
                "raw_column_count": 6,
                "nonempty_cell_count": 5,
                "multi_value_row_count": 1,
            },
            table_visual_metadata={
                "image_block_count": 3,
                "non_rule_drawing_count": 10,
            },
            skeleton_drawing_count=0,
        )
        self.assertFalse(exploded_valid)
        self.assertEqual(
            exploded_audit["rejection_reason"],
            "image_vector_dominated_non_table",
        )

    def test_visual_dominance_preserves_real_tables(self) -> None:
        small_real_valid, _ = classify_table_visual_dominance(
            table_structure_audit={
                "structurally_valid": True,
                "raw_row_count": 3,
                "raw_column_count": 2,
                "nonempty_cell_count": 5,
                "multi_value_row_count": 2,
            },
            table_visual_metadata={
                "image_block_count": 0,
                "non_rule_drawing_count": 2,
            },
            skeleton_drawing_count=0,
        )
        self.assertTrue(small_real_valid)

        image_table_valid, _ = classify_table_visual_dominance(
            table_structure_audit={
                "structurally_valid": True,
                "raw_row_count": 6,
                "raw_column_count": 4,
                "nonempty_cell_count": 18,
                "multi_value_row_count": 5,
            },
            table_visual_metadata={
                "image_block_count": 4,
                "non_rule_drawing_count": 20,
            },
            skeleton_drawing_count=12,
        )
        self.assertTrue(image_table_valid)

    def test_multi_segment_single_drawing_graphical_table_is_preserved(
        self,
    ) -> None:
        cells = [
            (40 + c * 80, 50 + r * 40, 40 + (c + 1) * 80, 50 + (r + 1) * 40)
            for r in range(4)
            for c in range(4)
        ]
        table = types.SimpleNamespace(cells=cells)
        table_bbox = fitz.Rect(40, 50, 360, 210)
        grid_items = [
            *(
                (
                    "l",
                    fitz.Point(40, 50 + r * 40),
                    fitz.Point(360, 50 + r * 40),
                )
                for r in range(5)
            ),
            *(
                (
                    "l",
                    fitz.Point(40 + c * 80, 50),
                    fitz.Point(40 + c * 80, 210),
                )
                for c in range(5)
            ),
        ]
        grid_drawing = {
            "rect": table_bbox,
            "fill": None,
            "color": (0.0, 0.0, 0.0),
            "items": grid_items,
        }
        self.assertTrue(
            drawing_is_table_container_structure(
                drawing=grid_drawing,
                table=table,
                table_bbox=table_bbox,
                page_rect=fitz.Rect(0, 0, 400, 400),
                dependencies=self.dependencies,
            )
        )
        inventory = PageInventory(
            page_number=1,
            page_rect=fitz.Rect(0, 0, 400, 400),
            drawings=[grid_drawing],
            image_blocks=[],
            text_lines=[],
        )
        evidence = evaluate_table_grid_evidence(
            claimed_element_ids=["d:0"],
            table=table,
            table_bbox=table_bbox,
            page_inventory=inventory,
            tolerance=3.0,
        )
        self.assertTrue(evidence["has_explicit_grid_structure"])
        self.assertEqual(evidence["spanning_horizontal_boundary_count"], 5)
        self.assertEqual(evidence["spanning_vertical_boundary_count"], 5)

        valid, audit = classify_table_visual_dominance(
            table_structure_audit={
                "structurally_valid": True,
                "raw_row_count": 4,
                "raw_column_count": 4,
                "nonempty_cell_count": 4,
                "multi_value_row_count": 1,
            },
            table_visual_metadata={
                "image_block_count": 0,
                "non_rule_drawing_count": 24,
            },
            skeleton_drawing_count=0,
            grid_evidence=evidence,
        )
        self.assertTrue(valid)
        self.assertTrue(audit["has_explicit_grid_structure"])

        # End-to-end check on a real synthetic PDF with the entire 4x4 grid
        # stored in one multi-segment drawing + vector icons in cells + sparse text.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_path = root / "single_drawing_grid_table.pdf"
            doc = fitz.open()
            page = doc.new_page(width=420, height=320)
            shape = page.new_shape()
            for r in range(5):
                y = 50 + r * 40
                shape.draw_line(fitz.Point(40, y), fitz.Point(360, y))
            for c in range(5):
                x = 40 + c * 80
                shape.draw_line(fitz.Point(x, 50), fitz.Point(x, 210))
            shape.finish(color=(0, 0, 0), width=1.0)
            shape.commit()

            for c, label in enumerate(["Type A", "Type B", "Type C", "Type D"]):
                page.insert_text((55 + c * 80, 74), label, fontsize=10)
            for r in range(1, 4):
                for c in range(4):
                    cx = 80 + c * 80
                    cy = 70 + r * 40
                    icon = page.new_shape()
                    icon.draw_circle(fitz.Point(cx, cy), 10)
                    icon.draw_line(
                        fitz.Point(cx - 10, cy - 10),
                        fitz.Point(cx + 10, cy + 10),
                    )
                    icon.finish(color=(0, 0, 0), width=0.8)
                    icon.commit()
            doc.save(pdf_path)
            doc.close()

            out_dir = root / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                result = run(RunConfig(source_pdf=pdf_path, output_dir=out_dir))
            self.assertEqual(result.summary["detected_tables"], 1)
            self.assertEqual(result.summary["embedded_table_images"], 1)
            self.assertEqual(len(result.tables), 1)
            self.assertEqual(result.tables[0]["raw_row_count"], 4)
            self.assertEqual(result.tables[0]["raw_column_count"], 4)

    def test_separate_zero_thickness_grid_drawings_table_is_preserved(
        self,
    ) -> None:
        # Unit check: separate zero-height / zero-width line drawings must not
        # be skipped by `fitz.Rect.is_empty`.
        cells = [
            (40 + c * 80, 50 + r * 40, 40 + (c + 1) * 80, 50 + (r + 1) * 40)
            for r in range(4)
            for c in range(4)
        ]
        table = types.SimpleNamespace(cells=cells)
        table_bbox = fitz.Rect(40, 50, 360, 210)
        separate_drawings = [
            *(
                {
                    "rect": fitz.Rect(40, 50 + r * 40, 360, 50 + r * 40),
                    "items": [
                        (
                            "l",
                            fitz.Point(40, 50 + r * 40),
                            fitz.Point(360, 50 + r * 40),
                        )
                    ],
                }
                for r in range(5)
            ),
            *(
                {
                    "rect": fitz.Rect(40 + c * 80, 50, 40 + c * 80, 210),
                    "items": [
                        (
                            "l",
                            fitz.Point(40 + c * 80, 50),
                            fitz.Point(40 + c * 80, 210),
                        )
                    ],
                }
                for c in range(5)
            ),
        ]
        inventory = PageInventory(
            page_number=1,
            page_rect=fitz.Rect(0, 0, 420, 320),
            drawings=separate_drawings,
            image_blocks=[],
            text_lines=[],
        )
        evidence = evaluate_table_grid_evidence(
            claimed_element_ids=[f"d:{idx}" for idx in range(len(separate_drawings))],
            table=table,
            table_bbox=table_bbox,
            page_inventory=inventory,
            tolerance=3.0,
            gap_tolerance=1.0,
        )
        self.assertTrue(evidence["has_explicit_grid_structure"])
        self.assertEqual(evidence["spanning_horizontal_boundary_count"], 5)
        self.assertEqual(evidence["spanning_vertical_boundary_count"], 5)

        # End-to-end check: each grid line committed as its own separate
        # zero-height/zero-width drawing with sparse text and vector icons.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_path = root / "separate_lines_grid_table.pdf"
            doc = fitz.open()
            page = doc.new_page(width=420, height=320)
            for r in range(5):
                y = 50 + r * 40
                line_shape = page.new_shape()
                line_shape.draw_line(fitz.Point(40, y), fitz.Point(360, y))
                line_shape.finish(color=(0, 0, 0), width=1.0)
                line_shape.commit()
            for c in range(5):
                x = 40 + c * 80
                line_shape = page.new_shape()
                line_shape.draw_line(fitz.Point(x, 50), fitz.Point(x, 210))
                line_shape.finish(color=(0, 0, 0), width=1.0)
                line_shape.commit()

            for c, label in enumerate(["Col 1", "Col 2", "Col 3", "Col 4"]):
                page.insert_text((55 + c * 80, 74), label, fontsize=10)
            for r in range(1, 4):
                for c in range(4):
                    cx = 80 + c * 80
                    cy = 70 + r * 40
                    icon = page.new_shape()
                    icon.draw_circle(fitz.Point(cx, cy), 10)
                    icon.draw_line(
                        fitz.Point(cx - 10, cy - 10),
                        fitz.Point(cx + 10, cy + 10),
                    )
                    icon.finish(color=(0, 0, 0), width=0.8)
                    icon.commit()
            doc.save(pdf_path)
            doc.close()

            out_dir = root / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                result = run(RunConfig(source_pdf=pdf_path, output_dir=out_dir))
            self.assertEqual(result.summary["detected_tables"], 1)
            self.assertEqual(result.summary["embedded_table_images"], 1)
            self.assertEqual(len(result.tables), 1)
            self.assertTrue(
                result.tables[0]["table_structure_audit"][
                    "has_explicit_grid_structure"
                ]
            )
            self.assertEqual(result.tables[0]["raw_row_count"], 4)
            self.assertGreaterEqual(result.tables[0]["raw_column_count"], 3)


if __name__ == "__main__":
    unittest.main()
