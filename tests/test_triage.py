"""Tests for deterministic page- and region-level triage manifests."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

import pymupdf as fitz

from nativePDF_structurer.config import RunConfig
from nativePDF_structurer.pipeline import run

from nativePDF_structurer.triage import (
    build_triage_manifest,
    evaluate_page_triage,
    rect_union_area,
    relative_posix_path,
    resolve_scanned_page_asset,
    triage_formula_record,
    triage_source_image_record,
    triage_table_record,
    triage_visual_region_record,
)


class TriageManifestTests(unittest.TestCase):
    """Lock scanned-page, region-triage, path-contract, and dedup semantics."""

    def test_rect_union_area_handles_overlapping_and_tiled_rects(self) -> None:
        overlapping = [
            fitz.Rect(0, 0, 10, 10),
            fitz.Rect(5, 0, 15, 10),
        ]
        self.assertAlmostEqual(rect_union_area(overlapping), 150.0)

        tiled = [
            fitz.Rect(0, 0, 10, 5),
            fitz.Rect(0, 5, 10, 10),
        ]
        self.assertAlmostEqual(rect_union_area(tiled), 100.0)

    def test_relative_posix_path_converts_absolute_paths_under_output_dir(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            nested = out / "table_images_auto_rotated" / "page_001_table_01.png"
            self.assertEqual(
                relative_posix_path(str(nested), out),
                "table_images_auto_rotated/page_001_table_01.png",
            )
            self.assertEqual(
                relative_posix_path("tables/page_001_table_01.csv", out),
                "tables/page_001_table_01.csv",
            )
            self.assertIsNone(relative_posix_path(None, out))

    def test_relative_posix_path_strips_relative_output_dir_prefix(
        self,
    ) -> None:
        rel_out = Path("output/run")
        self.assertEqual(
            relative_posix_path(
                "output/run/visual_regions/page_001_visual_region_01.png",
                rel_out,
            ),
            "visual_regions/page_001_visual_region_01.png",
        )
        self.assertEqual(
            relative_posix_path(
                "./output/run/tables/page_001_table_01.csv",
                rel_out,
            ),
            "tables/page_001_table_01.csv",
        )
        self.assertEqual(
            relative_posix_path(
                "output/sub/../run/source_images/page_001_image_01.png",
                rel_out,
            ),
            "source_images/page_001_image_01.png",
        )
        self.assertEqual(
            relative_posix_path(
                "visual_regions/page_001_visual_region_01.png",
                rel_out,
            ),
            "visual_regions/page_001_visual_region_01.png",
        )
        self.assertEqual(
            relative_posix_path(
                "visual_regions/page_001_visual_region_01.png",
                Path(".."),
            ),
            "visual_regions/page_001_visual_region_01.png",
        )

        # End-to-end pipeline run with a relative output directory.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_path = root / "sample.pdf"
            doc = fitz.open()
            page = doc.new_page(width=400, height=400)
            page.insert_text((40, 40), "Heading", fontsize=14)
            shape = page.new_shape()
            shape.draw_rect(fitz.Rect(40, 80, 200, 180))
            shape.draw_circle(fitz.Point(120, 130), 30)
            shape.finish(color=(0, 0, 0), width=1.0)
            shape.commit()
            doc.save(pdf_path)
            doc.close()

            prev_cwd = Path.cwd()
            try:
                os.chdir(root)
                rel_output = Path("output/run")
                with contextlib.redirect_stdout(io.StringIO()):
                    run(RunConfig(source_pdf=pdf_path, output_dir=rel_output))
                manifest = json.loads(
                    (rel_output / "triage_manifest.json").read_text(
                        encoding="utf-8"
                    )
                )
                markdown = (
                    rel_output / "document_with_reflowed_text_and_tables.md"
                ).read_text(encoding="utf-8")
                self.assertGreaterEqual(len(manifest["items"]), 1)
                for item in manifest["items"]:
                    asset_path = item["asset_path"]
                    self.assertIsNotNone(asset_path)
                    self.assertFalse(asset_path.startswith("output/run/"))
                    self.assertTrue((rel_output / asset_path).is_file())
                    self.assertIn(asset_path, markdown)
            finally:
                os.chdir(prev_cwd)

    def test_scanned_page_asset_path_is_not_double_stripped_when_output_dir_shares_subdir_name(
        self,
    ) -> None:
        # Reproduce both relative (`Path("scanned_pages")`) and absolute
        # (`root / "scanned_pages"`) output dirs matching the scanned-page subdir,
        # plus `source_images` output dir when reusing a full-page raster asset.
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tile_png = root / "tile.png"
            Image.new("RGB", (200, 100), color=(210, 210, 210)).save(tile_png)

            # Page 1: two half-page tiled images (union 100%, each 50% < 90%)
            # -> rendered_full_page -> scanned_pages/page_001.png.
            # Page 2: one full-page image (100% >= 90%)
            # -> reused_full_page_asset -> source_images/...
            pdf_path = root / "tiled_and_full_scan.pdf"
            doc = fitz.open()
            page1 = doc.new_page(width=400, height=400)
            page1.insert_image(fitz.Rect(0, 0, 400, 200), filename=str(tile_png))
            page1.insert_image(
                fitz.Rect(0, 200, 400, 400), filename=str(tile_png)
            )
            page2 = doc.new_page(width=400, height=400)
            page2.insert_image(
                fitz.Rect(0, 0, 400, 400),
                filename=str(tile_png),
                keep_proportion=False,
            )
            doc.save(pdf_path)
            doc.close()

            prev_cwd = Path.cwd()
            try:
                os.chdir(root)
                for output_dir in (
                    Path("scanned_pages"),
                    root / "scanned_pages",
                    Path("source_images"),
                    root / "source_images",
                ):
                    with contextlib.redirect_stdout(io.StringIO()):
                        run(
                            RunConfig(
                                source_pdf=pdf_path,
                                output_dir=output_dir,
                            )
                        )
                    manifest = json.loads(
                        (output_dir / "triage_manifest.json").read_text(
                            encoding="utf-8"
                        )
                    )
                    self.assertEqual(len(manifest["pages"]), 2)
                    p1, p2 = manifest["pages"]
                    self.assertTrue(p1["needs_ocr"])
                    self.assertEqual(
                        p1["asset_path"],
                        "scanned_pages/page_001.png",
                    )
                    self.assertTrue((output_dir / p1["asset_path"]).is_file())

                    self.assertTrue(p2["needs_ocr"])
                    self.assertTrue(
                        p2["asset_path"].startswith("source_images/"),
                        f"unexpected asset_path for {output_dir}: {p2['asset_path']}",
                    )
                    self.assertTrue((output_dir / p2["asset_path"]).is_file())

                    page_items = {
                        item["page_number"]: item
                        for item in manifest["items"]
                        if item["kind"] == "page"
                    }
                    self.assertEqual(
                        page_items[1]["asset_path"],
                        "scanned_pages/page_001.png",
                    )
                    self.assertEqual(
                        page_items[2]["asset_path"],
                        p2["asset_path"],
                    )
            finally:
                os.chdir(prev_cwd)

    def test_evaluate_page_triage_distinguishes_scans_from_rich_native_pages(
        self,
    ) -> None:
        page_rect = fitz.Rect(0, 0, 600, 800)

        # Full-page raster divider with only a page number -> scanned_page
        divider = evaluate_page_triage(
            page_number=3,
            page_rect=page_rect,
            text_lines=[{"bbox": fitz.Rect(290, 760, 310, 775), "text": "1"}],
            source_images=[{"bbox": fitz.Rect(0, 0, 600, 800)}],
            raw_drawings=[],
        )
        self.assertTrue(divider["needs_ocr"])
        self.assertEqual(divider["page_kind"], "scanned_page")
        self.assertEqual(divider["escalation_target"], "scanned_page")
        self.assertIn("full_page_raster_no_text", divider["reason_codes"])

        # Rich native page with large background/figure (like Beckhoff p13) -> digital_native
        rich_native = evaluate_page_triage(
            page_number=13,
            page_rect=page_rect,
            text_lines=[
                {
                    "bbox": fitz.Rect(40, 60 + idx * 18, 500, 74 + idx * 18),
                    "text": f"Safety instruction line {idx} with details",
                }
                for idx in range(8)
            ],
            source_images=[{"bbox": fitz.Rect(0, 0, 580, 760)}],
            raw_drawings=[],
        )
        self.assertFalse(rich_native["needs_ocr"])
        self.assertEqual(rich_native["page_kind"], "digital_native")
        self.assertEqual(rich_native["escalation_target"], "none")

        # Cover page with >= 40 native chars on a full-page image -> digital_native
        cover = evaluate_page_triage(
            page_number=1,
            page_rect=page_rect,
            text_lines=[
                {
                    "bbox": fitz.Rect(40, 100, 500, 130),
                    "text": "XPlanar Planar Motor System Operating Manual 2026",
                }
            ],
            source_images=[{"bbox": fitz.Rect(0, 0, 600, 800)}],
            raw_drawings=[],
        )
        self.assertFalse(cover["needs_ocr"])
        self.assertEqual(cover["page_kind"], "digital_native")

        # Garbled text encoding -> scanned_page
        garbled = evaluate_page_triage(
            page_number=7,
            page_rect=page_rect,
            text_lines=[
                {
                    "bbox": fitz.Rect(40, 100, 500, 120),
                    "text": "\ufffd" * 20 + "abc",
                }
            ],
            source_images=[],
            raw_drawings=[],
        )
        self.assertTrue(garbled["needs_ocr"])
        self.assertIn("garbled_native_text_encoding", garbled["reason_codes"])

    def test_resolve_scanned_page_asset_reuses_full_page_image_or_renders_fallback(
        self,
    ) -> None:
        page_rect = fitz.Rect(0, 0, 600, 800)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            reused_file = out / "source_images" / "page_003_composite_01.png"
            reused_file.parent.mkdir(parents=True, exist_ok=True)
            reused_file.write_bytes(b"fake-png")

            base_triage = {
                "page_number": 3,
                "needs_ocr": True,
                "asset_path": None,
                "asset_source": None,
                "reused_item_id": None,
            }
            resolved = resolve_scanned_page_asset(
                page=object(),
                page_rect=page_rect,
                page_number=3,
                page_triage=dict(base_triage),
                source_image_records=[
                    {
                        "claim_id": "page#3:source_image#1",
                        "output_path": str(reused_file),
                        "render_bbox": [0, 0, 600, 800],
                        "claim_resolution": {"active": True},
                    }
                ],
                visual_region_records=[],
                output_dir=out,
            )
            self.assertEqual(
                resolved["asset_path"],
                "source_images/page_003_composite_01.png",
            )
            self.assertEqual(resolved["asset_source"], "reused_full_page_asset")
            self.assertEqual(resolved["reused_item_id"], "page#3:source_image#1")

            # Fallback renders scanned_pages/page_004.png when no full-page asset exists.
            doc = fitz.open()
            page = doc.new_page(width=200, height=200)
            fallback_triage = dict(base_triage, page_number=4)
            rendered = resolve_scanned_page_asset(
                page=page,
                page_rect=page.rect,
                page_number=4,
                page_triage=fallback_triage,
                source_image_records=[],
                visual_region_records=[],
                output_dir=out,
            )
            doc.close()
            self.assertEqual(rendered["asset_path"], "scanned_pages/page_004.png")
            self.assertEqual(rendered["asset_source"], "rendered_full_page")
            self.assertTrue((out / "scanned_pages" / "page_004.png").is_file())

    def test_triage_table_record_respects_null_cell_ratio_and_complexity(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            csv_file = out / "tables" / "page_001_table_01.csv"
            img_file = (
                out / "table_images_auto_rotated" / "page_001_table_01.png"
            )

            # Clean pure-text Markdown table -> escalation_target = "none"
            clean = triage_table_record(
                {
                    "page_number": 1,
                    "table_number": 1,
                    "claim_id": "page#1:table#1",
                    "rendered_as_image": False,
                    "force_pure_text_markdown": True,
                    "has_complex_visual_content": False,
                    "csv_rotation_degrees": 0,
                    "detection_source": "pymupdf_native",
                    "raw_row_count": 3,
                    "raw_column_count": 3,
                    "grid_cell_count": 9,
                    "raw_data": [
                        ["A", "B", "C"],
                        ["1", "2", "3"],
                        ["4", "5", "6"],
                    ],
                    "csv_path": str(csv_file),
                },
                output_dir=out,
            )
            self.assertEqual(clean["escalation_target"], "none")
            self.assertEqual(clean["escalation_priority"], "none")
            self.assertEqual(clean["csv_path"], "tables/page_001_table_01.csv")

            # Pure-text Markdown table with >= 25% merged (None) cells -> escalate!
            merged_pure_text = triage_table_record(
                {
                    "page_number": 1,
                    "table_number": 2,
                    "claim_id": "page#1:table#2",
                    "rendered_as_image": False,
                    "force_pure_text_markdown": True,
                    "has_complex_visual_content": False,
                    "csv_rotation_degrees": 0,
                    "detection_source": "pymupdf_native",
                    "raw_row_count": 4,
                    "raw_column_count": 2,
                    "grid_cell_count": 8,
                    "raw_data": [
                        ["Header", None],
                        ["Row1", "Val1"],
                        ["Row2", None],
                        ["Row3", "Val3"],
                    ],
                    "csv_path": str(csv_file),
                },
                output_dir=out,
            )
            self.assertEqual(merged_pure_text["escalation_target"], "table")
            self.assertEqual(merged_pure_text["escalation_priority"], "high")
            self.assertIn(
                "table_merged_or_sparse_cells",
                merged_pure_text["reason_codes"],
            )

            # Rotated image-bearing table -> high priority escalation with relative asset_path
            complex_table = triage_table_record(
                {
                    "page_number": 1,
                    "table_number": 3,
                    "claim_id": "page#1:table#3",
                    "rendered_as_image": True,
                    "has_complex_visual_content": True,
                    "visual_content_metadata": {
                        "image_block_count": 2,
                        "non_rule_drawing_count": 5,
                        "math_font_line_count": 0,
                    },
                    "csv_rotation_degrees": 90,
                    "detection_source": "geometry_fallback",
                    "raw_row_count": 4,
                    "raw_column_count": 4,
                    "grid_cell_count": 16,
                    "raw_data": [["x"] * 4 for _ in range(4)],
                    "image_path": str(img_file),
                    "csv_path": str(csv_file),
                },
                output_dir=out,
            )
            self.assertEqual(complex_table["escalation_target"], "table")
            self.assertEqual(complex_table["escalation_priority"], "high")
            self.assertEqual(
                complex_table["asset_path"],
                "table_images_auto_rotated/page_001_table_01.png",
            )
            self.assertEqual(
                complex_table["reason_codes"],
                [
                    "table_has_embedded_images",
                    "table_auto_rotated",
                    "table_fallback_detector:geometry_fallback",
                    "table_has_non_rule_vectors",
                    "rendered_as_table_image",
                ],
            )

    def test_build_triage_manifest_deduplicates_suppressed_and_supersedes_scanned_children(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            scan_img = out / "source_images" / "page_003_composite_01.png"
            vis_img = out / "visual_regions" / "page_005_region_01.png"
            suppressed_img = out / "visual_regions" / "page_005_region_02.png"

            manifest = build_triage_manifest(
                source_pdf=Path("demo.pdf"),
                output_dir=out,
                pages=[
                    {
                        "page_number": 3,
                        "emitted_markdown_claim_ids": ["page#3:source_image#1"],
                        "page_triage": {
                            "page_number": 3,
                            "page_kind": "scanned_page",
                            "needs_ocr": True,
                            "escalation_target": "scanned_page",
                            "escalation_priority": "high",
                            "native_confidence": 0.05,
                            "confidence_tier": "low",
                            "reason_codes": ["full_page_raster_no_text"],
                            "bbox": [0, 0, 600, 800],
                            "asset_path": str(scan_img),
                            "asset_source": "reused_full_page_asset",
                            "reused_item_id": "page#3:source_image#1",
                            "metrics": {},
                        },
                    },
                    {
                        "page_number": 5,
                        "emitted_markdown_claim_ids": [
                            "page#5:visual_region#1"
                        ],
                        "page_triage": {
                            "page_number": 5,
                            "page_kind": "digital_native",
                            "needs_ocr": False,
                            "escalation_target": "none",
                            "escalation_priority": "none",
                            "native_confidence": 0.95,
                            "confidence_tier": "high",
                            "reason_codes": ["native_text_sufficient"],
                            "bbox": [0, 0, 600, 800],
                            "asset_path": None,
                            "asset_source": None,
                            "reused_item_id": None,
                            "metrics": {},
                        },
                    },
                ],
                tables=[
                    # Composite-suppressed table should NOT appear in items[].
                    {
                        "page_number": 5,
                        "table_number": 1,
                        "claim_id": "page#5:table#1",
                        "output_suppressed_by_composite": True,
                        "claimed_by_visual_region": True,
                        "claim_resolution": {"active": True},
                    }
                ],
                visual_regions=[
                    {
                        "page_number": 5,
                        "region_number": 1,
                        "claim_id": "page#5:visual_region#1",
                        "output_path": str(vis_img),
                        "render_bbox": [10, 10, 300, 300],
                        "drawing_count": 30,
                        "native_text_lines": [{"text": "Label A"}],
                        "claim_resolution": {"active": True},
                    },
                    # Suppressed visual candidate must NOT appear in items[].
                    {
                        "page_number": 5,
                        "region_number": 2,
                        "claim_id": "page#5:visual_region#2",
                        "output_path": str(suppressed_img),
                        "render_bbox": [10, 10, 100, 100],
                        "claim_resolution": {"active": False},
                    },
                ],
                source_images=[
                    {
                        "page_number": 3,
                        "claim_id": "page#3:source_image#1",
                        "mode": "rendered_composite",
                        "output_path": str(scan_img),
                        "render_bbox": [0, 0, 600, 800],
                        "claim_resolution": {"active": True},
                    },
                    # Filtered small image must NOT appear in items[].
                    {
                        "page_number": 5,
                        "claim_id": "page#5:source_image#2",
                        "mode": "filtered_small_image",
                        "output_path": None,
                        "claim_resolution": {"active": True},
                    },
                ],
                formula_regions=[],
            )

        self.assertEqual(manifest["summary"]["scanned_page_count"], 1)
        self.assertEqual(manifest["summary"]["scanned_page_numbers"], [3])
        self.assertEqual(manifest["summary"]["superseded_item_count"], 1)
        # Only 2 active escalations: page#3 (scanned_page) and page#5:visual_region#1 (visual_region).
        self.assertEqual(manifest["summary"]["active_escalation_count"], 2)

        by_id = {item["item_id"]: item for item in manifest["items"]}
        self.assertEqual(
            set(by_id),
            {"page#3", "page#3:source_image#1", "page#5:visual_region#1"},
        )
        self.assertEqual(
            by_id["page#3"]["asset_path"],
            "source_images/page_003_composite_01.png",
        )
        self.assertTrue(
            by_id["page#3:source_image#1"]["superseded_by_page_escalation"]
        )
        self.assertEqual(
            by_id["page#3:source_image#1"]["escalation_target"],
            "none",
        )
        self.assertEqual(
            by_id["page#5:visual_region#1"]["asset_path"],
            "visual_regions/page_005_region_01.png",
        )
        self.assertEqual(
            by_id["page#5:visual_region#1"]["native_text_anchor"]["lines"],
            ["Label A"],
        )

    def test_triage_source_image_and_formula_records(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            icon = triage_source_image_record(
                {
                    "page_number": 2,
                    "claim_id": "page#2:source_image#1",
                    "mode": "direct_copy",
                    "output_path": str(out / "source_images" / "icon.png"),
                    "output_width": 64,
                    "output_height": 64,
                },
                output_dir=out,
            )
            self.assertEqual(icon["escalation_priority"], "low")
            self.assertEqual(icon["reason_codes"][0], "small_icon_image")

            composite_img = triage_source_image_record(
                {
                    "page_number": 2,
                    "claim_id": "page#2:source_image#2",
                    "mode": "rendered_composite",
                    "reason": ["vector_overlay", "text_overlay"],
                    "output_path": str(out / "source_images" / "comp.png"),
                    "output_width": 400,
                    "output_height": 300,
                    "native_text_lines": [{"text": "Label 1"}],
                },
                output_dir=out,
            )
            self.assertEqual(
                composite_img["reason_codes"],
                [
                    "text_overlay",
                    "vector_overlay",
                    "source_image_rendered_composite",
                    "contains_native_text_labels",
                ],
            )

            latex_formula = triage_formula_record(
                {
                    "page_number": 2,
                    "formula_number": 1,
                    "output_mode": "latex",
                    "output_path": None,
                    "latex": "E = mc^2",
                },
                output_dir=out,
            )
            self.assertEqual(latex_formula["escalation_target"], "none")

            visual_region = triage_visual_region_record(
                {
                    "page_number": 2,
                    "region_number": 1,
                    "claim_id": "page#2:visual_region#1",
                    "output_path": str(
                        out / "visual_regions" / "page_002_region_01.png"
                    ),
                    "drawing_count": 5,
                    "native_text_lines": [{"text": "Step 1"}],
                },
                output_dir=out,
            )
            self.assertEqual(visual_region["escalation_priority"], "medium")
            self.assertEqual(
                visual_region["reason_codes"],
                [
                    "coarse_vector_visual_region",
                    "contains_native_text_labels",
                ],
            )

            dense_visual = triage_visual_region_record(
                {
                    "page_number": 2,
                    "region_number": 2,
                    "claim_id": "page#2:visual_region#2",
                    "output_path": str(
                        out / "visual_regions" / "page_002_region_02.png"
                    ),
                    "drawing_count": 45,
                    "included_image_count": 1,
                    "output_group_active": True,
                    "native_text_lines": [],
                },
                output_dir=out,
            )
            self.assertEqual(
                dense_visual["reason_codes"],
                [
                    "no_native_text",
                    "composite_table_visual_group",
                    "high_vector_complexity",
                    "embedded_source_images",
                    "coarse_vector_visual_region",
                ],
            )


if __name__ == "__main__":
    unittest.main()
