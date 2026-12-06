from __future__ import annotations

# import types
import unittest

import pymupdf as fitz

from nativePDF_structurer.cross_detector_ownership import (
    CrossDetectorOwnershipDependencies,
    build_table_visual_composite_output_groups,
    build_visual_text_block_keys,
    evaluate_source_cluster_local_bridge,
    finalize_table_visual_composite_output_groups,
    resolve_table_visual_candidate_ownership,
)
from nativePDF_structurer.inventory import PageInventory
from nativePDF_structurer.text_ownership import (
    build_stage_f_text_ownership_preview,
)


class CrossDetectorOwnershipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dependencies = CrossDetectorOwnershipDependencies(
            ownership_overlap_threshold=0.65,
            source_cluster_explanation_ratio=0.80,
            object_peer_overlap_ratio=0.10,
            rect_is_mostly_inside_any=lambda **_: False,
        )

    def test_overlap_ownership_prefers_larger_visual_region(self) -> None:
        decisions, suppressed = resolve_table_visual_candidate_ownership(
            table_candidates=[
                {
                    "bbox": (10, 10, 30, 30),
                    "will_emit_if_unclaimed": True,
                }
            ],
            visual_region_rects=[fitz.Rect(0, 0, 100, 100)],
            dependencies=self.dependencies,
        )

        self.assertTrue(decisions[0]["claimed_by_visual_region"])
        self.assertEqual(decisions[0]["visual_region_index"], 0)
        self.assertEqual(suppressed, set())

    def test_source_cluster_bridge_rejects_page_placeholder(self) -> None:
        page_rect = fitz.Rect(0, 0, 100, 100)
        local = evaluate_source_cluster_local_bridge(
            source_cluster_rect=fitz.Rect(10, 10, 50, 50),
            table_rect=fitz.Rect(10, 10, 30, 30),
            visual_rect=fitz.Rect(25, 25, 70, 70),
            page_rect=page_rect,
            dependencies=self.dependencies,
        )
        placeholder = evaluate_source_cluster_local_bridge(
            source_cluster_rect=page_rect,
            table_rect=fitz.Rect(10, 10, 30, 30),
            visual_rect=fitz.Rect(25, 25, 70, 70),
            page_rect=page_rect,
            dependencies=self.dependencies,
        )

        self.assertTrue(local["source_cluster_is_specific"])
        self.assertFalse(placeholder["source_cluster_is_specific"])
        self.assertFalse(placeholder["source_cluster_is_local_bridge"])

    def test_visual_text_block_keys_use_nearest_body_lines(self) -> None:
        text_a = {"bbox": fitz.Rect(0, 10, 20, 15), "text": "before"}
        text_inside = {"bbox": fitz.Rect(10, 22, 20, 26), "text": "inside"}
        text_b = {"bbox": fitz.Rect(0, 45, 20, 50), "text": "after"}
        inventory = PageInventory(
            page_number=1,
            page_rect=fitz.Rect(0, 0, 100, 100),
            drawings=[],
            image_blocks=[],
            text_lines=[text_a, text_inside, text_b],
        )
        keys = build_visual_text_block_keys(
            page_inventory=inventory,
            text_lines=[text_a, text_inside, text_b],
            table_candidates=[
                {
                    "table_number": 1,
                    "bbox": fitz.Rect(10, 20, 40, 40),
                    "structurally_valid_table": True,
                    "will_emit_if_unclaimed": True,
                }
            ],
            visual_records=[],
            excluded_header_footer_rects=[],
            dependencies=self.dependencies,
        )

        self.assertEqual(keys["page#1:table#1"], ("t:0", "t:2"))
        self.assertGreater(float(keys["__top_band_tolerance__"][0]), 0.0)

    def test_build_composite_group_keeps_claim_roles(self) -> None:
        table = {
            "table_number": 1,
            "bbox": fitz.Rect(10, 10, 30, 30),
            "structurally_valid_table": True,
            "will_emit_if_unclaimed": True,
            "table_has_complex_visual_content": True,
            "source_cluster_bbox": fitz.Rect(8, 8, 40, 40),
        }
        visual = {
            "claim_id": "page#1:visual_region#1",
            "content_bbox": fitz.Rect(0, 0, 50, 50),
            "bbox": fitz.Rect(0, 0, 50, 50),
        }
        table_claim = {
            "claim_id": "page#1:table#1",
            "metadata": {},
            "reason_codes": [],
        }
        visual_claim = {
            "claim_id": "page#1:visual_region#1",
            "metadata": {"text_element_ids": []},
            "reason_codes": [],
        }
        drawing = {"rect": fitz.Rect(10, 10, 30, 10)}
        inventory = PageInventory(
            page_number=1,
            page_rect=fitz.Rect(0, 0, 100, 100),
            drawings=[drawing],
            image_blocks=[],
            text_lines=[],
        )

        groups = build_table_visual_composite_output_groups(
            page_number=1,
            page_rect=fitz.Rect(0, 0, 100, 100),
            page_inventory=inventory,
            text_lines=[],
            excluded_header_footer_rects=[],
            table_candidates=[table],
            visual_records=[visual],
            visual_markdown_elements=[{"claim_id": visual["claim_id"]}],
            table_claims=[table_claim],
            visual_claims=[visual_claim],
            dependencies=self.dependencies,
        )

        self.assertEqual(len(groups), 1)
        self.assertEqual(
            groups[0]["renderer_claim_id"],
            "page#1:visual_region#1",
        )
        self.assertEqual(
            groups[0]["member_table_claim_ids"],
            ["page#1:table#1"],
        )
        self.assertEqual(table["output_group_role"], "member_table")
        self.assertEqual(visual["output_group_role"], "renderer")

    def test_composite_finalization_unions_member_owned_bbox_and_captures_gap_text(
        self,
    ) -> None:
        group = {
            "output_group_id": "page#1:composite_visual#1",
            "renderer_claim_id": "page#1:visual_region#1",
            "member_claim_ids": [
                "page#1:visual_region#1",
                "page#1:table#1",
            ],
            "member_table_claim_ids": ["page#1:table#1"],
            "member_table_bboxes": [[10.0, 20.0, 80.0, 60.0]],
            "member_table_text_element_ids": [],
            "member_visual_claim_ids": [],
            "member_visual_bboxes": [],
            "member_visual_text_element_ids": [],
            "relations": [
                {
                    "table_claim_id": "page#1:table#1",
                    "table_bbox": [10.0, 20.0, 80.0, 60.0],
                    "table_text_element_ids": [],
                }
            ],
            "visual_relations": [],
        }
        visual_record = {
            "claim_id": "page#1:visual_region#1",
            "bbox": [5.0, 5.0, 90.0, 30.0],
            "content_bbox": [5.0, 5.0, 90.0, 30.0],
        }
        visual_markdown = {"claim_id": "page#1:visual_region#1"}
        visual_claim = {
            "claim_id": "page#1:visual_region#1",
            "detector": "visual_region_detector",
            "metadata": {},
            "bbox": [5.0, 5.0, 90.0, 30.0],
        }
        table_claim = {
            "claim_id": "page#1:table#1",
            "detector": "table_detector",
            "metadata": {},
            "bbox": [10.0, 20.0, 80.0, 60.0],
        }
        resolution = {
            "candidates": [
                {
                    "claim_id": "page#1:visual_region#1",
                    "survives_preview": True,
                    "owned_feature_bbox": [5.0, 5.0, 90.0, 30.0],
                },
                {
                    "claim_id": "page#1:table#1",
                    "survives_preview": True,
                    # Member table won bottom drawing extending down to y=85.
                    "owned_feature_bbox": [10.0, 20.0, 80.0, 85.0],
                },
            ]
        }

        summary = finalize_table_visual_composite_output_groups(
            output_groups=[group],
            resolution=resolution,
            table_candidates=[{"table_number": 1}],
            visual_records=[visual_record],
            visual_markdown_elements=[visual_markdown],
            table_claims=[table_claim],
            visual_claims=[visual_claim],
            dependencies=self.dependencies,
        )

        self.assertEqual(summary["active_group_count"], 1)
        self.assertEqual(
            group["composite_structure_bbox"],
            [5.0, 5.0, 90.0, 85.0],
        )
        self.assertEqual(
            visual_record["composite_structure_bbox"],
            [5.0, 5.0, 90.0, 85.0],
        )
        self.assertEqual(
            visual_claim["metadata"]["composite_structure_bbox"],
            [5.0, 5.0, 90.0, 85.0],
        )

        # Stage F text ownership should evaluate gap/boundary text against the union.
        gap_line = {"bbox": fitz.Rect(20, 68, 60, 78), "text": "Bottom callout"}
        inventory = PageInventory(
            page_number=1,
            page_rect=fitz.Rect(0, 0, 100, 100),
            drawings=[],
            image_blocks=[],
            text_lines=[gap_line],
        )
        preview = build_stage_f_text_ownership_preview(
            inventory=inventory,
            claims=[visual_claim, table_claim],
            resolution=resolution,
            emitted_claim_ids={"page#1:visual_region#1"},
            overlap_threshold=0.50,
        )
        self.assertEqual(
            preview["owner_by_text_element_id"].get("t:0"),
            "page#1:visual_region#1",
        )


if __name__ == "__main__":
    unittest.main()
