from __future__ import annotations

import unittest

import pymupdf as fitz

from nativePDF_structurer.inventory import PageInventory


class PageInventoryContractTests(unittest.TestCase):
    def _inventory(self) -> tuple[PageInventory, dict, dict, dict]:
        drawing = {
            "rect": fitz.Rect(0, 0, 20, 20),
            "items": [
                (
                    "l",
                    fitz.Point(0, 0),
                    fitz.Point(20, 20),
                )
            ],
        }
        image = {"bbox": fitz.Rect(30, 0, 40, 10)}
        text = {"bbox": fitz.Rect(0, 30, 40, 40), "text": "demo"}
        inventory = PageInventory(
            page_number=1,
            page_rect=fitz.Rect(0, 0, 100, 100),
            drawings=[drawing],
            image_blocks=[image],
            text_lines=[text],
        )
        return inventory, drawing, image, text

    def test_inventory_registers_stable_payload_ids(self) -> None:
        inventory, drawing, image, text = self._inventory()

        self.assertEqual(inventory.ids_of_kind("drawing"), ["d:0"])
        self.assertEqual(inventory.ids_of_kind("image"), ["i:0"])
        self.assertEqual(inventory.ids_of_kind("text"), ["t:0"])
        self.assertEqual(inventory.id_for_payload(drawing, "drawing"), "d:0")
        self.assertEqual(inventory.id_for_payload(image, "image"), "i:0")
        self.assertEqual(inventory.id_for_payload(text, "text"), "t:0")
        self.assertEqual(
            inventory.ids_for_payloads([drawing, drawing], "drawing"),
            ["d:0"],
        )

    def test_logical_containers_have_separate_kinds(self) -> None:
        inventory, *_ = self._inventory()

        table_id = inventory.register_table_container(
            table_number=1,
            bbox=fitz.Rect(0, 0, 20, 20),
            payload={"kind": "table"},
        )
        visual_id = inventory.register_visual_container(
            container_number=1,
            bbox=fitz.Rect(0, 0, 20, 20),
            payload={"kind": "visual"},
        )

        self.assertEqual(table_id, "tc:0")
        self.assertEqual(visual_id, "vc:0")
        self.assertTrue(inventory.entry(table_id)["labels"]["logical_table_container"])
        self.assertTrue(inventory.entry(visual_id)["labels"]["closed_visual_container"])

    def test_conflict_resolution_lazily_refines_drawing_items(self) -> None:
        inventory, *_ = self._inventory()
        claims = [
            {
                "claim_id": "page#1:table#1",
                "detector": "table_detector",
                "confidence": 0.9,
                "claimed_element_ids": ["d:0"],
                "feature_element_ids": ["d:0"],
                "bbox": [0, 0, 20, 20],
            },
            {
                "claim_id": "page#1:visual_region#1",
                "detector": "visual_region",
                "confidence": 1.0,
                "claimed_element_ids": ["d:0"],
                "feature_element_ids": ["d:0"],
                "bbox": [0, 0, 20, 20],
            },
        ]

        resolution = inventory.resolve_conflicts(claims)

        self.assertIn("di:0:0", inventory.entries)
        self.assertEqual(resolution["invalid_element_reference_count"], 0)
        self.assertGreaterEqual(resolution["conflict_element_count"], 1)
        table_result = next(
            item
            for item in resolution["candidates"]
            if item["claim_id"] == "page#1:table#1"
        )
        visual_result = next(
            item
            for item in resolution["candidates"]
            if item["claim_id"] == "page#1:visual_region#1"
        )
        self.assertEqual(table_result["won_feature_count"], 1)
        self.assertEqual(visual_result["won_feature_count"], 0)

    def test_resolve_conflict_reports_exact_tiebreaker_reason(self) -> None:
        inventory, *_ = self._inventory()

        def make_claim(
            claim_id: str,
            detector: str,
            confidence: float,
            features: list[str],
        ) -> dict:
            return {
                "claim_id": claim_id,
                "detector": detector,
                "confidence": confidence,
                "claimed_element_ids": list(features),
                "feature_element_ids": list(features),
                "feature_count": len(features),
                "bbox": [0, 0, 20, 20],
            }

        res_priority = inventory.resolve_conflict(
            "d:0",
            [
                make_claim("page#1:table#1", "table_detector", 0.5, ["d:0"]),
                make_claim("page#1:visual#1", "visual_region", 0.9, ["d:0"]),
            ],
        )
        self.assertEqual(res_priority["resolution_reason"], "detector_priority")
        self.assertEqual(res_priority["winner_claim_id"], "page#1:table#1")

        res_confidence = inventory.resolve_conflict(
            "d:0",
            [
                make_claim("page#1:visual#1", "visual_region", 0.6, ["d:0"]),
                make_claim("page#1:visual#2", "visual_region", 0.9, ["d:0"]),
            ],
        )
        self.assertEqual(res_confidence["resolution_reason"], "confidence")
        self.assertEqual(res_confidence["winner_claim_id"], "page#1:visual#2")

        res_features = inventory.resolve_conflict(
            "d:0",
            [
                make_claim("page#1:visual#1", "visual_region", 0.8, ["d:0"]),
                make_claim(
                    "page#1:visual#2",
                    "visual_region",
                    0.8,
                    ["d:0", "i:0"],
                ),
            ],
        )
        self.assertEqual(res_features["resolution_reason"], "feature_count")
        self.assertEqual(res_features["winner_claim_id"], "page#1:visual#2")

        res_id = inventory.resolve_conflict(
            "d:0",
            [
                make_claim("page#1:visual#2", "visual_region", 0.8, ["d:0"]),
                make_claim("page#1:visual#1", "visual_region", 0.8, ["d:0"]),
            ],
        )
        self.assertEqual(res_id["resolution_reason"], "stable_claim_id")
        self.assertEqual(res_id["winner_claim_id"], "page#1:visual#1")

    def test_spatial_grid_matches_linear_scan_with_overflow_and_dynamic_items(
        self,
    ) -> None:
        drawings = [
            {
                "rect": fitz.Rect(
                    (idx % 10) * 50,
                    (idx // 10) * 50,
                    (idx % 10) * 50 + 30,
                    (idx // 10) * 50 + 30,
                ),
                "items": [],
            }
            for idx in range(50)
        ]
        # Add an oversized drawing that triggers the overflow bucket
        drawings.append(
            {
                "rect": fitz.Rect(-5000, -5000, 5000, 5000),
                "items": [],
            }
        )
        inventory = PageInventory(
            page_number=1,
            page_rect=fitz.Rect(0, 0, 600, 600),
            drawings=drawings,
            image_blocks=[],
            text_lines=[],
        )
        query = fitz.Rect(45, 45, 160, 160)
        grid_touch = inventory.ids_touching_rect(query, kinds=("drawing",))
        grid_center = inventory.ids_centred_in(query, kinds=("drawing",))

        linear_touch = [
            element_id
            for element_id in inventory.ids_of_kind("drawing")
            for bbox in [inventory.bbox_of(element_id)]
            if not (
                bbox.x1 < query.x0
                or bbox.x0 > query.x1
                or bbox.y1 < query.y0
                or bbox.y0 > query.y1
            )
        ]
        linear_center = [
            element_id
            for element_id in inventory.ids_of_kind("drawing")
            if query.contains(
                fitz.Point(
                    (inventory.bbox_of(element_id).x0 + inventory.bbox_of(element_id).x1) / 2.0,
                    (inventory.bbox_of(element_id).y0 + inventory.bbox_of(element_id).y1) / 2.0,
                )
            )
        ]
        self.assertEqual(grid_touch, linear_touch)
        self.assertEqual(grid_center, linear_center)
        self.assertIn("d:50", grid_touch)
        self.assertIn("drawing", inventory._grid_by_kind)

        # Registering another drawing after the grid exists must update it.
        extra_drawing = {"rect": fitz.Rect(70, 70, 90, 90), "items": []}
        inventory._register(
            element_id="d:51",
            kind="drawing",
            source_index=51,
            bbox=extra_drawing["rect"],
            payload=extra_drawing,
        )
        self.assertIn(
            "d:51",
            inventory.ids_touching_rect(query, kinds=("drawing",)),
        )


if __name__ == "__main__":
    unittest.main()
