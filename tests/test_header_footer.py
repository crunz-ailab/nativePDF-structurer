from __future__ import annotations

import tempfile
import types
import unittest
from pathlib import Path

import pymupdf as fitz

from nativePDF_structurer.debug_reports import (
    serialize_header_footer_templates,
    write_header_footer_report,
)
from nativePDF_structurer.header_footer import (
    build_header_footer_templates,
    confirmed_header_footer_image_exclusion_rects,
    detect_page_header_footer_bands,
    extract_header_footer_candidates,
    extract_header_text_for_markdown,
    filter_confirmed_header_footer_drawings,
    header_footer_candidates_match,
    merge_edge_drawing_candidates,
    merge_footer_drawing_candidates,
    page_size_bucket_key,
    preserved_page_number_line_rects,
    select_header_footer_sample_pages,
)


def _text_block(
    text: str,
    bbox: tuple[float, float, float, float],
    *,
    size: float = 8.0,
    direction: tuple[float, float] = (1.0, 0.0),
) -> dict:
    return {
        "type": 0,
        "bbox": bbox,
        "lines": [
            {
                "bbox": bbox,
                "dir": direction,
                "spans": [{"text": text, "size": size}],
            }
        ],
    }


def _image_block(
    bbox: tuple[float, float, float, float],
    payload: bytes = b"logo",
) -> dict:
    return {
        "type": 1,
        "bbox": bbox,
        "image": payload,
        "ext": "png",
        "width": 20,
        "height": 10,
    }


class _FakePage:
    def __init__(
        self,
        index: int,
        rect: fitz.Rect | None = None,
        blocks: list[dict] | None = None,
        drawings: list[dict] | None = None,
    ) -> None:
        self.number = index
        self.rect = rect or fitz.Rect(0, 0, 595, 842)
        self._blocks = list(blocks or [])
        self._drawings = list(drawings or [])
        self.get_text_calls = 0

    def get_text(self, *_args, **_kwargs) -> dict:
        self.get_text_calls += 1
        return {"blocks": self._blocks}

    def get_drawings(self) -> list[dict]:
        return list(self._drawings)


class _FakeDoc:
    def __init__(self, pages: list[_FakePage]) -> None:
        self._pages = pages
        self.page_count = len(pages)

    def load_page(self, index: int) -> _FakePage:
        return self._pages[index]


def _default_build_kwargs() -> dict:
    return {
        "sample_start_page": 2,
        "sample_max_page": 20,
        "candidate_count": 8,
        "detect_footer": True,
        "minimum_matched_objects_by_edge": {"header": 2, "footer": 1},
        "minimum_support_ratio_by_edge": {"header": 0.60, "footer": 0.45},
        "edge_page_ratio_by_edge": {"header": 0.18, "footer": 0.08},
        "edge_tolerance_points": 3.0,
        "height_tolerance_points": 1.0,
        "x_tolerance_points": 2.0,
        "max_background_area_page_ratio": 0.80,
        "image_content_signature": lambda data: (
            data.decode("latin1") if data else None
        ),
        "drawing_content_signature": lambda drawing: str(
            drawing.get("sig", "d")
        ),
        "max_sample_pages": 24,
        "minimum_page_support_floor": 3,
    }


def _default_detect_kwargs() -> dict:
    return {
        "detect_footer": True,
        "minimum_matched_objects_by_edge": {"header": 2, "footer": 1},
        "band_padding_points": 2.0,
        "edge_page_ratio_by_edge": {"header": 0.18, "footer": 0.08},
        "edge_tolerance_points": 3.0,
        "candidate_count": 8,
        "max_background_area_page_ratio": 0.80,
        "image_content_signature": lambda data: (
            data.decode("latin1") if data else None
        ),
        "drawing_content_signature": lambda drawing: str(
            drawing.get("sig", "d")
        ),
        "height_tolerance_points": 1.0,
        "x_tolerance_points": 2.0,
    }


class HeaderFooterSamplingTests(unittest.TestCase):
    def test_short_documents_respect_support_floor(self) -> None:
        self.assertEqual(select_header_footer_sample_pages([1]), [])
        self.assertEqual(select_header_footer_sample_pages([1, 2]), [])
        self.assertEqual(
            select_header_footer_sample_pages(
                [1, 2, 3],
                sample_start_page=2,
                document_page_count=3,
            ),
            [1, 2, 3],
        )
        self.assertEqual(
            select_header_footer_sample_pages(
                [1, 2, 3, 4],
                sample_start_page=2,
                document_page_count=4,
            ),
            [2, 3, 4],
        )
        self.assertEqual(
            select_header_footer_sample_pages(
                [1, 2, 3, 4, 5],
                sample_start_page=2,
                document_page_count=5,
            ),
            [2, 3, 4],
        )

    def test_long_document_selects_balanced_odd_even_adjacent_pairs(
        self,
    ) -> None:
        samples = select_header_footer_sample_pages(
            list(range(1, 201)),
            max_sample_pages=24,
            sample_start_page=2,
            document_page_count=200,
        )
        self.assertEqual(len(samples), 24)
        self.assertNotIn(1, samples)
        self.assertNotIn(200, samples)
        self.assertEqual(sum(1 for p in samples if p % 2 == 1), 12)
        self.assertEqual(sum(1 for p in samples if p % 2 == 0), 12)
        self.assertLess(samples[0], 20)
        self.assertGreater(samples[-1], 180)
        # Verify determinism.
        self.assertEqual(
            samples,
            select_header_footer_sample_pages(
                list(range(1, 201)),
                max_sample_pages=24,
                sample_start_page=2,
                document_page_count=200,
            ),
        )
        # Second-pass offset samples must be disjoint.
        extra = select_header_footer_sample_pages(
            list(range(1, 201)),
            max_sample_pages=12,
            minimum_page_support_floor=1,
            sample_start_page=2,
            document_page_count=200,
            phase_offset=0.0,
            exclude_pages=set(samples),
        )
        self.assertEqual(len(extra), 12)
        self.assertTrue(set(extra).isdisjoint(samples))

    def test_detects_body_footer_after_long_front_matter(self) -> None:
        pages: list[_FakePage] = []
        for idx in range(60):
            drawings = (
                [{"rect": fitz.Rect(40, 810, 550, 810), "sig": "ftr"}]
                if idx >= 21
                else []
            )
            pages.append(_FakePage(idx, drawings=drawings))
        doc = _FakeDoc(pages)
        templates = build_header_footer_templates(
            document=doc,
            drawings_cache={},
            **_default_build_kwargs(),
        )
        self.assertTrue(templates["footer"]["enabled"])
        self.assertGreater(max(templates["footer"]["sample_page_numbers"]), 40)

    def test_single_page_and_two_page_docs_disable_templates_by_default(
        self,
    ) -> None:
        for count in (1, 2):
            pages = [
                _FakePage(
                    idx,
                    drawings=[
                        {"rect": fitz.Rect(40, 810, 550, 810), "sig": "ftr"}
                    ],
                )
                for idx in range(count)
            ]
            templates = build_header_footer_templates(
                document=_FakeDoc(pages),
                drawings_cache={},
                **_default_build_kwargs(),
            )
            self.assertFalse(templates["header"]["enabled"])
            self.assertFalse(templates["footer"]["enabled"])

    def test_sampling_loads_page_text_once_per_sampled_page(self) -> None:
        pages = [
            _FakePage(
                idx,
                drawings=[
                    {"rect": fitz.Rect(40, 810, 550, 810), "sig": "ftr"}
                ],
            )
            for idx in range(8)
        ]
        doc = _FakeDoc(pages)
        build_header_footer_templates(
            document=doc,
            drawings_cache={},
            **_default_build_kwargs(),
        )
        for page in pages[1:7]:
            self.assertEqual(page.get_text_calls, 1)


class HeaderFooterCandidateTests(unittest.TestCase):
    def test_merges_adjacent_footer_and_header_drawings(self) -> None:
        candidates = [
            {
                "kind": "drawing",
                "bbox": fitz.Rect(5, 90, 10, 95),
                "content_signature": "a",
                "source_drawing_index": 1,
            },
            {
                "kind": "drawing",
                "bbox": fitz.Rect(11, 90, 16, 95),
                "content_signature": "b",
                "source_drawing_index": 2,
            },
        ]
        footer_result = merge_footer_drawing_candidates(
            candidates=candidates,
            page_rect=fitz.Rect(0, 0, 100, 100),
            height_tolerance_points=1.0,
            x_tolerance_points=2.0,
        )
        self.assertEqual(len(footer_result), 1)
        self.assertEqual(footer_result[0]["source_drawing_indices"], [1, 2])
        self.assertEqual(footer_result[0]["composite_member_count"], 2)
        self.assertAlmostEqual(footer_result[0]["edge_offset"], 5.0)

        header_candidates = [
            {**c, "bbox": fitz.Rect(c["bbox"].x0, 4, c["bbox"].x1, 9)}
            for c in candidates
        ]
        header_result = merge_edge_drawing_candidates(
            candidates=header_candidates,
            page_rect=fitz.Rect(0, 0, 100, 100),
            edge="header",
            height_tolerance_points=1.0,
            x_tolerance_points=2.0,
        )
        self.assertEqual(len(header_result), 1)
        self.assertAlmostEqual(header_result[0]["edge_offset"], 4.0)
        self.assertEqual(header_result[0]["horizontal_position_mode"], "outer_edge")

    def test_matches_mirrored_candidate(self) -> None:
        first = {
            "kind": "drawing",
            "height": 5.0,
            "width": 20.0,
            "x0": 5.0,
            "edge_offset": 3.0,
            "horizontal_position_mode": "outer_edge",
            "outer_offset": 5.0,
            "content_signature": "same",
        }
        second = {
            **first,
            "x0": 75.0,
            "outer_side": "right",
        }
        self.assertTrue(
            header_footer_candidates_match(
                first,
                second,
                height_tolerance_points=1.0,
                x_tolerance_points=2.0,
                edge_tolerance_points=3.0,
            )
        )

    def test_extracts_strictly_enclosed_edge_candidates_and_rejects_backgrounds(
        self,
    ) -> None:
        tall_line = {"rect": fitz.Rect(10, 5, 11, 95), "sig": "tall"}
        header_line = {"rect": fitz.Rect(10, 6, 90, 6), "sig": "hdr"}
        footer_line = {"rect": fitz.Rect(10, 94, 40, 96), "sig": "ftr"}
        body_line = {"rect": fitz.Rect(10, 60, 40, 62), "sig": "body"}
        page = types.SimpleNamespace(rect=fitz.Rect(0, 0, 100, 100))
        page_dict = {
            "blocks": [
                _image_block((0, 0, 100, 100), b"bg"),
                _image_block((10, 93, 25, 98), b"ftr_logo"),
            ]
        }
        hdr_result = extract_header_footer_candidates(
            page=page,
            page_dict=page_dict,
            edge="header",
            drawings=[tall_line, header_line, body_line],
            edge_page_ratio_by_edge={"header": 0.18, "footer": 0.08},
            edge_tolerance_points=3.0,
            candidate_count=8,
            max_background_area_page_ratio=0.80,
            image_content_signature=lambda b: b.decode("latin1") if b else None,
            drawing_content_signature=lambda d: d["sig"],
            height_tolerance_points=1.0,
            x_tolerance_points=2.0,
        )
        self.assertEqual([c["content_signature"] for c in hdr_result], ["hdr"])

        ftr_result = extract_header_footer_candidates(
            page=page,
            page_dict=page_dict,
            edge="footer",
            drawings=[footer_line, body_line],
            edge_page_ratio_by_edge={"header": 0.18, "footer": 0.08},
            edge_tolerance_points=3.0,
            candidate_count=8,
            max_background_area_page_ratio=0.80,
            image_content_signature=lambda b: b.decode("latin1") if b else None,
            drawing_content_signature=lambda d: d["sig"],
            height_tolerance_points=1.0,
            x_tolerance_points=2.0,
        )
        self.assertEqual(
            {c["content_signature"] for c in ftr_result},
            {"ftr", "ftr_logo"},
        )

    def test_builds_footer_template_independently(self) -> None:
        pages = [
            _FakePage(
                idx,
                rect=fitz.Rect(0, 0, 100, 100),
                drawings=[{"rect": fitz.Rect(10, 94, 40, 96), "sig": "footer"}],
            )
            for idx in range(5)
        ]
        templates = build_header_footer_templates(
            document=_FakeDoc(pages),
            drawings_cache={},
            sample_start_page=1,
            sample_max_page=5,
            candidate_count=3,
            detect_footer=True,
            minimum_matched_objects_by_edge={"header": 1, "footer": 1},
            minimum_support_ratio_by_edge={"header": 0.5, "footer": 0.5},
            edge_page_ratio_by_edge={"header": 0.18, "footer": 0.08},
            edge_tolerance_points=3.0,
            height_tolerance_points=1.0,
            x_tolerance_points=2.0,
            max_background_area_page_ratio=0.80,
            image_content_signature=lambda _: "image",
            drawing_content_signature=lambda _: "footer",
        )
        self.assertFalse(templates["header"]["enabled"])
        self.assertTrue(templates["footer"]["enabled"])
        self.assertEqual(len(templates["footer"]["templates"]), 1)

    def test_detects_footer_band_and_filters_confirmed_drawing(self) -> None:
        footer = {"rect": fitz.Rect(10, 94, 40, 96)}
        body = {"rect": fitz.Rect(10, 60, 40, 62)}
        page = types.SimpleNamespace(rect=fitz.Rect(0, 0, 100, 100))
        common = {
            "edge_page_ratio_by_edge": {"header": 0.18, "footer": 0.08},
            "edge_tolerance_points": 3.0,
            "candidate_count": 3,
            "max_background_area_page_ratio": 0.80,
            "image_content_signature": lambda _: "image",
            "drawing_content_signature": lambda drawing: (
                "footer" if drawing is footer else "body"
            ),
            "height_tolerance_points": 1.0,
            "x_tolerance_points": 2.0,
        }
        footer_template = extract_header_footer_candidates(
            page=page,
            page_dict={"blocks": []},
            edge="footer",
            drawings=[footer, body],
            **common,
        )[0]
        bands, record = detect_page_header_footer_bands(
            page=page,
            page_dict={"blocks": []},
            templates={
                "header": {"enabled": False, "templates": []},
                "footer": {
                    "enabled": True,
                    "minimum_matched_objects": 1,
                    "templates": [footer_template],
                },
            },
            drawings=[footer, body],
            detect_footer=True,
            minimum_matched_objects_by_edge={"header": 2, "footer": 1},
            band_padding_points=2.0,
            **common,
        )
        self.assertEqual(len(bands), 1)
        self.assertEqual(record["footer"]["matched_drawing_indices"], [0])

        filtered, audit = filter_confirmed_header_footer_drawings(
            drawings=[footer, body],
            header_footer_record=record,
        )
        self.assertEqual(filtered, [body])
        self.assertEqual(
            audit["vector_filter"]["removed_drawing_count"],
            1,
        )


class HeaderFooterBucketingAndGuardTests(unittest.TestCase):
    def test_buckets_templates_by_page_size(self) -> None:
        portrait = fitz.Rect(0, 0, 595, 842)
        landscape = fitz.Rect(0, 0, 842, 595)
        foldout = fitz.Rect(0, 0, 1191, 842)
        pages: list[_FakePage] = []
        for idx in range(10):
            pages.append(
                _FakePage(
                    idx,
                    rect=portrait,
                    drawings=[
                        {"rect": fitz.Rect(40, 810, 555, 810), "sig": "p_ftr"}
                    ],
                )
            )
        for idx in range(10, 16):
            pages.append(
                _FakePage(
                    idx,
                    rect=landscape,
                    drawings=[
                        {"rect": fitz.Rect(40, 570, 802, 570), "sig": "l_ftr"}
                    ],
                )
            )
        pages.append(
            _FakePage(
                16,
                rect=foldout,
                drawings=[
                    {"rect": fitz.Rect(40, 810, 555, 810), "sig": "p_ftr"}
                ],
            )
        )
        templates = build_header_footer_templates(
            document=_FakeDoc(pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        self.assertEqual(page_size_bucket_key(portrait), "595x842")
        self.assertTrue(templates["by_page_size"]["595x842"]["footer"]["enabled"])
        self.assertTrue(templates["by_page_size"]["842x595"]["footer"]["enabled"])
        self.assertFalse(templates["by_page_size"]["1191x842"]["footer"]["enabled"])

        bands_p, _ = detect_page_header_footer_bands(
            page=pages[3],
            page_dict=pages[3].get_text(),
            templates=templates,
            drawings=pages[3].get_drawings(),
            page_number=4,
            **_default_detect_kwargs(),
        )
        bands_l, _ = detect_page_header_footer_bands(
            page=pages[12],
            page_dict=pages[12].get_text(),
            templates=templates,
            drawings=pages[12].get_drawings(),
            page_number=13,
            **_default_detect_kwargs(),
        )
        bands_f, _ = detect_page_header_footer_bands(
            page=pages[16],
            page_dict=pages[16].get_text(),
            templates=templates,
            drawings=pages[16].get_drawings(),
            page_number=17,
            **_default_detect_kwargs(),
        )
        self.assertEqual(len(bands_p), 1)
        self.assertEqual(len(bands_l), 1)
        self.assertEqual(bands_f, [])

    def test_parity_buckets_handle_asymmetric_odd_even_headers(self) -> None:
        pages: list[_FakePage] = []
        for idx in range(16):
            pno = idx + 1
            if pno % 2 == 1:
                drws = [
                    {"rect": fitz.Rect(40, 30, 550, 32), "sig": "odd_bar"},
                    {"rect": fitz.Rect(40, 35, 100, 42), "sig": "odd_mark"},
                ]
            else:
                drws = [
                    {"rect": fitz.Rect(40, 30, 550, 32), "sig": "even_bar"},
                    {"rect": fitz.Rect(495, 35, 555, 42), "sig": "even_mark"},
                ]
            pages.append(_FakePage(idx, drawings=drws))
        templates = build_header_footer_templates(
            document=_FakeDoc(pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        self.assertTrue(templates["header"]["enabled"])
        parities = {t["parity"] for t in templates["header"]["templates"]}
        self.assertEqual(parities, {"odd", "even"})

        # Pure odd-only footer (50% overall >= 45% footer ratio) must still tag parity='odd'.
        odd_footer_pages = [
            _FakePage(
                idx,
                drawings=(
                    [{"rect": fitz.Rect(40, 810, 120, 814), "sig": "odd_ftr"}]
                    if (idx + 1) % 2 == 1
                    else []
                ),
            )
            for idx in range(16)
        ]
        odd_ftr_tpl = build_header_footer_templates(
            document=_FakeDoc(odd_footer_pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        self.assertTrue(odd_ftr_tpl["footer"]["enabled"])
        self.assertEqual(odd_ftr_tpl["footer"]["templates"][0]["parity"], "odd")

        # Odd page with even drawings must NOT match the odd template.
        wrong_page = _FakePage(
            2,
            drawings=[
                {"rect": fitz.Rect(40, 30, 550, 32), "sig": "even_bar"},
                {"rect": fitz.Rect(495, 35, 555, 42), "sig": "even_mark"},
            ],
        )
        bands_wrong, _ = detect_page_header_footer_bands(
            page=wrong_page,
            page_dict={"blocks": []},
            templates=templates,
            drawings=wrong_page.get_drawings(),
            page_number=3,
            **_default_detect_kwargs(),
        )
        self.assertEqual(bands_wrong, [])

        bands_ok, _ = detect_page_header_footer_bands(
            page=pages[2],
            page_dict={"blocks": []},
            templates=templates,
            drawings=pages[2].get_drawings(),
            page_number=3,
            **_default_detect_kwargs(),
        )
        self.assertEqual(len(bands_ok), 1)

    def test_single_object_header_promotes_mirrored_rule_and_protects_title_banners(
        self,
    ) -> None:
        # Case 1: mirrored single rule at y=45 (5.4% H) with repeated chapter title.
        chapters = ["Chapter 1", "Chapter 2", "Chapter 3"]
        mirrored_pages = []
        for idx in range(18):
            pno = idx + 1
            x0, x1 = (54, 555) if pno % 2 == 1 else (40, 541)
            blocks = [
                _text_block(chapters[idx // 6], (54, 22, 220, 40), size=18.0),
                _text_block("Body text line content.", (54, 300, 400, 312), size=10.0),
            ]
            mirrored_pages.append(
                _FakePage(
                    idx,
                    blocks=blocks,
                    drawings=[{"rect": fitz.Rect(x0, 45, x1, 45), "sig": "rule"}],
                )
            )
        mirrored_tpl = build_header_footer_templates(
            document=_FakeDoc(mirrored_pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        self.assertTrue(mirrored_tpl["header"]["enabled"])
        self.assertEqual(mirrored_tpl["header"]["minimum_matched_objects"], 1)

        # Case 2: deep single rule at y=105 (12.5% H) under product title -> rejected.
        deep_pages = [
            _FakePage(
                idx,
                blocks=[
                    _text_block(f"Product {idx}", (240, 22, 420, 46), size=18.0),
                    _text_block("Body text.", (50, 300, 300, 310), size=8.0),
                ],
                drawings=[{"rect": fitz.Rect(42, 105, 541, 105), "sig": "rule"}],
            )
            for idx in range(16)
        ]
        deep_tpl = build_header_footer_templates(
            document=_FakeDoc(deep_pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        self.assertFalse(deep_tpl["header"]["enabled"])

        # Case 3: shallow single rule at y=60 (7.1% H) with unique large title per page -> rejected.
        unique_title_pages = [
            _FakePage(
                idx,
                blocks=[
                    _text_block(f"Unique Title {idx}", (42, 22, 320, 48), size=20.0),
                    _text_block("Body prose content.", (42, 300, 400, 312), size=9.0),
                ],
                drawings=[{"rect": fitz.Rect(42, 60, 541, 60), "sig": "rule"}],
            )
            for idx in range(16)
        ]
        unique_tpl = build_header_footer_templates(
            document=_FakeDoc(unique_title_pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        self.assertFalse(unique_tpl["header"]["enabled"])

    def test_multi_object_header_single_anchor_fallback_and_image_exclusion(
        self,
    ) -> None:
        pages = []
        for idx in range(14):
            img_sig = b"reencoded" if idx == 6 else b"strip_v1"
            pages.append(
                _FakePage(
                    idx,
                    blocks=[
                        _text_block("Chapter 2 Maintenance", (42, 48, 220, 56), size=7.8),
                        _text_block("Regular body paragraph.", (42, 300, 400, 312), size=9.8),
                        _image_block((42, 63, 553, 65), img_sig),
                    ],
                    drawings=[
                        {"rect": fitz.Rect(42, 59, 553, 65), "sig": "hdr_bar"}
                    ],
                )
            )
        templates = build_header_footer_templates(
            document=_FakeDoc(pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        self.assertTrue(templates["header"]["enabled"])
        # Page 7 has re-encoded image strip, yet wide bar anchor still matches.
        bands_reenc, rec_reenc = detect_page_header_footer_bands(
            page=pages[6],
            page_dict=pages[6].get_text(),
            templates=templates,
            drawings=pages[6].get_drawings(),
            page_number=7,
            **_default_detect_kwargs(),
        )
        self.assertEqual(len(bands_reenc), 1)
        self.assertEqual(rec_reenc["header"]["matched_object_count"], 1)

        # Normal page records exact matched image bbox for selective exclusion.
        _, rec_norm = detect_page_header_footer_bands(
            page=pages[3],
            page_dict=pages[3].get_text(),
            templates=templates,
            drawings=pages[3].get_drawings(),
            page_number=4,
            **_default_detect_kwargs(),
        )
        img_exclusions = confirmed_header_footer_image_exclusion_rects(
            rec_norm, pages[3].rect
        )
        self.assertEqual(len(img_exclusions), 1)
        self.assertAlmostEqual(img_exclusions[0].y0, 62.0)
        self.assertAlmostEqual(img_exclusions[0].y1, 66.0)

    def test_adaptive_second_pass_runs_for_gray_zone_edge(self) -> None:
        round1 = set(
            select_header_footer_sample_pages(
                list(range(1, 101)),
                max_sample_pages=24,
                sample_start_page=2,
                document_page_count=100,
                phase_offset=0.5,
            )
        )
        # Put footer on only 9/24 round-1 pages (37.5%, in gray zone [29.25%, 45%)),
        # and on all non-round-1 pages so round-2 (+12 pages) lifts support to 21/36 = 58.3%.
        round1_with_footer = set(sorted(round1)[:9])
        pages = []
        for idx in range(100):
            pno = idx + 1
            has_footer = (pno not in round1) or (pno in round1_with_footer)
            drws = (
                [{"rect": fitz.Rect(40, 810, 550, 810), "sig": "ftr"}]
                if has_footer
                else []
            )
            pages.append(_FakePage(idx, drawings=drws))
        templates = build_header_footer_templates(
            document=_FakeDoc(pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        self.assertTrue(templates["footer"]["enabled"])
        self.assertEqual(len(templates["footer"]["second_pass_added_pages"]), 12)
        self.assertEqual(len(templates["footer"]["sample_page_numbers"]), 36)


class HeaderFooterTextTemplateTests(unittest.TestCase):
    def test_detects_exact_text_footer_with_kangxi_normalization_and_page_numbers(
        self,
    ) -> None:
        pages = []
        for idx in range(14):
            pno = idx + 1
            num_x = (540, 553) if pno % 2 == 1 else (42, 52)
            # Use Kangxi radical ⾃ (U+2F83) to verify normalization.
            pub_text = "自动化出版物 9000-DOC - 2023 年 3 月"
            if pno % 2 == 0:
                pub_text = "⾃动化出版物 9000-DOC - 2023 年 3 月"
            blocks = [
                _text_block("Body line text here.", (42, 300, 420, 312), size=10.0),
                _text_block(pub_text, (185, 775, 385, 783), size=7.8),
                _text_block(str(pno), (num_x[0], 775, num_x[1], 783), size=7.8),
            ]
            pages.append(_FakePage(idx, blocks=blocks))

        templates = build_header_footer_templates(
            document=_FakeDoc(pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        self.assertTrue(templates["footer"]["enabled"])
        modes = {t["text_match_mode"] for t in templates["footer"]["text_templates"]}
        self.assertIn("exact", modes)
        self.assertIn("page_number", modes)
        # Constant year must NOT spawn a duplicate masked template.
        self.assertNotIn("masked", modes)

        bands, record = detect_page_header_footer_bands(
            page=pages[4],
            page_dict=pages[4].get_text(),
            templates=templates,
            drawings=[],
            page_number=5,
            **_default_detect_kwargs(),
        )
        self.assertEqual(len(bands), 1)
        self.assertEqual(record["footer"]["band_mode"], "text_full_width")
        self.assertAlmostEqual(bands[0].x0, 0.0)
        self.assertAlmostEqual(bands[0].x1, 595.0)
        self.assertAlmostEqual(bands[0].y0, 773.0)

    def test_corow_body_text_forces_tight_text_exclusion_rects(self) -> None:
        pages = [
            _FakePage(
                idx,
                blocks=[
                    _text_block("Normal body prose.", (42, 300, 400, 312), size=10.0),
                    _text_block("Repeated Footer Label", (42, 800, 180, 809), size=8.0),
                ],
            )
            for idx in range(10)
        ]
        templates = build_header_footer_templates(
            document=_FakeDoc(pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        crowded_page = _FakePage(
            5,
            blocks=[
                _text_block("Repeated Footer Label", (42, 800, 180, 809), size=8.0),
                _text_block("Important Side Footnote", (260, 800, 460, 809), size=8.0),
            ],
        )
        bands, record = detect_page_header_footer_bands(
            page=crowded_page,
            page_dict=crowded_page.get_text(),
            templates=templates,
            drawings=[],
            page_number=6,
            **_default_detect_kwargs(),
        )
        self.assertEqual(record["footer"]["band_mode"], "text_tight_lines")
        self.assertEqual(len(bands), 1)
        self.assertLess(bands[0].x1, 200.0)

    def test_large_font_eyebrow_is_not_treated_as_text_header_template(
        self,
    ) -> None:
        pages = [
            _FakePage(
                idx,
                blocks=[
                    _text_block("SeriesX", (42, 24, 90, 42), size=14.0),
                    _text_block(f"Model {idx}", (240, 22, 380, 46), size=18.0),
                    _text_block("Compact spec table text.", (42, 300, 400, 309), size=7.0),
                ],
            )
            for idx in range(12)
        ]
        templates = build_header_footer_templates(
            document=_FakeDoc(pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        self.assertFalse(templates["header"]["enabled"])

    def test_rejects_non_sequential_standalone_numbers_and_accepts_masked(
        self,
    ) -> None:
        pages = [
            _FakePage(
                idx,
                blocks=[
                    _text_block("Body line text.", (42, 300, 400, 312), size=10.0),
                    _text_block("2023", (42, 810, 70, 819), size=8.0),
                    _text_block(f"Doc Rev 1 - Sheet {idx + 1} of 12", (200, 810, 395, 819), size=8.0),
                ],
            )
            for idx in range(12)
        ]
        templates = build_header_footer_templates(
            document=_FakeDoc(pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        modes = [t["text_match_mode"] for t in templates["footer"]["text_templates"]]
        self.assertNotIn("page_number", modes)
        self.assertIn("masked", modes)

    def test_graphic_rule_unions_with_adjacent_inner_repeated_text(self) -> None:
        pages = [
            _FakePage(
                idx,
                blocks=[
                    _text_block("Body line text.", (42, 300, 400, 312), size=10.0),
                    _text_block("Confidential Manual", (220, 795, 370, 804), size=8.0),
                ],
                drawings=[
                    {"rect": fitz.Rect(42, 812, 553, 812), "sig": "ftr_rule"}
                ],
            )
            for idx in range(10)
        ]
        templates = build_header_footer_templates(
            document=_FakeDoc(pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        bands, record = detect_page_header_footer_bands(
            page=pages[4],
            page_dict=pages[4].get_text(),
            templates=templates,
            drawings=pages[4].get_drawings(),
            page_number=5,
            **_default_detect_kwargs(),
        )
        self.assertEqual(
            record["footer"]["band_mode"], "graphic_and_text_full_width"
        )
        self.assertAlmostEqual(bands[0].y0, 793.0)

    def test_extracts_and_normalizes_header_text_for_single_and_list_rects(
        self,
    ) -> None:
        duplicate = {
            "text": " Chapter   One ",
            "bbox": fitz.Rect(5, 2, 40, 8),
            "angle": 0,
        }
        body = {
            "text": "body",
            "bbox": fitz.Rect(5, 20, 40, 28),
            "angle": 0,
        }
        text, lines = extract_header_text_for_markdown(
            text_lines=[duplicate, dict(duplicate), body],
            header_band=fitz.Rect(0, 0, 100, 12),
            overlap_threshold=0.50,
        )
        self.assertEqual(text, "Chapter One")
        self.assertEqual(len(lines), 1)

        text_list, lines_list = extract_header_text_for_markdown(
            text_lines=[duplicate, body],
            header_band=[fitz.Rect(3, 0, 42, 10)],
            overlap_threshold=0.50,
        )
        self.assertEqual(text_list, "Chapter One")
        self.assertEqual(len(lines_list), 1)

    def test_serialize_and_write_report_includes_text_templates_and_buckets(
        self,
    ) -> None:
        pages = [
            _FakePage(
                idx,
                blocks=[
                    _text_block("Body text.", (42, 300, 300, 312), size=10.0),
                    _text_block("Manual Footer", (200, 805, 320, 813), size=8.0),
                ],
            )
            for idx in range(8)
        ]
        templates = build_header_footer_templates(
            document=_FakeDoc(pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        serialized = serialize_header_footer_templates(templates)
        self.assertEqual(
            serialized["sampling_strategy"], "whole_document_stratified_pairs"
        )
        self.assertEqual(len(serialized["footer"]["text_templates"]), 1)

        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "header_footer_report.md"
            write_header_footer_report(
                report_path,
                templates,
                [
                    {
                        "page_number": 2,
                        "page_size_key": "595x842",
                        "header": {
                            "matched_object_count": 0,
                            "matched_text_count": 0,
                            "band_mode": None,
                            "band": None,
                        },
                        "footer": {
                            "matched_object_count": 0,
                            "matched_text_count": 1,
                            "band_mode": "text_full_width",
                            "band": [0.0, 803.0, 595.0, 842.0],
                        },
                    }
                ],
                detect_footer=True,
                keep_header_text_in_markdown=False,
            )
            content = report_path.read_text(encoding="utf-8")
            self.assertIn("Manual Footer", content)
            self.assertIn("text_full_width", content)

    def test_printed_page_number_supports_decorated_roman_chapter_and_masked(
        self,
    ) -> None:
        # 1. Decorated Arabic standalone page numbers ("─── 3" / "4 ───") + footer text.
        dec_pages = []
        for idx in range(10):
            pno = idx + 1
            raw_pn = f"─── {pno}" if pno % 2 == 1 else f"{pno} ───"
            px = (525, 553) if pno % 2 == 1 else (42, 70)
            dec_pages.append(
                _FakePage(
                    idx,
                    blocks=[
                        _text_block("Body text.", (42, 300, 300, 312), size=10.0),
                        _text_block("Doc v1.0", (240, 805, 320, 813), size=8.0),
                        _text_block(raw_pn, (px[0], 805, px[1], 813), size=8.0),
                    ],
                )
            )
        dec_tpl = build_header_footer_templates(
            document=_FakeDoc(dec_pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        _, rec = detect_page_header_footer_bands(
            page=dec_pages[2],
            page_dict=dec_pages[2].get_text(),
            templates=dec_tpl,
            drawings=[],
            page_number=3,
            **_default_detect_kwargs(),
        )
        self.assertEqual(rec["printed_page_number"], "3")
        self.assertEqual(rec["printed_page_number_raw"], "─── 3")
        self.assertEqual(rec["printed_page_number_edge"], "footer")
        self.assertTrue(rec["printed_page_number_standalone"])
        preserve = preserved_page_number_line_rects(rec, dec_pages[2].rect)
        self.assertEqual(len(preserve), 1)
        self.assertGreater(preserve[0].x0, 500.0)

        # 2. Sequential Roman numeral front matter (i..viii).
        romans = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii"]
        roman_pages = [
            _FakePage(
                idx,
                blocks=[
                    _text_block("TOC entry text.", (42, 300, 300, 312), size=10.0),
                    _text_block(rom, (290, 810, 305, 818), size=8.0),
                ],
            )
            for idx, rom in enumerate(romans)
        ]
        roman_tpl = build_header_footer_templates(
            document=_FakeDoc(roman_pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        self.assertTrue(roman_tpl["footer"]["enabled"])
        _, rrec = detect_page_header_footer_bands(
            page=roman_pages[3],
            page_dict=roman_pages[3].get_text(),
            templates=roman_tpl,
            drawings=[],
            page_number=4,
            **_default_detect_kwargs(),
        )
        self.assertEqual(rrec["printed_page_number"], "iv")

        # 3. Chapter-page format ("2-1", "2-2", ..., "3-1", "3-2").
        chap_labels = ["2-1", "2-2", "2-3", "2-4", "3-1", "3-2", "3-3", "3-4"]
        chap_pages = [
            _FakePage(
                idx,
                blocks=[
                    _text_block("Body line.", (42, 300, 300, 312), size=10.0),
                    _text_block(lbl, (520, 810, 550, 818), size=8.0),
                ],
            )
            for idx, lbl in enumerate(chap_labels)
        ]
        chap_tpl = build_header_footer_templates(
            document=_FakeDoc(chap_pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        self.assertTrue(chap_tpl["footer"]["enabled"])
        _, crec = detect_page_header_footer_bands(
            page=chap_pages[5],
            page_dict=chap_pages[5].get_text(),
            templates=chap_tpl,
            drawings=[],
            page_number=6,
            **_default_detect_kwargs(),
        )
        self.assertEqual(crec["printed_page_number"], "3-2")

        # 4. Mixed single-line masked footer ("Manual v1.0 | Page 12").
        mixed_pages = [
            _FakePage(
                idx,
                blocks=[
                    _text_block("Body line.", (42, 300, 300, 312), size=10.0),
                    _text_block(
                        f"Manual v1.0 | Page {idx + 1}",
                        (180, 810, 380, 818),
                        size=8.0,
                    ),
                ],
            )
            for idx in range(10)
        ]
        mixed_tpl = build_header_footer_templates(
            document=_FakeDoc(mixed_pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        _, mrec = detect_page_header_footer_bands(
            page=mixed_pages[5],
            page_dict=mixed_pages[5].get_text(),
            templates=mixed_tpl,
            drawings=[],
            page_number=6,
            **_default_detect_kwargs(),
        )
        self.assertEqual(mrec["printed_page_number"], "6")
        self.assertEqual(mrec["printed_page_number_source"], "masked_template")
        self.assertFalse(mrec["printed_page_number_standalone"])
        self.assertEqual(
            preserved_page_number_line_rects(mrec, mixed_pages[5].rect), []
        )

        # 5. Graphic band fallback ignores year 2023 and picks lone front-matter Roman ii.
        gfx_pages = [
            _FakePage(
                idx,
                blocks=[_text_block("Body.", (42, 300, 300, 312), size=10.0)],
                drawings=[{"rect": fitz.Rect(42, 808, 553, 808), "sig": "rule"}],
            )
            for idx in range(8)
        ]
        gfx_tpl = build_header_footer_templates(
            document=_FakeDoc(gfx_pages),
            drawings_cache={},
            **_default_build_kwargs(),
        )
        year_page = _FakePage(
            1,
            blocks=[_text_block("2023", (280, 814, 310, 822), size=8.0)],
            drawings=[{"rect": fitz.Rect(42, 808, 553, 808), "sig": "rule"}],
        )
        _, yrec = detect_page_header_footer_bands(
            page=year_page,
            page_dict=year_page.get_text(),
            templates=gfx_tpl,
            drawings=year_page.get_drawings(),
            page_number=2,
            **_default_detect_kwargs(),
        )
        self.assertIsNone(yrec["printed_page_number"])

        rom_fallback_page = _FakePage(
            1,
            blocks=[_text_block("ii", (290, 814, 305, 822), size=8.0)],
            drawings=[{"rect": fitz.Rect(42, 808, 553, 808), "sig": "rule"}],
        )
        _, frec = detect_page_header_footer_bands(
            page=rom_fallback_page,
            page_dict=rom_fallback_page.get_text(),
            templates=gfx_tpl,
            drawings=rom_fallback_page.get_drawings(),
            page_number=2,
            **_default_detect_kwargs(),
        )
        self.assertEqual(frec["printed_page_number"], "ii")
        self.assertEqual(frec["printed_page_number_source"], "band_fallback")


if __name__ == "__main__":
    unittest.main()
