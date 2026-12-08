"""生成面向下游VLM与OCR的区域级与页面级分流清单。

模块在不引入OCR或版面模型的前提下，仅基于PDF原生坐标、文字编码、图像覆盖
与检测器结构审计信息，判定扫描页并评估最终存活表格、视觉区域、原图与公式的
原生置信度、升级目标和优先级，同时输出与Markdown一致的相对POSIX资产路径。

Build deterministic page- and region-level triage manifests for VLM/OCR routing.

Evaluates scanned pages and surviving Markdown-emitted tables, visual regions,
source images, and formulas purely from native PDF geometry, text metrics, and
detector audit fields. All emitted asset paths are normalized to POSIX paths
relative to the run output directory so downstream VLM pipelines can map results
back to Markdown verbatim.
"""

from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import pymupdf as fitz

from .geometry import rect_area


TRIAGE_SCHEMA = "nativePDF-structurer/triage-manifest"
TRIAGE_SCHEMA_VERSION = "0.1"

SCANNED_PAGE_MIN_IMAGE_COVERAGE = 0.55
SCANNED_PAGE_MAX_BODY_NON_DIGIT_CHARS = 29
SCANNED_PAGE_MAX_BODY_NON_DIGIT_LINES = 4
SCANNED_PAGE_NATIVE_TEXT_GUARD_CHARS = 40
SCANNED_PAGE_NATIVE_TEXT_GUARD_LINES = 6
SCANNED_PAGE_GARBLED_CHAR_RATIO = 0.30
SCANNED_PAGE_PUA_CHAR_RATIO = 0.50
SCANNED_PAGE_MIN_GARBLED_CHECK_CHARS = 10
SCANNED_PAGE_REUSE_ASSET_COVERAGE = 0.90
SCANNED_PAGE_RENDER_DPI = 200

TABLE_MERGED_NULL_CELL_RATIO = 0.25
TABLE_PURE_TEXT_MIN_FILL_RATIO = 0.50
SMALL_ICON_MAX_DIMENSION_PX = 120


def _bbox(value: Any) -> list[float] | None:
    """Normalize a rectangle-like value to four rounded coordinates."""

    if value is None:
        return None
    try:
        values = list(value)
    except TypeError:
        return None
    if len(values) != 4:
        return None
    try:
        return [round(float(item), 3) for item in values]
    except (TypeError, ValueError):
        return None


def relative_posix_path(value: Any, output_dir: Path) -> str | None:
    """Convert an artifact path to a POSIX path relative to ``output_dir``."""

    if not value:
        return None
    raw = Path(str(value))
    if raw.is_absolute():
        try:
            return raw.resolve().relative_to(output_dir.resolve()).as_posix()
        except ValueError:
            try:
                return raw.relative_to(output_dir).as_posix()
            except ValueError:
                return raw.as_posix()

    if output_dir.is_absolute():
        return raw.as_posix()

    try:
        return raw.relative_to(output_dir).as_posix()
    except ValueError:
        pass

    normalized_raw = Path(os.path.normpath(raw))
    normalized_output = Path(os.path.normpath(output_dir))
    try:
        return normalized_raw.relative_to(normalized_output).as_posix()
    except ValueError:
        return raw.as_posix()


def rect_union_area(rects: Sequence[fitz.Rect]) -> float:
    """Return exact 2D union area of axis-aligned rectangles via sweep line."""

    valid = [fitz.Rect(rect).normalize() for rect in rects]
    valid = [rect for rect in valid if not rect.is_empty and rect_area(rect) > 0]
    if not valid:
        return 0.0

    xs = sorted({coord for rect in valid for coord in (rect.x0, rect.x1)})
    area = 0.0
    for left, right in zip(xs, xs[1:]):
        if right <= left:
            continue
        intervals = sorted(
            (rect.y0, rect.y1)
            for rect in valid
            if rect.x0 <= left and rect.x1 >= right and rect.y1 > rect.y0
        )
        if not intervals:
            continue
        cur_y0, cur_y1 = intervals[0]
        covered_y = 0.0
        for y0, y1 in intervals[1:]:
            if y0 <= cur_y1:
                if y1 > cur_y1:
                    cur_y1 = y1
            else:
                covered_y += cur_y1 - cur_y0
                cur_y0, cur_y1 = y0, y1
        covered_y += cur_y1 - cur_y0
        area += (right - left) * covered_y
    return area


def _confidence_tier(confidence: float) -> str:
    if confidence >= 0.80:
        return "high"
    if confidence >= 0.50:
        return "medium"
    return "low"


def _line_overlaps_any(
    line_rect: fitz.Rect,
    containers: Sequence[fitz.Rect],
    *,
    minimum_ratio: float = 0.50,
) -> bool:
    line_area = rect_area(line_rect)
    if line_area <= 0:
        return False
    for container in containers:
        intersection = line_rect & container
        if (
            not intersection.is_empty
            and rect_area(intersection) / line_area >= minimum_ratio
        ):
            return True
    return False


def _character_encoding_counts(text: str) -> tuple[int, int, int]:
    """Return ``(non_whitespace, garbled_control_or_replacement, pua)`` counts."""

    non_ws = 0
    garbled = 0
    pua = 0
    for ch in text:
        if ch.isspace():
            continue
        non_ws += 1
        code = ord(ch)
        if ch == "\ufffd" or code < 32 or 0xD800 <= code <= 0xDFFF:
            garbled += 1
        elif (
            0xE000 <= code <= 0xF8FF
            or 0xF0000 <= code <= 0xFFFFD
            or 0x100000 <= code <= 0x10FFFD
        ):
            pua += 1
    return non_ws, garbled, pua


def evaluate_page_triage(
    *,
    page_number: int,
    page_rect: Any,
    text_lines: Sequence[dict[str, Any]],
    source_images: Sequence[dict[str, Any]],
    raw_drawings: Sequence[dict[str, Any]],
    header_footer_rects: Sequence[Any] = (),
) -> dict[str, Any]:
    """Classify whether a page is digital-native or requires full-page OCR/VLM."""

    normalized_page_rect = fitz.Rect(page_rect).normalize()
    page_area = rect_area(normalized_page_rect)
    hf_rects = [
        fitz.Rect(rect).normalize()
        for rect in header_footer_rects
        if not fitz.Rect(rect).normalize().is_empty
    ]

    clipped_image_rects: list[fitz.Rect] = []
    largest_image_area = 0.0
    for image in source_images:
        raw_bbox = image.get("bbox")
        if raw_bbox is None:
            continue
        clipped = (fitz.Rect(raw_bbox).normalize() & normalized_page_rect)
        if clipped.is_empty:
            continue
        clipped_area = rect_area(clipped)
        if clipped_area <= 0:
            continue
        clipped_image_rects.append(clipped)
        if clipped_area > largest_image_area:
            largest_image_area = clipped_area

    image_union_coverage = (
        rect_union_area(clipped_image_rects) / page_area
        if page_area > 0
        else 0.0
    )
    largest_image_coverage = (
        largest_image_area / page_area if page_area > 0 else 0.0
    )

    native_char_count = 0
    garbled_char_count = 0
    pua_char_count = 0
    body_non_digit_char_count = 0
    body_non_digit_line_count = 0
    total_text_line_count = 0

    for line in text_lines:
        raw_text = str(line.get("text") or "")
        stripped = "".join(raw_text.split())
        if not stripped:
            continue
        total_text_line_count += 1
        non_ws, garbled, pua = _character_encoding_counts(raw_text)
        native_char_count += non_ws
        garbled_char_count += garbled
        pua_char_count += pua

        raw_bbox = line.get("bbox")
        if raw_bbox is not None and hf_rects:
            if _line_overlaps_any(fitz.Rect(raw_bbox).normalize(), hf_rects):
                continue

        if stripped.isdigit():
            continue

        body_non_digit_char_count += non_ws
        body_non_digit_line_count += 1

    garbled_char_ratio = (
        garbled_char_count / native_char_count if native_char_count > 0 else 0.0
    )
    pua_char_ratio = (
        pua_char_count / native_char_count if native_char_count > 0 else 0.0
    )
    vector_path_count = len(raw_drawings)

    metrics = {
        "image_union_coverage_ratio": round(image_union_coverage, 4),
        "largest_image_coverage_ratio": round(largest_image_coverage, 4),
        "native_char_count": native_char_count,
        "total_text_line_count": total_text_line_count,
        "body_non_digit_char_count": body_non_digit_char_count,
        "body_non_digit_line_count": body_non_digit_line_count,
        "garbled_char_ratio": round(garbled_char_ratio, 4),
        "pua_char_ratio": round(pua_char_ratio, 4),
        "vector_path_count": vector_path_count,
    }

    has_garbled_encoding = native_char_count >= SCANNED_PAGE_MIN_GARBLED_CHECK_CHARS and (
        garbled_char_ratio >= SCANNED_PAGE_GARBLED_CHAR_RATIO
        or pua_char_ratio >= SCANNED_PAGE_PUA_CHAR_RATIO
    )
    native_text_protected = (
        body_non_digit_char_count >= SCANNED_PAGE_NATIVE_TEXT_GUARD_CHARS
        or body_non_digit_line_count >= SCANNED_PAGE_NATIVE_TEXT_GUARD_LINES
    )
    is_raster_scanned = (
        not native_text_protected
        and image_union_coverage >= SCANNED_PAGE_MIN_IMAGE_COVERAGE
        and body_non_digit_char_count <= SCANNED_PAGE_MAX_BODY_NON_DIGIT_CHARS
        and body_non_digit_line_count <= SCANNED_PAGE_MAX_BODY_NON_DIGIT_LINES
    )

    if has_garbled_encoding:
        page_kind = "scanned_page"
        needs_ocr = True
        escalation_target = "scanned_page"
        escalation_priority = "high"
        native_confidence = 0.10
        reason_codes = ["garbled_native_text_encoding"]
        if image_union_coverage >= SCANNED_PAGE_MIN_IMAGE_COVERAGE:
            reason_codes.append("high_image_coverage")
    elif is_raster_scanned:
        page_kind = "scanned_page"
        needs_ocr = True
        escalation_target = "scanned_page"
        escalation_priority = "high"
        native_confidence = 0.05 if body_non_digit_char_count == 0 else 0.15
        reason_codes = [
            "full_page_raster_no_text"
            if body_non_digit_char_count == 0
            else "high_image_low_body_text"
        ]
    else:
        page_kind = "digital_native"
        needs_ocr = False
        escalation_target = "none"
        escalation_priority = "none"
        native_confidence = 0.95
        if (
            image_union_coverage < SCANNED_PAGE_MIN_IMAGE_COVERAGE
            and body_non_digit_char_count <= SCANNED_PAGE_MAX_BODY_NON_DIGIT_CHARS
            and vector_path_count >= 200
        ):
            reason_codes = ["dense_vector_low_text"]
        else:
            reason_codes = ["native_text_sufficient"]

    return {
        "page_number": page_number,
        "page_kind": page_kind,
        "needs_ocr": needs_ocr,
        "escalation_target": escalation_target,
        "escalation_priority": escalation_priority,
        "native_confidence": round(native_confidence, 3),
        "confidence_tier": _confidence_tier(native_confidence),
        "reason_codes": reason_codes,
        "bbox": _bbox(normalized_page_rect),
        "asset_path": None,
        "asset_source": None,
        "reused_item_id": None,
        "metrics": metrics,
    }


def resolve_scanned_page_asset(
    *,
    page: Any,
    page_rect: Any,
    page_number: int,
    page_triage: dict[str, Any],
    source_image_records: Sequence[dict[str, Any]],
    visual_region_records: Sequence[dict[str, Any]],
    output_dir: Path | None,
    render_dpi: int = SCANNED_PAGE_RENDER_DPI,
) -> dict[str, Any]:
    """Ensure every ``scanned_page`` exposes a concrete relative full-page PNG."""

    if not page_triage.get("needs_ocr") or output_dir is None:
        return page_triage

    normalized_page_rect = fitz.Rect(page_rect).normalize()
    page_area = rect_area(normalized_page_rect)
    best_candidate: tuple[float, dict[str, Any]] | None = None

    for record in (*source_image_records, *visual_region_records):
        if not record.get("claim_resolution", {}).get("active", True):
            continue
        raw_path = record.get("output_path")
        if not raw_path:
            continue
        path_obj = Path(str(raw_path))
        if not path_obj.is_file():
            continue
        raw_bbox = (
            record.get("render_bbox")
            or record.get("output_bbox")
            or record.get("bbox")
        )
        if raw_bbox is None or page_area <= 0:
            continue
        clipped = fitz.Rect(raw_bbox).normalize() & normalized_page_rect
        coverage = rect_area(clipped) / page_area
        if coverage >= SCANNED_PAGE_REUSE_ASSET_COVERAGE:
            if best_candidate is None or coverage > best_candidate[0]:
                best_candidate = (coverage, record)

    if best_candidate is not None:
        _, reused = best_candidate
        page_triage["asset_path"] = relative_posix_path(
            reused["output_path"], output_dir
        )
        page_triage["asset_source"] = "reused_full_page_asset"
        page_triage["reused_item_id"] = reused.get("claim_id")
        return page_triage

    if hasattr(page, "get_pixmap"):
        scanned_dir = Path(output_dir) / "scanned_pages"
        scanned_dir.mkdir(parents=True, exist_ok=True)
        destination = scanned_dir / f"page_{page_number:03d}.png"
        pixmap = page.get_pixmap(
            dpi=render_dpi,
            alpha=False,
            annots=True,
        )
        pixmap.save(destination)
        page_triage["asset_path"] = f"scanned_pages/page_{page_number:03d}.png"
        page_triage["asset_source"] = "rendered_full_page"
        page_triage["reused_item_id"] = None

    return page_triage


def _native_text_anchor(lines: Sequence[str]) -> dict[str, Any]:
    cleaned = [str(line).strip() for line in lines if str(line).strip()]
    char_count = sum(len("".join(line.split())) for line in cleaned)
    return {
        "line_count": len(cleaned),
        "char_count": char_count,
        "lines": cleaned,
    }


def _table_null_cell_stats(record: dict[str, Any]) -> tuple[int, int, int, float]:
    raw_data = record.get("raw_data") or []
    rows = int(record.get("raw_row_count") or len(raw_data))
    cols = int(
        record.get("raw_column_count")
        or max((len(row) for row in raw_data), default=0)
    )
    grid_cells = max(1, int(record.get("grid_cell_count") or (rows * cols)))
    audit = record.get("table_structure_audit") or {}
    if "nonempty_cell_count" in audit:
        nonempty = int(audit["nonempty_cell_count"])
    else:
        nonempty = sum(
            1
            for row in raw_data
            for cell in row
            if cell is not None and str(cell).strip()
        )
    null_cells = sum(
        1 for row in raw_data for cell in row if cell is None
    )
    null_ratio = null_cells / grid_cells
    return grid_cells, nonempty, null_cells, null_ratio


def triage_table_record(
    record: dict[str, Any],
    *,
    output_dir: Path,
) -> dict[str, Any]:
    """Compute triage metadata for one surviving emitted table."""

    grid_cells, nonempty, null_cells, null_ratio = _table_null_cell_stats(
        record
    )
    fill_ratio = nonempty / grid_cells
    rotation = int(record.get("csv_rotation_degrees") or 0)
    detection_source = str(record.get("detection_source") or "pymupdf_native")
    visual_meta = record.get("visual_content_metadata") or {}
    image_blocks = int(visual_meta.get("image_block_count", 0))
    non_rule_drawings = int(visual_meta.get("non_rule_drawing_count", 0))
    math_lines = int(visual_meta.get("math_font_line_count", 0))
    rendered_as_image = bool(record.get("rendered_as_image", False))
    has_complex_visual = bool(record.get("has_complex_visual_content", False))

    pure_text_high_confidence = (
        not rendered_as_image
        and not has_complex_visual
        and not record.get("anomalous_single_value", False)
        and rotation == 0
        and detection_source == "pymupdf_native"
        and null_ratio < TABLE_MERGED_NULL_CELL_RATIO
        and fill_ratio >= TABLE_PURE_TEXT_MIN_FILL_RATIO
    )

    if pure_text_high_confidence:
        escalation_target = "none"
        escalation_priority = "none"
        confidence = 0.95
        reason_codes = ["pure_text_markdown_table_high_confidence"]
    else:
        escalation_target = "table"
        confidence = 0.90
        weighted_reasons: list[tuple[float, str]] = []
        high_triggers = False
        medium_triggers = False

        if record.get("anomalous_single_value", False):
            confidence -= 0.35
            weighted_reasons.append((0.35, "table_anomalous_single_value"))
            high_triggers = True
        if image_blocks > 0:
            confidence -= 0.35
            weighted_reasons.append((0.35, "table_has_embedded_images"))
            high_triggers = True
        if math_lines > 0:
            confidence -= 0.25
            weighted_reasons.append((0.25, "table_has_math_fonts"))
            high_triggers = True
        if rotation != 0:
            confidence -= 0.20
            weighted_reasons.append((0.20, "table_auto_rotated"))
            high_triggers = True
        if null_ratio >= TABLE_MERGED_NULL_CELL_RATIO:
            confidence -= 0.20
            weighted_reasons.append((0.20, "table_merged_or_sparse_cells"))
            high_triggers = True
        if detection_source != "pymupdf_native":
            confidence -= 0.15
            weighted_reasons.append(
                (0.15, f"table_fallback_detector:{detection_source}")
            )
            high_triggers = True
        if non_rule_drawings > 0:
            confidence -= 0.15
            weighted_reasons.append((0.15, "table_has_non_rule_vectors"))
            medium_triggers = True
        if fill_ratio < TABLE_PURE_TEXT_MIN_FILL_RATIO:
            confidence -= 0.10
            weighted_reasons.append((0.10, "table_low_text_fill_ratio"))
            medium_triggers = True
        if record.get("exceeds_6_cell_threshold") and not (
            high_triggers or medium_triggers
        ):
            confidence -= 0.10
            weighted_reasons.append((0.10, "table_large_pure_text_grid"))

        # Order reason_codes from largest confidence penalty to trailing context.
        weighted_reasons.sort(key=lambda item: -item[0])
        reason_codes = [code for _, code in weighted_reasons]
        if rendered_as_image:
            reason_codes.append("rendered_as_table_image")

        confidence = round(max(0.05, min(0.95, confidence)), 3)
        if high_triggers or confidence < 0.50:
            escalation_priority = "high"
        elif medium_triggers or confidence < 0.80:
            escalation_priority = "medium"
        else:
            escalation_priority = "low"

    item_id = (
        record.get("claim_id")
        or f"page#{record.get('page_number')}:table#{record.get('table_number')}"
    )
    return {
        "item_id": item_id,
        "page_number": record.get("page_number"),
        "kind": "table",
        "escalation_target": escalation_target,
        "escalation_priority": escalation_priority,
        "native_confidence": round(confidence, 3),
        "confidence_tier": _confidence_tier(confidence),
        "reason_codes": reason_codes,
        "bbox": _bbox(record.get("render_bbox") or record.get("bbox")),
        "asset_path": relative_posix_path(record.get("image_path"), output_dir),
        "csv_path": relative_posix_path(record.get("csv_path"), output_dir),
        "superseded_by_page_escalation": False,
        "superseded_by_item_id": None,
        "table_stats": {
            "row_count": int(
                record.get("reflowed_row_count")
                or record.get("raw_row_count")
                or 0
            ),
            "column_count": int(
                record.get("reflowed_column_count")
                or record.get("raw_column_count")
                or 0
            ),
            "grid_cell_count": grid_cells,
            "nonempty_cell_count": nonempty,
            "null_cell_count": null_cells,
            "null_cell_ratio": round(null_ratio, 4),
            "text_fill_ratio": round(fill_ratio, 4),
            "rotation_degrees": rotation,
            "detection_source": detection_source,
            "rendered_as_image": rendered_as_image,
        },
        "native_text_anchor": None,
    }


def triage_visual_region_record(
    record: dict[str, Any],
    *,
    output_dir: Path,
) -> dict[str, Any]:
    """Compute triage metadata for one surviving emitted visual region."""

    text_lines = [
        str(line.get("text") or "")
        for line in record.get("native_text_lines", [])
    ]
    anchor = _native_text_anchor(text_lines)
    drawing_count = int(record.get("drawing_count", 0))
    included_images = int(record.get("included_image_count", 0))
    is_composite = bool(record.get("output_group_active", False))
    is_rule_band = bool(record.get("preclassified_rule_band", False))

    # Order reason_codes from strongest low-confidence driver to trailing context.
    reason_codes: list[str] = []
    if anchor["line_count"] == 0:
        reason_codes.append("no_native_text")
    if is_composite:
        reason_codes.append("composite_table_visual_group")
    if drawing_count >= 20:
        reason_codes.append("high_vector_complexity")
    if included_images > 0:
        reason_codes.append("embedded_source_images")
    reason_codes.append(
        "preclassified_visual_rule_band"
        if is_rule_band
        else "coarse_vector_visual_region"
    )
    if anchor["line_count"] > 0:
        reason_codes.append("contains_native_text_labels")

    high_priority = (
        drawing_count >= 20
        or is_composite
        or included_images > 0
        or anchor["line_count"] == 0
    )
    if high_priority:
        confidence = 0.35 if anchor["line_count"] > 0 else 0.25
        priority = "high"
    else:
        confidence = 0.55
        priority = "medium"

    item_id = (
        record.get("claim_id")
        or (
            f"page#{record.get('page_number')}:"
            f"visual_region#{record.get('region_number')}"
        )
    )
    return {
        "item_id": item_id,
        "page_number": record.get("page_number"),
        "kind": "visual_region",
        "escalation_target": "visual_region",
        "escalation_priority": priority,
        "native_confidence": round(confidence, 3),
        "confidence_tier": _confidence_tier(confidence),
        "reason_codes": reason_codes,
        "bbox": _bbox(record.get("render_bbox") or record.get("bbox")),
        "asset_path": relative_posix_path(
            record.get("output_path"), output_dir
        ),
        "csv_path": None,
        "superseded_by_page_escalation": False,
        "superseded_by_item_id": None,
        "native_text_anchor": anchor,
    }


def triage_source_image_record(
    record: dict[str, Any],
    *,
    output_dir: Path,
) -> dict[str, Any]:
    """Compute triage metadata for one surviving emitted source image."""

    text_lines = [
        str(line.get("text") or "")
        for line in record.get("native_text_lines", [])
    ]
    anchor = _native_text_anchor(text_lines)
    mode = str(record.get("mode") or "direct_copy")
    record_reasons = [str(r) for r in (record.get("reason") or [])]
    width = int(record.get("output_width") or record.get("source_width") or 0)
    height = int(
        record.get("output_height") or record.get("source_height") or 0
    )
    is_small_icon = (
        0 < width <= SMALL_ICON_MAX_DIMENSION_PX
        and 0 < height <= SMALL_ICON_MAX_DIMENSION_PX
        and anchor["line_count"] == 0
    )
    has_semantic_overlay = (
        mode == "rendered_composite"
        and (
            anchor["line_count"] > 0
            or "text_overlay" in record_reasons
            or "vector_overlay" in record_reasons
            or "external_connector_overlay" in record_reasons
        )
    )

    # Order reason_codes from strongest escalation driver to trailing context.
    overlay_rank = {
        "text_overlay": 0,
        "vector_overlay": 1,
        "external_connector_overlay": 2,
    }
    ordered_record_reasons = sorted(
        dict.fromkeys(record_reasons),
        key=lambda code: overlay_rank.get(code, 3),
    )
    reason_codes: list[str] = []
    if is_small_icon:
        reason_codes.append("small_icon_image")
    reason_codes.extend(ordered_record_reasons)
    mode_code = f"source_image_{mode}"
    if mode_code not in reason_codes:
        reason_codes.append(mode_code)
    if anchor["line_count"] > 0:
        reason_codes.append("contains_native_text_labels")

    if is_small_icon:
        confidence = 0.75
        priority = "low"
    elif has_semantic_overlay:
        confidence = 0.35
        priority = "high"
    else:
        confidence = 0.45
        priority = "medium"

    item_id = (
        record.get("claim_id")
        or f"page#{record.get('page_number')}:source_image#unknown"
    )
    return {
        "item_id": item_id,
        "page_number": record.get("page_number"),
        "kind": "source_image",
        "escalation_target": "visual_region",
        "escalation_priority": priority,
        "native_confidence": round(confidence, 3),
        "confidence_tier": _confidence_tier(confidence),
        "reason_codes": reason_codes,
        "bbox": _bbox(
            record.get("render_bbox")
            or record.get("output_bbox")
            or record.get("bbox")
        ),
        "asset_path": relative_posix_path(
            record.get("output_path"), output_dir
        ),
        "csv_path": None,
        "superseded_by_page_escalation": False,
        "superseded_by_item_id": None,
        "native_text_anchor": anchor,
    }


def triage_formula_record(
    record: dict[str, Any],
    *,
    output_dir: Path,
) -> dict[str, Any]:
    """Compute triage metadata for one surviving emitted formula region."""

    output_mode = str(record.get("output_mode") or "rendered_formula")
    output_path = record.get("output_path")
    latex = record.get("latex")
    labels = [str(label) for label in (record.get("equation_labels") or [])]

    if output_mode == "latex" and not output_path:
        escalation_target = "none"
        priority = "none"
        confidence = 0.85
        reason_codes = ["formula_native_latex_emitted"]
    else:
        escalation_target = "visual_region"
        priority = "medium" if latex else "high"
        confidence = 0.55 if latex else 0.30
        reason_codes = [f"formula_{output_mode}"]
        if latex:
            reason_codes.append("latex_anchor_available")

    anchor_lines = [*( [str(latex)] if latex else [] ), *labels]
    item_id = (
        record.get("claim_id")
        or (
            f"page#{record.get('page_number')}:"
            f"formula#{record.get('formula_number')}"
        )
    )
    return {
        "item_id": item_id,
        "page_number": record.get("page_number"),
        "kind": "formula",
        "escalation_target": escalation_target,
        "escalation_priority": priority,
        "native_confidence": round(confidence, 3),
        "confidence_tier": _confidence_tier(confidence),
        "reason_codes": reason_codes,
        "bbox": _bbox(record.get("render_bbox") or record.get("bbox")),
        "asset_path": relative_posix_path(output_path, output_dir),
        "csv_path": None,
        "superseded_by_page_escalation": False,
        "superseded_by_item_id": None,
        "native_text_anchor": _native_text_anchor(anchor_lines),
    }


def _record_is_emitted_in_markdown(
    record: dict[str, Any],
    *,
    kind: str,
    emitted_ids_by_page: dict[int, set[str]],
) -> bool:
    if not record.get("claim_resolution", {}).get("active", True):
        return False
    if record.get("emitted") is False:
        return False
    if kind == "table":
        if (
            record.get("output_suppressed_by_composite", False)
            or record.get("claimed_by_visual_region", False)
            or record.get("suppressed_before_ownership", False)
        ):
            return False
    elif kind == "source_image":
        if record.get("mode") not in (None, "direct_copy", "rendered_composite"):
            return False
        if not record.get("output_path"):
            return False
    elif kind == "visual_region":
        if not record.get("output_path"):
            return False
    page_number = record.get("page_number")
    claim_id = record.get("claim_id")
    if (
        page_number in emitted_ids_by_page
        and claim_id is not None
        and kind in {"table", "visual_region", "source_image"}
    ):
        return claim_id in emitted_ids_by_page[page_number]
    if kind == "table":
        return bool(
            record.get("rendered_as_image")
            or record.get("force_pure_text_markdown")
            or record.get("anomalous_single_value")
            or record.get("csv_path")
        )
    return True


def build_triage_manifest(
    *,
    source_pdf: Path | str,
    output_dir: Path,
    pages: Iterable[dict[str, Any]],
    tables: Iterable[dict[str, Any]],
    visual_regions: Iterable[dict[str, Any]],
    source_images: Iterable[dict[str, Any]],
    formula_regions: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble the complete document-level triage manifest for downstream VLM/OCR."""

    page_records = list(pages)
    emitted_ids_by_page: dict[int, set[str]] = {}
    page_triage_by_number: dict[int, dict[str, Any]] = {}

    for page_record in page_records:
        page_number = page_record.get("page_number")
        if page_number is None:
            continue
        if "emitted_markdown_claim_ids" in page_record:
            emitted_ids_by_page[page_number] = set(
                page_record.get("emitted_markdown_claim_ids") or []
            )
        triage = dict(page_record.get("page_triage") or {})
        if not triage:
            triage = {
                "page_number": page_number,
                "page_kind": "digital_native",
                "needs_ocr": False,
                "escalation_target": "none",
                "escalation_priority": "none",
                "native_confidence": 0.95,
                "confidence_tier": "high",
                "reason_codes": ["native_text_sufficient"],
                "bbox": None,
                "asset_path": None,
                "asset_source": None,
                "reused_item_id": None,
                "metrics": {},
            }
        raw_page_asset = triage.get("asset_path")
        if raw_page_asset:
            asset_candidate = Path(str(raw_page_asset))
            triage["asset_path"] = (
                relative_posix_path(asset_candidate, output_dir)
                if asset_candidate.is_absolute()
                else asset_candidate.as_posix()
            )
        if "printed_page_number" not in triage:
            triage["printed_page_number"] = page_record.get(
                "printed_page_number"
            )
        page_triage_by_number[page_number] = triage

    region_items: list[dict[str, Any]] = []
    for record in tables:
        if not _record_is_emitted_in_markdown(
            record,
            kind="table",
            emitted_ids_by_page=emitted_ids_by_page,
        ):
            continue
        region_items.append(
            triage_table_record(record, output_dir=output_dir)
        )

    for record in visual_regions:
        if not _record_is_emitted_in_markdown(
            record,
            kind="visual_region",
            emitted_ids_by_page=emitted_ids_by_page,
        ):
            continue
        region_items.append(
            triage_visual_region_record(record, output_dir=output_dir)
        )

    for record in source_images:
        if not _record_is_emitted_in_markdown(
            record,
            kind="source_image",
            emitted_ids_by_page=emitted_ids_by_page,
        ):
            continue
        region_items.append(
            triage_source_image_record(record, output_dir=output_dir)
        )

    for record in formula_regions:
        region_items.append(
            triage_formula_record(record, output_dir=output_dir)
        )

    items: list[dict[str, Any]] = []
    scanned_page_numbers = {
        page_number
        for page_number, triage in page_triage_by_number.items()
        if triage.get("needs_ocr", False)
    }

    for page_number in sorted(scanned_page_numbers):
        triage = page_triage_by_number[page_number]
        page_item_id = f"page#{page_number}"
        items.append(
            {
                "item_id": page_item_id,
                "page_number": page_number,
                "kind": "page",
                "escalation_target": "scanned_page",
                "escalation_priority": triage.get("escalation_priority", "high"),
                "native_confidence": triage.get("native_confidence", 0.1),
                "confidence_tier": triage.get("confidence_tier", "low"),
                "reason_codes": list(triage.get("reason_codes") or []),
                "bbox": triage.get("bbox"),
                "asset_path": triage.get("asset_path"),
                "asset_source": triage.get("asset_source"),
                "reused_item_id": triage.get("reused_item_id"),
                "csv_path": None,
                "superseded_by_page_escalation": False,
                "superseded_by_item_id": None,
                "native_text_anchor": None,
            }
        )

    for item in region_items:
        page_number = item.get("page_number")
        if page_number in scanned_page_numbers:
            original_target = item["escalation_target"]
            item["superseded_by_page_escalation"] = True
            item["superseded_by_item_id"] = f"page#{page_number}"
            item["original_escalation_target"] = original_target
            item["escalation_target"] = "none"
            item["escalation_priority"] = "none"
            item["reason_codes"] = [
                *item["reason_codes"],
                "superseded_by_scanned_page_escalation",
            ]
        items.append(item)

    items.sort(
        key=lambda item: (
            int(item.get("page_number") or 0),
            0 if item.get("kind") == "page" else 1,
            str(item.get("item_id") or ""),
        )
    )

    items_by_page: dict[int, list[str]] = {}
    for item in items:
        page_number = item.get("page_number")
        if page_number is not None:
            items_by_page.setdefault(page_number, []).append(item["item_id"])

    manifest_pages: list[dict[str, Any]] = []
    for page_record in page_records:
        page_number = page_record.get("page_number")
        if page_number is None:
            continue
        triage = dict(page_triage_by_number[page_number])
        triage["item_ids"] = items_by_page.get(page_number, [])
        manifest_pages.append(triage)

    escalation_counts = Counter(
        item["escalation_target"] for item in items
    )
    priority_counts = Counter(
        item["escalation_priority"] for item in items
    )
    kind_counts = Counter(item["kind"] for item in items)
    superseded_count = sum(
        1 for item in items if item.get("superseded_by_page_escalation")
    )

    return {
        "schema": TRIAGE_SCHEMA,
        "schema_version": TRIAGE_SCHEMA_VERSION,
        "source_pdf": str(source_pdf),
        "markdown_path": "document_with_reflowed_text_and_tables.md",
        "summary": {
            "page_count": len(manifest_pages),
            "scanned_page_count": len(scanned_page_numbers),
            "scanned_page_numbers": sorted(scanned_page_numbers),
            "item_count": len(items),
            "active_escalation_count": sum(
                1
                for item in items
                if item["escalation_target"] != "none"
            ),
            "superseded_item_count": superseded_count,
            "escalation_counts": {
                "none": escalation_counts.get("none", 0),
                "table": escalation_counts.get("table", 0),
                "visual_region": escalation_counts.get("visual_region", 0),
                "scanned_page": escalation_counts.get("scanned_page", 0),
            },
            "priority_counts": {
                "none": priority_counts.get("none", 0),
                "low": priority_counts.get("low", 0),
                "medium": priority_counts.get("medium", 0),
                "high": priority_counts.get("high", 0),
            },
            "kind_counts": dict(sorted(kind_counts.items())),
        },
        "pages": manifest_pages,
        "items": items,
    }
