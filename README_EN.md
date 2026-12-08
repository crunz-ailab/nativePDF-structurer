# NativePDF Structurer

[简体中文](README.md) | **English**

[![PyPI](https://img.shields.io/pypi/v/nativePDF-structurer?logo=pypi&logoColor=white)](https://pypi.org/project/nativePDF-structurer/)
[![Python 3.12 | 3.13 | 3.14](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://github.com/crunz-ailab/nativePDF-structurer/actions/workflows/tests.yml/badge.svg)](https://github.com/crunz-ailab/nativePDF-structurer/actions/workflows/tests.yml)

**A deterministic, zero-OCR, zero-model Native-First PDF structuring and region-triage frontend for RAG and selective VLM routing.**

Built for large digital-native technical manuals (operation, service, and installation guides, electrical catalogs, and product selection books), NativePDF Structurer parses PyMuPDF's native text, fonts, raster images, vector paths, and PDF outlines into clean Markdown, unclipped visual crops, CSV tables, and a machine-readable `triage_manifest.json` — with no GPU, no OCR engine, no layout ML model, and no external API calls.

---

## Why NativePDF Structurer?

Sending every page of a 300-page manufacturer catalog through an OCR engine or VLM wastes latency, cost, and accuracy — native text layers already contain exact model numbers, tolerances, and prose. Conversely, naive text extractors break reading order, shatter exploded diagrams, drop callout labels, and turn CAD drawings into bogus tables.

NativePDF Structurer sits at the front of your ingestion pipeline and separates what can be extracted **deterministically with zero hallucination** from what genuinely needs **downstream VLM/OCR understanding**:

```text
Digital-native PDF
  └─▶ NativePDF Structurer (zero OCR · zero ML · deterministic geometry)
        ├─▶ Clean prose & low-complexity pure-text tables ──▶ Direct to RAG chunking
        └─▶ triage_manifest.json + unclipped PNGs + native text / CSV anchors
              ├─▶ escalation_target: "visual_region"  ──▶ Exploded diagrams, CAD drawings, callouts
              ├─▶ escalation_target: "table"          ──▶ Complex, merged, rotated, or graphical tables
              └─▶ escalation_target: "scanned_page"   ──▶ Full-page raster / garbled-encoding pages
```

| Content type | Default handling | Downstream `escalation_target` | Anti-hallucination anchor |
| --- | --- | --- | --- |
| Body prose, headings, figure captions | Native text with reconstructed reading order | *(none — direct to RAG)* | Source PDF text layer |
| Simple pure-text tables (`--force-pure-text-table-to-markdown`, low merged-cell ratio) | Inline Markdown table + CSV | `"none"` | Native CSV (`tables/*.csv`) |
| Complex, merged, rotated, or graphical tables | Auto-rotated PNG + CSV | `"table"` | Native CSV + rotation metadata |
| Exploded diagrams, CAD drawings, source images, formulas | Unclipped composite PNG + inline quoted text | `"visual_region"` | `native_text_anchor` lines |
| Full-page raster dividers or garbled-encoding pages | Reused full-page image or rendered fallback PNG | `"scanned_page"` *(supersedes child items)* | Page-level coverage & encoding metrics |

Use it **standalone** when you only need clean Markdown, assets, and CSVs, or plug `triage_manifest.json` into **your own VLM/OCR router** to run multimodal prompts selectively and patch Markdown back using exact relative POSIX paths.

---

## Key Capabilities

### Region Triage & Unclipped Segmentation
- **Claim-based ownership arbitration**: Every text line, image, and vector drawing gets a stable page-local ID (`inventory.py`). Overlapping table, visual-region, source-image, and separator candidates resolve deterministically without duplicating content.
- **Explicit grid-boundary verification**: Rejects skeleton-less, visually dominated fake tables from CAD outlines and exploded photos while preserving real graphical tables — whether their grid is stored in one multi-segment drawing or separate zero-thickness line drawings.
- **Composite visual preservation**: Keeps connected bitmaps, vector callout lines, warning icons, embedded tables, and nearby labels intact as a single unclipped PNG via union `composite_structure_bbox` tracking.
- **Unified `triage_manifest.json`**: Emitted by default even in minimal mode with explainable `escalation_target`, `escalation_priority`, `native_confidence`, `reason_codes`, deduplicated `superseded_by_page_escalation` flags, and relative POSIX paths matching Markdown links verbatim.

### RAG-Ready Text & Reading Order
- **Safe CJK radical normalization**: Normalizes Kangxi radicals (`U+2F00–U+2FD5`) and standalone CJK Radicals Supplement ideographs (`U+2E80–U+2EFF`, with font/context-aware `⼾ → 户/戶`) across both Markdown and CSVs without destructive full NFKC — keeping engineering symbols (`m²`, `℃`, `①`) intact.
- **Minimal necessary Markdown escaping**: Escapes block-level triggers (stray `=`/`-` lines, leading `#`/`>`/fences, leading list markers inside figure quotes) and strict inline HTML `<tag>` syntax without mangling inline `=`, `_`, `-` in part numbers or math inequalities.
- **Header/footer & printed page-number hygiene**: Buckets pages by rounded size and uses **whole-document deterministic stratified odd/even pair sampling** (invariant to `--pages` slicing and `--workers`, with optional deterministic second-pass top-up for gray-zone support); symmetrically extracts header/footer images and merged vector fragments with duplex mirroring, odd/even parity buckets, single-object header title-banner guards, and exact matched-image exclusion boxes; also learns guarded small-font repeating text and sequential printed page-number templates (Arabic, Roman numerals, chapter-page labels, and mixed single-line footers), stripping boilerplate by default while controlling printed page-number emission via `--page-number-output {json,field,inline}` (default `json`, metadata only). Preserves physical `(Page N)` provenance on outline-named pages; attaches figure captions to both vector regions and source images; offers optional `--no-page-notes` and `--reflow-paragraphs`.
- **Generic reading-order reconstruction**: Built on an extended GapTree spatial backend supporting rotated text, multi-column layouts, narrow numbering columns, local GapTree sorting inside visual regions (avoiding interleaved callout boxes), left-margin side-heading interleaving, and full-width horizontal rule vertical cut barriers.

### Fast, Clean & Deterministic
- **Zero-orphan single-pass rendering**: Defers PNG and CSV disk writes until after Claim arbitration and final boundary/text ownership resolution so only surviving emitted outputs are rendered once — leaving zero unreferenced orphan files on disk.
- **Spatial indexing & bounded memory**: Uses a lazy 64 pt 2D spatial grid (with oversized-rect overflow handling) in `PageInventory`, caches per-page endpoint marker grids, skips debug audit construction in minimal mode, and evicts per-page drawing caches as processing advances.
- **Thread/process-clean `--workers`**: Zero module-level `global` state mutations in `pipeline.py`, enabling chunked multi-process execution (`--workers N`) with **byte-for-byte identical** Markdown and `triage_manifest.json` output.
- **Full debug & audit trail**: Optional `--debug-output` emits `document_ir.json` (schema `0.2`), per-detector JSON records, human-readable audit reports, GapTree visual overlays, and page-stage contract checks.

---

## Output Examples

The images below come directly from deterministic regression runs across three manufacturer technical manuals (no OCR or model post-processing). Original graphics and trademarks belong to their respective owners.

### Composite equipment diagram with callouts & parameter box
Connected raster images, vector outlines, leader lines, warning icons, parameter frames, and labels stay grouped as one visual region instead of shattering into out-of-order fragments:

<p align="center">
  <img src="docs/assets/examples/service-manual-composite-region.png"
       alt="Complex service-manual diagram, connector lines, and parameter information preserved as one visual region"
       width="620">
</p>

### Separating parameter tables from dimension drawings
Structured tables and adjacent vector dimension drawings route cleanly to separate channels (PNG + CSV for tables, full vector PNG for dimension drawings):

<table>
  <tr>
    <td width="56%" align="center">
      <img src="docs/assets/examples/product-manual-table.png"
           alt="Parameter table extracted from a product manual">
    </td>
    <td width="44%" align="center">
      <img src="docs/assets/examples/product-manual-dimension-drawing.png"
           alt="Product dimension drawing preserved separately from the table">
    </td>
  </tr>
  <tr>
    <td align="center">Parameter table: PNG + CSV</td>
    <td align="center">Dimension drawing: visual-region PNG</td>
  </tr>
</table>

### Numbered interface diagram kept next to its index table
Preserves diagram geometry and keeps the corresponding explanation table immediately below in reading order for coherent RAG chunking:

<p align="center">
  <img src="docs/assets/examples/operation-manual-numbered-diagram.png"
       alt="Numbered equipment diagram from an operation manual"
       width="820">
</p>

<p align="center">
  <img src="docs/assets/examples/operation-manual-index-table.png"
       alt="Explanation table corresponding to the numbered equipment diagram"
       width="820">
</p>

```markdown
![Page 17 Visual Region 1](visual_regions/page_017_visual_region_01.png)

> **图内文字（PDF原生文本）**
> X100
> X101 IN

### Table 1 (20 × 2)

![Page 17 Table 1](table_images_auto_rotated/page_017_table_01_rotated_+0.png)

[CSV data](tables/page_017_table_01_rotated_+0.csv)
```

---

## Quick Start

### Minimal run (Markdown + referenced assets + `triage_manifest.json`)
```bash
python -m nativePDF_structurer input.pdf -o output/
```

### Multi-process run on a page range (1-based)
```bash
nativePDF-structurer input.pdf -o output/ --pages 1-60 --workers 4
```

### RAG-clean prose & inline simple tables
```bash
nativePDF-structurer input.pdf -o output/ \
  --no-page-notes \
  --reflow-paragraphs \
  --force-pure-text-table-to-markdown \
  --table-header-detection \
  --workers 4
```

### Debug & audit mode (IR `0.2`, JSON ledgers, reports, GapTree overlays)
```bash
nativePDF-structurer input.pdf -o output-debug/ --pages 1-60 --debug-output
```

### CLI Options

| Flag | Default | Description |
| --- | :---: | --- |
| `-o, --output DIR` | *(required)* | Output directory (absolute or relative) |
| `--pages SPEC` | all pages | One-based pages/ranges, e.g. `1-20,24,28` |
| `--workers N` | `1` | Number of page-level worker processes (`>= 1`) |
| `--debug-output / --no-debug-output` | `off` | Emit `document_ir.json`, JSON records, reports, and GapTree overlays |
| `--triage-manifest / --no-triage-manifest` | `on` | Write `triage_manifest.json` for downstream VLM/OCR routing |
| `--strip-header-footer-text / --no-strip-header-footer-text` | `on` | Exclude text inside confirmed repeating header/footer bands |
| `--keep-header-text / --no-keep-header-text` | `off` | Retain matched page-header text explicitly in Markdown |
| `--page-number-output {json,field,inline}` | `json` | Printed page number mode: `json` (default, JSON metadata only), `field` (standalone `页码:<value>` line in Markdown), or `inline` (keep matched page-number line inline while still stripping footer text) |
| `--include-page-number-in-title / --no-include-page-number-in-title` | `on` | Append physical `(Page N)` provenance to outline-named page titles |
| `--page-notes / --no-page-notes` | `on` | Emit explanatory note blockquotes on pages with tables/visual regions |
| `--reflow-paragraphs / --no-reflow-paragraphs` | `off` | Join wrapped prose lines into natural paragraphs instead of hard line breaks |
| `--heading-detection / --no-heading-detection` | `on` | Enable outline/text heading handling |
| `--pdf-outline-heading-assignment / --no-pdf-outline-heading-assignment` | `on` | Map matching PDF outline entries to Markdown headings |
| `--font-heading-inference / --no-font-heading-inference` | `off` | Enable document-wide font-size heading inference |
| `--force-pure-text-table-to-markdown / --no-force-pure-text-table-to-markdown` | `off` | Emit pure-text tables inline as Markdown regardless of cell count |
| `--table-header-detection / --no-table-header-detection` | `off` | Enable header-row formatting for pure-text Markdown tables |
| `--formula-detection / --no-formula-detection` | `on` | Detect display equations and capture them separately |
| `--formula-output {image,latex,hybrid}` | `image` | Equation mode: PNG (`image`), conservative native `latex`, or `hybrid` |

> [!NOTE]
> Display formulas render as PNG by default to avoid mangling complex fractions, scripts, or mixed math fonts. `--formula-output latex` and `hybrid` conservatively linearize only unambiguous native-text expressions and fall back to PNG otherwise; rendering emitted `$$ ... $$` blocks requires MathJax or KaTeX downstream.

---

## Output Layout & Triage Manifest

Minimal mode writes only surviving, referenced artifacts (zero orphan files):

```text
output/
├── document_with_reflowed_text_and_tables.md
├── triage_manifest.json              # Unified page/region routing manifest (--triage-manifest)
├── tables/                           # UTF-8 BOM CSV files (rotated upright when needed)
├── table_images_auto_rotated/        # Auto-rotated table PNG screenshots
├── visual_regions/                   # Composite vector/mixed visual region PNGs
├── source_images/                    # Copied or rendered raster source images
├── formula_images/                   # Created when formula detection emits PNGs
└── scanned_pages/                    # Created only when a scanned page needs a fallback full-page PNG
```

Debug mode (`--debug-output`) additionally emits `document_ir.json` (`schema_version = "0.2"`), detector/Claim JSON records (`pages_with_text_reflow.json`, `tables_with_rotation.json`, `visual_regions.json`, `source_images.json`, `detector_claims.json`, etc.), Markdown audit reports, and `gaptree_debug/` reading-order overlays.

### `triage_manifest.json` example
Every `asset_path` and `csv_path` is a POSIX path relative to the output directory matching Markdown links verbatim (regardless of whether `-o` is absolute or relative):

```json
{
  "schema": "nativePDF-structurer/triage-manifest",
  "schema_version": "0.1",
  "markdown_path": "document_with_reflowed_text_and_tables.md",
  "summary": {
    "page_count": 60,
    "scanned_page_count": 2,
    "active_escalation_count": 163,
    "superseded_item_count": 2
  },
  "pages": [
    {
      "page_number": 3,
      "printed_page_number": "1",
      "page_kind": "scanned_page",
      "needs_ocr": true,
      "escalation_target": "scanned_page",
      "escalation_priority": "high",
      "native_confidence": 0.05,
      "reason_codes": ["full_page_raster_no_text"],
      "asset_path": "source_images/page_003_composite_01.png",
      "asset_source": "reused_full_page_asset",
      "item_ids": ["page#3", "page#3:source_image#1"]
    }
  ],
  "items": [
    {
      "item_id": "page#3:source_image#1",
      "page_number": 3,
      "kind": "source_image",
      "escalation_target": "none",
      "escalation_priority": "none",
      "native_confidence": 0.45,
      "confidence_tier": "low",
      "reason_codes": [
        "source_image_rendered_composite",
        "superseded_by_scanned_page_escalation"
      ],
      "superseded_by_page_escalation": true,
      "superseded_by_item_id": "page#3",
      "asset_path": "source_images/page_003_composite_01.png"
    },
    {
      "item_id": "page#8:table#1",
      "page_number": 8,
      "kind": "table",
      "escalation_target": "table",
      "escalation_priority": "high",
      "native_confidence": 0.35,
      "confidence_tier": "low",
      "reason_codes": [
        "table_has_embedded_images",
        "table_auto_rotated",
        "rendered_as_table_image"
      ],
      "asset_path": "table_images_auto_rotated/page_008_table_01_rotated_-90.png",
      "csv_path": "tables/page_008_table_01_rotated_-90.csv"
    }
  ]
}
```

When a page is escalated as `scanned_page`, all child region items on that page are automatically marked `superseded_by_page_escalation: true` so a downstream router never sends the same page to a VLM twice. Every page record also carries `printed_page_number` (`null` when undetected) across all `--page-number-output` modes (`json`, `field`, `inline`), allowing downstream consumers to map physical PDF page indices to printed document page numbers.

### Confidence & `reason_codes` Ordering
Every page and `items[]` entry exposes a **single `native_confidence`** score (`0.05–0.95`, representing **how reliably native extraction alone captures the region without calling VLM/OCR**) alongside `confidence_tier` (`high >= 0.80`, `medium >= 0.50`, `low < 0.50`). `reason_codes` is **sorted from highest-impact driver to trailing context**, so `reason_codes[0]` is always the primary reason for lower confidence or escalation:

| `kind` | Deterministic scoring rule (not an ML probability) | `reason_codes` priority order (high → low) |
| --- | --- | --- |
| `page` | Clean native `0.95`; high-image low-text `0.15`; garbled encoding `0.10`; full-page raster without text `0.05` | `garbled_native_text_encoding` / `full_page_raster_no_text` / `high_image_low_body_text` → `high_image_coverage` |
| `table` | Clean pure-text Markdown table `0.95`; others start at `0.90` with additive deductions (clamped to `0.05`) | `table_anomalous_single_value` (-0.35) → `table_has_embedded_images` (-0.35) → `table_has_math_fonts` (-0.25) → `table_auto_rotated` (-0.20) → `table_merged_or_sparse_cells` (-0.20) → `table_fallback_detector:*` (-0.15) → `table_has_non_rule_vectors` (-0.15) → `table_low_text_fill_ratio` (-0.10) → `table_large_pure_text_grid` (-0.10) → `rendered_as_table_image` |
| `visual_region` | Complex without text `0.25`, complex with text `0.35`; simple vector region `0.55` | `no_native_text` → `composite_table_visual_group` → `high_vector_complexity` → `embedded_source_images` → region kind tag → `contains_native_text_labels` |
| `source_image` | Small icon (≤ 120 px, no text) `0.75`; standalone raster `0.45`; composite with text/vector/connector overlay `0.35` | `small_icon_image` (icons only) or `text_overlay` → `vector_overlay` → `external_connector_overlay` → other overlay reasons → `source_image_<mode>` → `contains_native_text_labels` |
| `formula` | Native `latex` only `0.85`; PNG with `latex` anchor `0.55`; PNG only `0.30` | `formula_<output_mode>` → `latex_anchor_available` |

---

## Python API

```python
from pathlib import Path

from nativePDF_structurer import RunConfig, run

config = RunConfig(
    source_pdf=Path("input.pdf"),
    output_dir=Path("output"),
    pages=(1, 2, 3),
    workers=4,
    emit_triage_manifest=True,
    strip_header_footer_text=True,
    page_number_output_mode="json",  # "json" | "field" | "inline"
    emit_page_notes=False,
    reflow_paragraphs=True,
    debug_output=False,
)
result = run(config)
print(result.summary["triage_summary"])
print(len(result.triage_manifest["items"]))
```

---

## Installation

### Requirements
- **Python 3.12+** (CI tested on **3.12, 3.13, and 3.14**; local regression baseline: Python 3.12.13)
- Uses the official model-free **`pymupdf-lite>=2.2,<3`** core package (reference lock files pin the validated `pymupdf-lite==2.2` baseline; no layout ML model or ONNX Runtime)

| Component | Validated version | Role |
| --- | ---: | --- |
| PyMuPDF (`pymupdf-lite`) | `2.2` | Native text, images, drawings, tables, and rendering |
| NumPy | `2.5.1` | Masks and geometric arrays |
| OpenCV headless | `5.0.0.93` | Morphology and connected components |
| Pillow | `12.3.0` | Image output and debug overlays |

> [!CAUTION]
> Install in a dedicated environment. Do **not** mix `pymupdf`, `pymupdf-mid`, and `pymupdf-lite`, and install **only** `opencv-python-headless` (avoid mixing other `cv2` wheels) to prevent module-file collisions.

### Conda (recommended)
```bash
git clone https://github.com/crunz-ailab/nativePDF-structurer.git
cd nativePDF-structurer
conda env create -f environment.yml
conda activate nativePDF-structurer
python -m nativePDF_structurer --help
```

### pip
```bash
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\Activate.ps1      # Windows PowerShell

python -m pip install .
nativePDF-structurer --help
```

For development (editable install with pinned validated dependencies):
```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

### Verify & Run Tests
```bash
python -c "import nativePDF_structurer; print(nativePDF_structurer.__version__)"  # 0.2.0
python -m unittest discover -s tests -v                                            # 237 tests
```

---

## v0.2.0 Highlights & Performance

Current release **`0.2.0`** (PyMuPDF `2.2` model-free baseline):
- **Triage & Segmentation**: Added `triage_manifest.json` (`triage.py`), IR schema `0.2`, explicit grid-boundary evidence (`evaluate_table_grid_evidence`, covering both multi-segment and separate zero-thickness line grids), fake CAD/exploded-table rejection, and full `composite_structure_bbox` preservation.
- **RAG Text Hygiene & Reading Order**: Added safe CJK Kangxi radical normalization and minimal Markdown escaping (`text_normalization.py`), header/footer text stripping, outline page provenance `(Page N)`, source-image figure captions, `--no-page-notes`, `--reflow-paragraphs`, local visual GapTree ordering, left-margin side-heading interleaving, and full-width horizontal rule cut barriers.
- **Speed & Output Hygiene**: Deferred single-pass rendering eliminated **100% of orphan asset files** (`136 → 0` across a 180-page 3-manual benchmark); lazy 2D spatial indexing accelerated rule preclassification by up to **5.5×**; removing module globals enabled `--workers 4` multiprocessing (**3.17×** end-to-end speedup with byte-identical output).
- **PyMuPDF 2.2 Baseline & Packaging Cleanup**: Relaxed `pyproject.toml` to `pymupdf-lite>=2.2,<3` (keeping `==2.2` in pinned reference lock files, dropping 1.x compatibility), migrated all imports to `pymupdf` to eliminate `fitz` deprecation warnings, and retained deterministic table candidate deduplication and complementary fragment merging.

For detailed module boundaries, page-stage contracts, and the Claim ownership model, see [`docs/architecture_EN.md`](docs/architecture_EN.md).

---

## Scope & Non-Goals

NativePDF Structurer is optimized for **large digital-native technical PDFs** with intact text layers and vector/image objects. By design, it does **not**:
- run OCR on scanned-only PDFs or recover corrupted text encodings (it flags them as `scanned_page` with a full-page PNG for your downstream OCR/VLM);
- embed ML/VLM inference, describe image semantics, or classify faults/equipment visually;
- target complex academic-paper LaTeX equation reconstruction, citation graphs, or specialized two-column paper templates. For short papers requiring model-based OCR or formula recovery, tools such as [MinerU](https://github.com/opendatalab/MinerU) are usually a better fit.

### Output Regression Verification
Compare output directories deterministically by relative path, size, and SHA-256:
```bash
python -m nativePDF_structurer.regression_manifest create output manifest.json
python -m nativePDF_structurer.regression_manifest verify output manifest.json
```

---

## License & Acknowledgements

Original code is licensed under [Apache License 2.0](LICENSE). Note the third-party boundaries detailed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md):
- **GapTree** (`nativePDF_structurer/_vendor/gap_tree.py`): MIT License ([`GapTree_LICENSE.txt`](nativePDF_structurer/_vendor/GapTree_LICENSE.txt)). Reading-order sorting is inspired by and built upon hiroi-sora's open-source [GapTree Sort Algorithm](https://github.com/hiroi-sora/GapTree_Sort_Algorithm).
- **PyMuPDF** (`pymupdf-lite`): External runtime dependency dual-licensed under AGPL-3.0 or an Artifex commercial license. Review its license before redistributing applications built on this project.
- **Example assets** (`docs/assets/examples/`): Manufacturer manual excerpts used strictly for illustration; not relicensed under Apache-2.0.
