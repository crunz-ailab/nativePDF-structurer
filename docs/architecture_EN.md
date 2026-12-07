# Engineering architecture

[简体中文](architecture.md) | **English**

NativePDF Structurer is a zero-OCR, zero-model structurer for digital-native
PDFs. Its output is more than a Markdown conversion:

```text
Markdown + referenced assets + triage_manifest.json + structured IR + provenance
```

The parser uses the PDF's native text, font, image, drawing, and coordinate
layers. It does not require OCR, a GPU, or an external language model.

## Repository structure

The following tree shows the main contents of the published repository. Related
modules are grouped on one line to avoid repeating the detailed module boundary
list below, and individual test files are not expanded:

```text
nativePDF-structurer/
├── README.md / README_EN.md          # Primary Chinese and English guides
├── pyproject.toml                    # Package metadata, dependencies, CLI entry
├── LICENSE / THIRD_PARTY_NOTICES.md  # Project and third-party license boundaries
├── environment.yml / requirements.txt
│                                      # Conda environment and validated versions
├── nativePDF_structurer/             # Main Python package
│   ├── __init__.py / __main__.py / cli.py
│   │                                  # Public API, module and CLI entry points
│   ├── config.py / run_state.py / page_context.py
│   │                                  # Configuration, document and page state
│   ├── pipeline.py                    # Document and page-stage orchestration
│   ├── inventory.py / claims.py
│   ├── output_ownership.py / text_ownership.py
│   ├── cross_detector_ownership.py    # Inventory, Claims and detector ownership
│   ├── table_detection.py / table_structure.py
│   ├── table_skeleton.py / table_output.py
│   │                                  # Table detection, structure and output
│   ├── visual_assets.py / visual_processing.py
│   │                                  # Source images, vectors and attachments
│   ├── layout_geometry.py / geometry.py
│   ├── rule_geometry.py / rule_bands.py / rule_preclassification.py
│   │                                  # Layout geometry and rule preprocessing
│   ├── reading_order_backend.py       # Spatial ordering of page atoms
│   ├── header_footer.py / heading_detection.py
│   ├── outline_headings.py / figure_captions.py / formula_regions.py
│   │                                  # Page edges, headings, captions, formulas
│   ├── page_reflow.py / markdown_formatter.py / text_normalization.py
│   ├── artifacts.py / emitter.py / ir.py / triage.py / result.py
│   │                                  # Markdown, text hygiene, assets, IR, triage
│   │                                  # manifest and final results
│   ├── page_contract.py / debug_reports.py / regression_manifest.py
│   │                                  # Debug contracts, audits and regression
│   └── _vendor/
│       ├── gap_tree.py                # Bundled reading-order foundation
│       └── GapTree_LICENSE.txt        # Corresponding MIT license
├── docs/
│   ├── architecture.md / architecture_EN.md
│   │                                  # Chinese and English architecture guides
│   └── assets/examples/               # Compact README output examples
├── tests/                              # Generic unit and contract tests
└── .github/workflows/tests.yml         # GitHub Actions test workflow
```

This tree answers where major code areas live. The sections below remain the
source of truth for algorithm boundaries, state ownership, and module duties.

## Runtime path

```text
CLI / RunConfig
    -> pipeline
    -> document run state
    -> pipeline / one PageRunContext per page
    -> detector and ownership stage callbacks
    -> page commit
    -> ParseResult / ArtifactEmitter
```

The runtime lives entirely inside the `nativePDF_structurer` package, with all
stage dependencies explicitly constructed and injected by `pipeline.py`. Local
private regression assets and temporary scratch outputs are kept outside the
published source tree.

## State ownership

| Object | Owns | Must not own |
|---|---|---|
| `ParseRunContext` | validated document options and selected one-based pages | mutable page objects |
| `DocumentRunState` | open document, output layout, shared caches, metrics, outline and typography state | candidate ownership for another page |
| `PageRunContext` | raw/working page objects and all intermediate page results | document-wide result lists |
| `ParseResult` | completed pages, Markdown sections, IR inputs and provenance collections | detector scratch state |

`PageRunContext.raw_drawings` is the untouched page inventory. `drawings` is
the working view after confirmed header/footer vector filtering. Keeping both
prevents later detectors from confusing filtered objects with the source PDF.

## Page stages

Each page records the following stage history in debug mode:

```text
initialization
  -> header_footer
  -> geometry
  -> rule_bands
  -> table_detection
  -> table_candidates
  -> table_finalization
  -> visual_protection
  -> visual_detection
  -> output_proposal
  -> source_images
  -> claim_resolution
  -> boundary_ownership
  -> semantics
  -> reading_order
  -> finalization
```

The stage names are defined once in `nativePDF_structurer.page_contract.PageStage`.
The debug contract reports a mismatch if a stage is skipped, duplicated, or
reordered.

## Module boundaries

Modules are organized into six responsibility groups following the pipeline
execution order. Stage names referenced below correspond directly to the public
`PageStage` definitions above:

### 1. Entry points, configuration & orchestration
- `__init__.py` / `__main__.py` / `cli.py`: expose the public Python API (`RunConfig`, `ParseRunContext`, `PageRunContext`, `run`), module entry point, and CLI parser.
- `config.py` / `run_state.py` / `page_context.py` / `result.py`: define validated immutable run options, document-level shared state, mutable per-page state, and the persistent `ParseResult` model.
- `pipeline.py`: top-level orchestration boundary containing the page-stage sequence, stage adapters, immutable per-run settings resolution (zero module-level `global` writes), per-page `drawings_cache` eviction, configured-page loop, optional chunked `ProcessPoolExecutor` parallelism (`--workers`), and final summary, IR, `triage_manifest.json`, and `ArtifactEmitter` wiring.
- `page_commit.py` / `page_finalize.py`: perform page-level scanned-page triage and asset binding during `finalization`, then commit completed page state to `ParseResult`.

### 2. Element inventory, Claims & ownership
- `claims.py`: Claim manifest normalization and detector-priority policy.
- `inventory.py`: stable page element IDs, logical containers, lazy 64 pt 2D spatial grid index (with an overflow bucket for oversized rects), per-page endpoint-marker grid caching, lazy drawing-item expansion, and Claim conflict resolution with exact tie-breaker reasons.
- `cross_detector_ownership.py`: handles cross-detector overlap relations, visual text-block keys, source-cluster bridge evidence, table/visual composite output groups, post-`claim_resolution` composite finalization (preserving union `composite_structure_bbox`), and independent table-output restoration when a composite group is inactive; never transfers raw element ownership or resolves inventory conflicts directly.
- `output_ownership.py`: determines surviving outputs after `claim_resolution`, suppresses duplicate parent/child visual outputs, and releases deferred buffers on suppressed items.
- `text_ownership.py`: assigns native PDF text lines to surviving structural outputs during `boundary_ownership` once all geometric bounds are final, preventing duplicate text claims across detectors.

### 3. Geometry & rule-band preprocessing
- `geometry.py`: shared rectangle, center, union, and drawing-item primitives.
- `layout_geometry.py`: native text-line extraction, PDF outline page naming, rule-line topology, text separators, rectangle overlap helpers, spatial utilities, and precluster object relations.
- `rule_geometry.py`: converts raw drawing path items into lightweight axis-aligned segments, merges exact collinear fragments, builds page-level horizontal and vertical logical rules, and records debug audit mappings when enabled.
- `rule_bands.py` / `rule_preclassification.py`: detect visual framework bands and pre-route paired horizontal-rule bands (text separators or visual instruction bands) during `rule_bands`; consume only injected geometric evidence and thresholds without reading PDF pages directly.

### 4. Table & visual detection
- `table_detection.py`: coarse-grained table detection entry point owning small-mask preclustering, native/geometry/local-frame detectors, candidate deduplication, page-level orchestration, structural candidate building, and table Claim preparation via explicit dependency objects.
- `table_structure.py`: candidate policy, Claim construction, geometry-only cell extraction, native/fallback table compatibility objects and complementary fragment merging, rule-position grouping, native-cell boundary checks, explicit axis-aligned grid coverage (`evaluate_table_grid_evidence`, using closed-interval touch checks for both multi-segment and separate zero-thickness line grids), visually dominated sparse fake-table filtering (`classify_table_visual_dominance`), parent-container Claim setup, and local evidence auditing.
- `table_skeleton.py`: isolates the performance-sensitive large-cluster axis-skeleton topology and budget-selection algorithm for focused profiling and tuning.
- `table_output.py`: CSV serialization, pure-text Markdown grid serialization (with optional header-row detection), character-weighted orientation inference, matrix normalization, CSV rotation, lossless right-angle PNG rotation, table atom construction, and single-pass deferred writing of surviving table artifacts during `boundary_ownership` (`materialize_surviving_table_artifacts`).
- `visual_assets.py`: source-image input normalization, size/transform filtering, crop padding, content signatures, vector candidate filtering, mask coordinates, closed visual-container detection, OpenCV initial connected components, vector/source-image merging, geometric text attachment, one-hop connector promotion, native visual-text Markdown formatting, and visual atom construction with separate `render_bbox` and `sort_bbox`.
- `visual_processing.py`: source-image handling, vector endpoint/marker rules, coarse visual-region orchestration, preclassified visual-band handling, and final boundary rebuilding plus single-pass deferred rendering of surviving visual and source-image outputs during `boundary_ownership`.

### 5. Page semantics & reading order
- `header_footer.py`: buckets pages by rounded size, draws whole-document deterministic stratified odd/even sample pairs (with an optional second-pass top-up for gray-zone support), symmetrically extracts header/footer images and merged adjacent drawing fragments, and learns independent graphic and guarded small-font text/sequential page-number templates with parity bucketing and single-object header guards; per page, removes confirmed decorative vectors, returns exact matched image exclusion boxes, and supports stripping repeated header/footer text or explicitly retaining matched header text.
- `heading_detection.py` / `outline_headings.py`: assign Markdown heading levels during `semantics` using strict PDF outline text matches (plus optional document-wide font-size clustering) and deduplicate the leading page-title outline heading from body prose.
- `figure_captions.py`: assigns external figure-number lines to final surviving visual regions and source images using label structure, vertical adjacency, competing-text exclusion, and one-caption-per-visual ownership.
- `formula_regions.py`: extracts display formula lines from native font/symbol evidence, detects two-column layouts, clusters candidates vertically, attaches equation numbers, renders PNG or conservative native LaTeX output, and tracks exact formula-text ownership.
- `reading_order_backend.py`: exposes the replaceable reading-order seam, virtual-upright coordinate transforms, same-row narrow-column attachment, left-margin side-heading interleaving, full-width unclaimed horizontal-rule vertical cut barriers, cross-column leading-row repair, horizontal text fragment coalescing, second-stage horizontal XY-Cut (separating visual atoms from short lower text bands while preserving composite groups), and separator-before-heading precedence; orders native text inside visual regions using a local GapTree pass so left/right callout boxes do not interleave.

### 6. Text hygiene, output, triage & auditing
- `text_normalization.py`: safe CJK Kangxi radical (`U+2F00–U+2FD5`) and standalone CJK Radicals Supplement (`U+2E80–U+2EFF`, with font/context-aware `⼾ → 户/戶`) normalization without full NFKC, plus minimal block-level and strict inline-HTML Markdown escaping.
- `page_reflow.py`: filters classified text lines, groups them by orientation, invokes injected reading-order and geometry predicates, and emits directional Markdown sections.
- `markdown_formatter.py`: renders ordered page atoms into Markdown — handling headings (with optional physical `(Page N)` provenance), figure captions, non-text atoms, text buffers (with optional paragraph reflow and toggleable explanatory page notes), and thematic separators — without reading PDF geometry or detector state.
- `triage.py`: deterministic, zero-OCR page- and region-level triage manifest generator (`triage_manifest.json`). Detects scanned or garbled-encoding pages, reuses full-page assets or renders fallback PNGs, supersedes child items via `superseded_by_page_escalation`, and normalizes artifact paths to POSIX paths relative to the output directory.
- `artifacts.py` / `emitter.py` / `ir.py`: manage output layout, artifact writes, structured intermediate representation (`schema_version = "0.2"`, including page and item triage metadata), and provenance.
- `page_contract.py`: debug-only stage order, Claim, bbox, and artifact consistency checks.
- `debug_reports.py`: writes human-readable debug reports for visual regions, source images, formulas, Claim conflicts, logical rules, headings, captions, and header/footer templates; inactive in minimal mode.
- `regression_manifest.py`: generic output verification CLI comparing relative paths, file sizes, and SHA-256 digests.

## Claim and ownership model

Every detector Claim distinguishes three ID sets:

- `input_element_ids`: objects the detector examined;
- `claimed_element_ids`: objects the candidate wants to own;
- `feature_element_ids`: objects whose loss invalidates the candidate.

`inventory.py` resolves structural conflicts by detector priority, confidence,
feature count, and stable Claim ID. Text ownership is delayed until structural
boundaries are final. This prevents a text line from being simultaneously
assigned by table, visual, and image detectors.

Output atoms carry two spatial boxes:

- `render_bbox`: the complete screenshot/crop range;
- `sort_bbox`: the reading-order anchor, normally a narrow top strip.

The two boxes must not be collapsed into one field during future changes.

## Debug contracts

Debug mode checks, without changing normal output:

- exact stage order;
- Claim ID existence, uniqueness, and feature/claimed consistency;
- inventory owner references;
- valid, non-reversed, in-page `bbox`, `render_bbox`, and `sort_bbox`;
- Markdown output files, provenance records, and output paths;
- duplicate active output paths.

Minimal mode writes only the main Markdown, surviving referenced assets
(rendered once after Claim arbitration so no orphan files remain), and the
default `triage_manifest.json`. Debug JSON, reports, stage history, and contract
warnings are opt-in.

## Safe extension procedure

When changing a detector or ownership rule:

1. Keep stable element IDs and Claim fields unchanged unless the schema change
   is intentional.
2. Change the detector/module policy, not the page commit or emitter layer.
3. Preserve `render_bbox` versus `sort_bbox` semantics.
4. Add a focused unit test for the new geometry or ownership case.
5. Run the debug contract on focused pages that exercise the changed geometry.
6. Run focused manifests, then the configured full-range manifests.
7. Save an output snapshot and regression manifest before handing results to visual review.

For a local regression run, use the generic manifest command:

```bash
python -m nativePDF_structurer.regression_manifest verify \
  /path/to/parser-output /path/to/manifest.json
```

Project-specific PDFs, page selections, manifests, and visual issue records
belong in a private local regression directory rather than the published
source tree. Byte-level manifests verify the output contract; visual review
is still required because equal hashes do not prove that a page layout is
semantically preferable.

## Reading-order backend

The package exposes one narrow reading-order backend contract. It receives page
atoms in virtual upright coordinates and returns ordered atoms plus layout
metadata:

```text
page atoms -> ordered atoms + layout metadata
```

Any alternative implementation must preserve Markdown, non-text asset hashes,
element ordering, and page-level provenance before it can enter the published
package.
