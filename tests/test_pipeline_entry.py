"""Tests for the public pipeline entry point."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pymupdf as fitz

from nativePDF_structurer.config import ParseRunContext, RunConfig
from nativePDF_structurer.pipeline import run
from nativePDF_structurer.result import ParseResult


class _OpenDocumentStub:
    """Provide the context-manager and page-count API used by run()."""

    page_count = 8

    def __enter__(self) -> "_OpenDocumentStub":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class PipelineEntryTests(unittest.TestCase):
    """Protect configuration transfer and result identity at the boundary."""

    def test_run_returns_pipeline_parse_result_without_copying(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".pdf") as source:
            config = RunConfig(
                source_pdf=Path(source.name),
                output_dir=Path(source.name).with_suffix(""),
                pages=(2, 5),
                debug_output=True,
                enable_heading_detection=False,
                enable_font_heading_inference=True,
                enable_table_header_detection=True,
                keep_header_text=True,
                enable_formula_detection=False,
                enable_pdf_outline_heading_assignment=False,
                force_pure_text_table_to_markdown=True,
            )
            expected = ParseResult(summary={"processed_pages": 2})
            pipeline_main = Mock(return_value=expected)
            with patch(
                "nativePDF_structurer.pipeline.main",
                pipeline_main,
            ), patch(
                "nativePDF_structurer.pipeline.fitz.open",
                return_value=_OpenDocumentStub(),
            ):
                actual = run(config)

        self.assertIs(actual, expected)
        pipeline_main.assert_called_once()
        context = pipeline_main.call_args.args[0]
        self.assertIsInstance(context, ParseRunContext)
        self.assertIs(context.config, config)
        self.assertEqual(context.page_numbers, (2, 5))
        self.assertFalse(
            context.config.enable_pdf_outline_heading_assignment
        )
        self.assertTrue(context.config.force_pure_text_table_to_markdown)

    def test_pipeline_module_has_no_global_mutations(self) -> None:
        pipeline_path = (
            Path(__file__).resolve().parent.parent
            / "nativePDF_structurer"
            / "pipeline.py"
        )
        tree = ast.parse(
            pipeline_path.read_text(encoding="utf-8"),
            filename=str(pipeline_path),
        )
        global_nodes = [
            node for node in ast.walk(tree) if isinstance(node, ast.Global)
        ]
        self.assertEqual(global_nodes, [])

    def test_multiprocess_workers_match_single_worker_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_path = root / "sample.pdf"
            doc = fitz.open()
            for page_index in range(4):
                page = doc.new_page(width=400, height=500)
                page.insert_text(
                    (40, 40),
                    f"Chapter {page_index + 1} Overview",
                    fontsize=16,
                )
                page.insert_text(
                    (40, 80),
                    f"Body paragraph on page {page_index + 1} with normal text.",
                    fontsize=11,
                )
                # Draw a small vector diagram so visual_regions are exercised.
                shape = page.new_shape()
                shape.draw_rect(fitz.Rect(40, 120, 200, 220))
                shape.draw_circle(fitz.Point(120, 170), 30)
                shape.finish(color=(0, 0, 0), width=1.0)
                shape.commit()
            doc.save(pdf_path)
            doc.close()

            out_single = root / "out_1w"
            out_multi = root / "out_2w"
            with contextlib.redirect_stdout(io.StringIO()):
                run(
                    RunConfig(
                        source_pdf=pdf_path,
                        output_dir=out_single,
                        workers=1,
                    )
                )
                run(
                    RunConfig(
                        source_pdf=pdf_path,
                        output_dir=out_multi,
                        workers=2,
                    )
                )

            md_single = (
                out_single / "document_with_reflowed_text_and_tables.md"
            ).read_text(encoding="utf-8")
            md_multi = (
                out_multi / "document_with_reflowed_text_and_tables.md"
            ).read_text(encoding="utf-8")
            self.assertEqual(md_single, md_multi)

            triage_single = json.loads(
                (out_single / "triage_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            triage_multi = json.loads(
                (out_multi / "triage_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(triage_single, triage_multi)


if __name__ == "__main__":
    unittest.main()
