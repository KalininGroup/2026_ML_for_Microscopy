"""Unit tests for the Materials Tetrahedron KG package."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from tetrahedron_kg.consolidate_kg import consolidate_kg
from tetrahedron_kg.eval_benchmark import run_benchmark
from tetrahedron_kg.figure_triage import triage_figure
from tetrahedron_kg.kg_builder import build_kg, canonicalize_label, make_node_id, save_all_kg_exports
from tetrahedron_kg.kg_query import query_kg
from tetrahedron_kg.llm_client import ClaudeClient, extract_json_from_text


class TestTetrahedronKG(unittest.TestCase):
    def test_canonicalize_label_and_node_id(self) -> None:
        self.assertEqual(canonicalize_label("gamma-prime precipitate"), "γ′ precipitate")
        self.assertEqual(canonicalize_label("γ' precipitate"), "γ′ precipitate")
        self.assertEqual(
            make_node_id("Structure", canonicalize_label("gamma-prime precipitate")),
            make_node_id("Structure", canonicalize_label("γ' precipitate")),
        )
        self.assertEqual(canonicalize_label("Sigma-3 boundary"), "Σ3 boundary")

    def test_extract_json_from_noisy_text(self) -> None:
        noisy = 'Here is the JSON:\n```json\n{"triplets": [{"node_1": "A", "node_2": "B",},]}\n```\nDone.'
        parsed = extract_json_from_text(noisy)
        self.assertEqual(parsed["triplets"][0]["node_1"], "A")

    def test_figure_triage_rules(self) -> None:
        keep_fig = {
            "label": "Fig. 2",
            "caption_text": "BSE-SEM micrographs showing γ′ precipitate morphology after slow cooling.",
            "image_paths": ["/fake/gr2_lrg.jpg"],
        }
        skip_schematic = {
            "label": "Fig. 1",
            "caption_text": "Schematic diagram with dimensions (in mm) of tensile samples for elevated temperatures.",
            "image_paths": ["/fake/gr1_lrg.jpg"],
        }
        skip_appendix = {
            "label": "Fig. B.1",
            "caption_text": "EDS concentration profiles in γ phase.",
            "image_paths": ["/fake/gr11_lrg.jpg"],
        }
        self.assertTrue(triage_figure(keep_fig)["keep"])
        self.assertFalse(triage_figure(skip_schematic)["keep"])
        self.assertFalse(triage_figure(skip_appendix)["keep"])

    def test_build_export_and_query_kg(self) -> None:
        triplets = [
            {
                "node_1": "Inconel 718",
                "node_1_type": "Material",
                "node_1_attrs": {},
                "edge": "undergoes",
                "node_2": "slow cooling at -5 °C/min",
                "node_2_type": "Processing",
                "node_2_attrs": {"cooling_rate": {"value": -5, "unit": "°C/min"}},
                "direction_effect": "applied",
                "quantitative_context": {"cooling_rate": "-5 °C/min"},
                "provenance": {"paper_id": "P1", "figure_label": "Fig. 1", "question": "Q1", "answer": "A1"},
            },
            {
                "node_1": "slow cooling at -5 °C/min",
                "node_1_type": "Processing",
                "node_1_attrs": {},
                "edge": "promotes",
                "node_2": "gamma-prime serration",
                "node_2_type": "Structure",
                "node_2_attrs": {},
                "direction_effect": "discrete GB-γ′",
                "quantitative_context": {},
                "provenance": {"paper_id": "P1", "figure_label": "Fig. 1", "question": "Q1", "answer": "A1"},
            },
            {
                "node_1": "EBSD-KAM",
                "node_1_type": "Characterization",
                "node_1_attrs": {"technique": "EBSD-KAM"},
                "edge": "verifies",
                "node_2": "γ' serration",
                "node_2_type": "Structure",
                "node_2_attrs": {},
                "direction_effect": "absence of strain gradient",
                "quantitative_context": {},
                "provenance": {"paper_id": "P1", "figure_label": "Fig. 4", "question": "Q2", "answer": "A2"},
            },
        ]

        kg = build_kg(triplets)
        # gamma-prime serration and γ' serration should merge into 1 node -> 4 total nodes
        self.assertEqual(kg["stats"]["num_nodes"], 4)
        self.assertEqual(kg["stats"]["num_edges"], 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            exports = save_all_kg_exports(kg, Path(tmpdir))
            for p in exports.values():
                self.assertTrue(Path(p).is_file())
            # Validate GraphML XML parses cleanly
            tree = ET.parse(exports["graphml"])
            self.assertIn("graphml", tree.getroot().tag)

        # Strict mode abstains on unseen alloy
        strict_res = query_kg(kg, "How to observe serration?", mode="strict", target_material="FSX-414")
        self.assertTrue(strict_res["abstained"])
        self.assertFalse(strict_res["material_in_graph"])

        # Transfer mode discloses unseen alloy and returns processing + characterization protocols
        transfer_res = query_kg(kg, "How to observe serration?", mode="transfer", target_material="IN939")
        self.assertFalse(transfer_res["abstained"])
        self.assertFalse(transfer_res["material_in_graph"])
        self.assertTrue(transfer_res["processing_protocols"])
        self.assertTrue(transfer_res["characterization_protocols"])

    def test_processing_preserving_consolidation(self) -> None:
        triplets = [
            {
                "node_1": "Forged IN718",
                "node_1_type": "Material",
                "node_1_attrs": {},
                "edge": "undergoes",
                "node_2": "Aging",
                "node_2_type": "Processing",
                "node_2_attrs": {},
                "provenance": {"paper_id": "P1", "figure_label": "Fig. 1", "question": "Q1", "answer": "A1"},
            },
            {
                "node_1": "Cast IN718",
                "node_1_type": "Material",
                "node_1_attrs": {},
                "edge": "undergoes",
                "node_2": "Homogenization",
                "node_2_type": "Processing",
                "node_2_attrs": {},
                "provenance": {"paper_id": "P2", "figure_label": "Fig. 2", "question": "Q2", "answer": "A2"},
            },
            {
                "node_1": "Alloy 718",
                "node_1_type": "Material",
                "node_1_attrs": {},
                "edge": "characterized_by",
                "node_2": "EBSD-KAM mapping",
                "node_2_type": "Characterization",
                "node_2_attrs": {},
                "provenance": {"paper_id": "P3", "figure_label": "Fig. 3", "question": "Q3", "answer": "A3"},
            },
            {
                "node_1": "IN718",
                "node_1_type": "Material",
                "node_1_attrs": {},
                "edge": "characterized_by",
                "node_2": "EBSD-KAM",
                "node_2_type": "Characterization",
                "node_2_attrs": {},
                "provenance": {"paper_id": "P4", "figure_label": "Fig. 4", "question": "Q4", "answer": "A4"},
            },
        ]
        kg = build_kg(triplets)
        cons, report = consolidate_kg(kg)
        mat_labels = {n["label"] for n in cons["nodes"] if n["type"] == "Material"}
        char_labels = {n["label"] for n in cons["nodes"] if n["type"] == "Characterization"}
        # Processing-qualified variants stay distinct; pure aliases merge into Inconel 718
        self.assertIn("Forged IN718", mat_labels)
        self.assertIn("Cast IN718", mat_labels)
        self.assertIn("Inconel 718", mat_labels)
        self.assertNotIn("Alloy 718", mat_labels)
        self.assertNotIn("IN718", mat_labels)
        self.assertEqual(char_labels, {"EBSD-KAM"})
        self.assertGreaterEqual(report["variant_and_processing_links_added"], 4)

    def test_benchmark_dry_run(self) -> None:
        triplets = [
            {
                "node_1": "AD730™",
                "node_1_type": "Material",
                "node_1_attrs": {},
                "edge": "undergoes",
                "node_2": "Solution treatment",
                "node_2_type": "Processing",
                "node_2_attrs": {},
                "provenance": {"paper_id": "S0925838825051412", "figure_label": "Fig. 1", "question": "Q", "answer": "A"},
            }
        ]
        kg = build_kg(triplets)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            exports = save_all_kg_exports(kg, tmp / "kg")
            q_path = Path("tetrahedron_kg/data/benchmark_questions.json")
            summary = run_benchmark(
                kg_path=Path(exports["json"]),
                questions_path=q_path,
                output_dir=tmp / "bench",
                client=ClaudeClient(dry_run=True),
                limit=3,
                workers=2,
                auto_judge=True,
            )
            self.assertEqual(summary["questions_evaluated"], 3)
            self.assertTrue((tmp / "bench" / "blinded_judge_sheet.csv").is_file())
            self.assertTrue((tmp / "bench" / "blinded_judge_ui.html").is_file())
            self.assertTrue((tmp / "bench" / "blind_key.json").is_file())
            self.assertTrue((tmp / "bench" / "auto_judge_summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
