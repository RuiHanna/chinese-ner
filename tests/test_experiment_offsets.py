import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ner.data import sha256
from ner.entities import Entity
from ner.evaluation import score_counts
from ner.experiment import before_validation_counts, run_experiment
from ner.io import read_json, read_jsonl, write_json, write_jsonl


class OffsetExperimentTests(unittest.TestCase):
    def test_raw_items_are_scored_once_and_context_is_excluded(self):
        text = "我想去北京和上海"
        gold = [Entity(3, 5, "LOC", "北京"), Entity(6, 8, "LOC", "上海")]
        beijing = {"start": 3, "end": 5, "label": "LOC", "text": "北京"}
        shanghai = {"start": 4, "end": 6, "label": "LOC", "text": "上海"}
        chunks = [
            {"offset": 0, "length": 6, "start": 0, "end": 4, "entities": [beijing, beijing]},
            {"offset": 2, "length": 6, "start": 4, "end": 8, "entities": [
                dict(beijing, start=1, end=3),  # duplicate context, not owned by this core
                shanghai, dict(shanghai, text="北京"), dict(shanghai, label=["LOC"]),
                dict(shanghai, start=True), dict(shanghai, start=-1), {}, None,
            ]},
        ]
        self.assertEqual(before_validation_counts(text, gold, chunks), (2, 7, 0))

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        data = Path(temp.name) / "processed"
        self.results = Path(temp.name) / "results"
        self.config = {
            "paths": {"processed": data, "results": self.results},
            "llm": {"model": "mock"},
            "experiment": {"network_notes": "offline test"},
        }
        write_jsonl(data / "train.jsonl", [{"id": "x", "text": "人", "tags": ["O"]}])
        write_jsonl(data / "test.jsonl", [
            {"id": "a", "text": "北京", "tags": ["B-LOC", "I-LOC"]},
            {"id": "b", "text": "去上海", "tags": ["O", "B-LOC", "I-LOC"]},
        ])
        write_json(data / "manifest.json", {
            "split_sha256": {name: sha256(data / f"{name}.jsonl") for name in ("train", "test")},
            "test_subset_ids": ["b"],
        })
        plot = patch("ner.plots.plot_experiment")
        plot.start()
        self.addCleanup(plot.stop)

    def make_full_results(self):
        inference = []
        for start, text in enumerate(("北京", "上海")):
            chunk = {"offset": 0, "start": 0, "end": start + 2, "length": start + 2,
                     "entities": [{"text": text, "label": "LOC", "start": 0, "end": 2}]}
            inference.append(([Entity(start, start + 2, "LOC", text)], {
                "seconds": 1.0, "cache_hit": False, "api_requests": 1, "cached_chunks": 0,
                "llm_validation": {"corrected": start}, "raw_chunks": [chunk],
            }))
        with patch("ner.experiment.load_predictor"), patch(
            "ner.experiment.infer_llm_rows", return_value=inference
        ):
            run_experiment(self.config, ["llm"], "full", llm_workers=2)
        return self.results / "full" / "llm"

    def test_full_scoring_and_offline_subset(self):
        full = self.make_full_results()
        source = read_json(full / "summary.json")
        self.assertEqual(source["before_validation"], score_counts(1, 1, 1))
        self.assertEqual(source["metrics"]["overall"], score_counts(2, 0, 0))
        with patch("ner.experiment.load_predictor", side_effect=AssertionError):
            run_experiment(self.config, ["llm"], "subset", from_full=True)
        directory = self.results / "subset" / "llm"
        subset = read_json(directory / "summary.json")
        self.assertEqual(subset["derived_from_full"], source["comparison_id"])
        self.assertEqual(subset["new_api_requests"], 0)
        self.assertEqual(source["new_api_requests"], 2)
        self.assertEqual(subset["llm_protocol"], source["llm_protocol"])
        self.assertEqual(subset["sample_ids"], ["b"])
        self.assertEqual(subset["llm_output_mode"], "offsets")
        self.assertEqual(subset["llm_validation"]["corrected"], 1)
        self.assertEqual(subset["before_validation"], score_counts(0, 1, 1))
        self.assertEqual(subset["metrics"]["overall"], score_counts(1, 0, 0))
        self.assertEqual(read_jsonl(directory / "predictions.jsonl"),
                         read_jsonl(full / "predictions.jsonl")[1:])
        with (directory / "validation_comparison.csv").open(encoding="utf-8-sig") as stream:
            self.assertEqual([(r["stage"], float(r["f1"])) for r in csv.DictReader(stream)],
                             [("before", 0), ("after", 1)])

    def test_legacy_text_only_results_do_not_gain_raw_scores(self):
        full = self.make_full_results()
        source = read_json(full / "summary.json")
        source.pop("before_validation")
        write_json(full / "summary.json", dict(source, llm_output_mode="text"))
        records = read_jsonl(full / "predictions.jsonl")
        for record in records:
            record.pop("raw_chunks")
        write_jsonl(full / "predictions.jsonl", records)
        run_experiment(self.config, ["llm"], "subset", from_full=True)
        directory = self.results / "subset" / "llm"
        self.assertNotIn("before_validation", read_json(directory / "summary.json"))
        self.assertFalse((directory / "validation_comparison.csv").exists())

    def test_wrong_split_and_mismatched_manifest_rejected(self):
        with self.assertRaises(ValueError):
            run_experiment(self.config, ["llm"], "full", from_full=True)
        full = self.make_full_results()
        old = read_json(full / "summary.json")
        write_json(full / "summary.json", dict(old, comparison_id="other"))
        with self.assertRaises(ValueError):
            run_experiment(self.config, ["llm"], "subset", from_full=True)
