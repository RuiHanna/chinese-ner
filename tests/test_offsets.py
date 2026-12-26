import json
import unittest

from ner.entities import Entity
from ner.offsets import parse_offsets


class OffsetTests(unittest.TestCase):
    def test_raw_offsets_survive_unique_repair(self):
        text = "姚明从上海来到北京大学，与师生交流。随后，他前往清华大学参加座谈会。"
        candidates = [
            {"text": "上海", "label": "LOC", "start": 3, "end": 5},
            {"text": "北京大学", "label": "ORG"},
            {"text": "清华大学", "label": "ORG", "start": 23, "end": 27},
        ]
        raw, final, audit = parse_offsets(text, json.dumps({"entities": candidates}))
        self.assertEqual(raw, candidates)
        self.assertEqual(final, [Entity(3, 5, "LOC", "上海"), Entity(7, 11, "ORG", "北京大学"),
                                 Entity(24, 28, "ORG", "清华大学")])
        self.assertEqual(audit["corrected"], 2)

    def test_repetitions_need_exact_integer_offsets(self):
        base = {"text": "上海", "label": "LOC"}
        rows = [
            {**base, "start": 0, "end": 2}, {**base, "start": 4, "end": 6},
            {**base, "start": False, "end": 2}, {**base, "start": 1, "end": 3}, base,
        ]
        _, final, audit = parse_offsets("上海😀 上海", json.dumps({"entities": rows}))
        self.assertEqual(final, [Entity(0, 2, "LOC", "上海"), Entity(4, 6, "LOC", "上海")])
        self.assertEqual(audit["ambiguous"], 3)
        self.assertEqual(audit["corrected"], 0)

    def test_invalid_rows_and_conflicting_spans(self):
        org = {"text": "北京大学", "label": "ORG", "start": 0, "end": 4}
        rows = [org, org, {"text": "北京", "label": "LOC", "start": 0, "end": 2},
                None, {**org, "label": []}, {**org, "text": True}, {**org, "text": "清华大学"}]
        _, final, audit = parse_offsets("北京大学", json.dumps({"entities": rows}))
        self.assertEqual(final, [Entity(0, 4, "ORG", "北京大学")])
        self.assertEqual(audit, {"invalid": 4, "ambiguous": 0, "duplicate": 1, "overlap": 1, "corrected": 0})

    def test_malformed_json_requires_retry(self):
        for content in ("bad", "[]", "{}", '{"entities":null}'):
            with self.assertRaises(ValueError):
                parse_offsets("北京", content)
