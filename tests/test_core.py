from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from ner.data import read_bio, sample_test, split_training, statistics
from ner.dictionary import DictionaryNER, build_dictionary
from ner.entities import Entity, bio_to_entities, entities_to_bio, validate_entity
from ner.evaluation import analyze_errors, evaluate


class DataTests(unittest.TestCase):
    def test_bio_reader_preserves_spaces_and_final_sentence(self):
        with TemporaryDirectory() as directory:
            bio = Path(directory) / "train.txt"
            bio.write_text("北\tB-LOC\n京\tI-LOC\n \tO\n\n0\t", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_bio(bio, "train")
            rows = read_bio(bio, "train", allow_missing_o=True)
            self.assertEqual([row["text"] for row in rows], ["北京 ", "0"])
            self.assertEqual([row["id"] for row in rows], ["train-000001", "train-000002"])
            counts = statistics(rows)
            self.assertEqual((counts["sentences"], counts["characters"], counts["entities"]), (2, 4, 1))
            self.assertEqual(counts["by_label"], {"PER": 0, "LOC": 1, "ORG": 0})

    def test_split_groups_duplicate_text_and_preserves_test_sampling(self):
        rows = [{"id": str(i), "text": value} for i, value in enumerate("甲乙甲丙丁戊")]
        train, validation, removed = split_training(rows, {"乙"}, .5, 42)
        self.assertEqual(removed, 1)
        left, right = ({row["text"] for row in split} for split in (train, validation))
        self.assertFalse(left & right or "乙" in left | right)
        self.assertEqual((train, validation, removed), split_training(rows, {"乙"}, .5, 42))
        expected = sorted(Random(42).sample(range(len(rows)), 3))
        self.assertEqual(sample_test(rows, 3, 42), [str(i) for i in expected])


class EntityTests(unittest.TestCase):
    def test_round_trip_and_strict_orphan_handling(self):
        text = "😀北京大学李华"
        entities = [Entity(1, 5, "ORG", "北京大学"), Entity(5, 7, "PER", "李华")]
        self.assertEqual(bio_to_entities(text, entities_to_bio(text, entities)), entities)
        with self.assertRaises(ValueError):
            bio_to_entities("华", ["I-PER"])
        self.assertEqual(bio_to_entities("华", ["I-PER"], strict=False), [Entity(0, 1, "PER", "华")])

    def test_validation_and_overlap(self):
        text = "北京大学"
        for invalid in [
            Entity(-1, 2, "LOC", "北京"), Entity(False, 2, "LOC", "北京"),
            Entity(0, 4, "LOC", "北京"), Entity(0, 2, "MISC", "北京"), Entity(0, 5, "ORG", text),
        ]:
            self.assertFalse(validate_entity(text, invalid))
        with self.assertRaises(ValueError):
            entities_to_bio(text, [Entity(0, 2, "LOC", "北京"), Entity(0, 4, "ORG", text)])


class EvaluationTests(unittest.TestCase):
    def test_min_length_only_filters_inference(self):
        dictionary = {"LOC": {"京": 4, "北京": 2}, "PER": {}, "ORG": {}}
        model = DictionaryNER(dictionary, ["PER", "LOC", "ORG"], min_length=2)
        self.assertEqual(model.predict("京和北京"), [Entity(2, 4, "LOC", "北京")])
        self.assertEqual(dictionary["LOC"]["京"], 4)

    def test_strict_matches_and_seen_groups(self):
        text = "李华到北京大学"
        person = Entity(0, 2, "PER", "李华")
        university = Entity(3, 7, "ORG", "北京大学")
        location = Entity(3, 5, "LOC", "北京")
        metrics = evaluate(
            [(text, [person, university], [person, person, location])], {("李华", "PER")}
        )
        self.assertEqual(metrics["overall"]["f1"], 0.5)
        self.assertEqual(metrics["PER"]["f1"], 1.0)
        self.assertEqual(metrics["seen"]["tp"], 1)
        self.assertEqual((metrics["unseen"]["fp"], metrics["unseen"]["fn"]), (1, 1))
        self.assertEqual(evaluate([])["overall"]["precision"], 0.0)

    def test_errors_are_paired_once(self):
        gold = [Entity(0, 2, "PER", "李华"), Entity(3, 7, "ORG", "北京大学"), Entity(8, 10, "LOC", "南京")]
        predicted = [Entity(0, 2, "LOC", "李华"), Entity(3, 5, "ORG", "北京"), Entity(11, 13, "PER", "张三")]
        self.assertEqual([item["type"] for item in analyze_errors(gold, predicted)],
                         ["label", "boundary", "missed", "spurious"])

    def test_longest_match_and_frequency_tie(self):
        rows = [
            {"text": "北京大学", "tags": ["B-ORG", "I-ORG", "I-ORG", "I-ORG"]},
            {"text": "北京", "tags": ["B-LOC", "I-LOC"]},
            {"text": "北京", "tags": ["B-ORG", "I-ORG"]},
            {"text": "南京南京", "tags": ["B-ORG", "I-ORG", "B-ORG", "I-ORG"]},
            {"text": "南京", "tags": ["B-LOC", "I-LOC"]},
        ]
        predictor = DictionaryNER(build_dictionary(rows), ["PER", "LOC", "ORG"])
        self.assertEqual(
            predictor.predict("北京大学在北京，途经南京"),
            [Entity(0, 4, "ORG", "北京大学"), Entity(5, 7, "LOC", "北京"), Entity(10, 12, "ORG", "南京")],
        )
