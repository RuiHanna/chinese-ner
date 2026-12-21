from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ner.crf import train_crf
from ner.entities import Entity, entities_to_bio
from ner.io import write_jsonl
from ner.predict import load_predictor


class CRFTests(unittest.TestCase):
    def test_train_reload_and_predict_original_offsets(self):
        text = "😀李华在北京大学。"
        entities = [Entity(1, 3, "PER", "李华"), Entity(4, 8, "ORG", "北京大学")]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.jsonl"
            config = {
                "paths": {"processed": root, "crf_model": root / "model.crfsuite"},
                "crf": {"max_iterations": 30, "l1": 0.0, "l2": 0.1},
            }
            example = {"text": text, "tags": entities_to_bio(text, entities)}
            write_jsonl(train, [example] * 8)
            with redirect_stdout(StringIO()):
                train_crf(config)
            model = load_predictor("crf", config)
            self.assertEqual(model.predict(text), entities)
            self.assertEqual(model.predict(""), [])

            write_jsonl(train, [example])
            with self.assertRaisesRegex(ValueError, "当前训练集不匹配"):
                load_predictor("crf", config)
