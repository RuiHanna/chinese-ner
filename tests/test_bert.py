from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from transformers import BertConfig, BertForTokenClassification, BertTokenizerFast

from ner.bert import BertNER, CharacterEncoder, IGNORE_INDEX, LABEL_IDS
from ner.entities import BIO_LABELS
from ner.io import write_json


class BertTests(unittest.TestCase):
    def test_character_alignment_across_windows_and_cpu_reload(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            vocab = path / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n北\n京\n字\n", encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(vocab))
            encoder = CharacterEncoder(tokenizer, max_length=8, context=1)
            text = "北京 😀字北京"
            tags = ["B-LOC", "I-LOC", "O", "O", "O", "B-LOC", "I-LOC"]
            windows = encoder.windows(text, tags=tags)
            self.assertEqual(len(windows), 2)
            self.assertEqual(
                [label for window in windows for label in window.labels if label != IGNORE_INDEX],
                [LABEL_IDS[tag] for tag in tags],
            )
            self.assertEqual(int((encoder.batch(windows)["labels"] != IGNORE_INDEX).sum()), len(text))
            model = BertForTokenClassification(BertConfig(
                vocab_size=len(tokenizer), hidden_size=8, num_hidden_layers=1,
                num_attention_heads=2, intermediate_size=16, max_position_embeddings=8,
                id2label=dict(enumerate(BIO_LABELS)), label2id=LABEL_IDS,
            ))
            with torch.no_grad():
                model.classifier.weight.zero_()
                model.classifier.bias.zero_()
                model.classifier.bias[LABEL_IDS["B-LOC"]] = 1
            model.save_pretrained(path)
            tokenizer.save_pretrained(path)
            write_json(path / "ner_settings.json", {"max_length": 8, "context_characters": 1, "eval_batch_size": 2})
            predictor = BertNER(path)
            entities = predictor.predict(text)
            self.assertEqual([(e.start, e.end, e.text) for e in entities],
                             [(i, i + 1, char) for i, char in enumerate(text)])
            self.assertEqual(predictor.predict(""), [])
