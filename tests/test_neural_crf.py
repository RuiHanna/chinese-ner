from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from ner.bert import LABEL_IDS
from ner.entities import BIO_LABELS, Entity
from ner.neural_crf import NeuralCRF
from ner.sequence_crf import LinearChainCRF


class NeuralCRFTests(unittest.TestCase):
    def test_loss_and_decode_match_enumeration_with_padding(self):
        crf = LinearChainCRF()
        random = torch.Generator().manual_seed(42)
        with torch.no_grad():
            for parameter in crf.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=random))
        emissions = torch.randn(2, 3, len(BIO_LABELS), generator=random, requires_grad=True)
        lengths = [3, 1]
        gold = [[1, 2, 0], [3]]
        labels = torch.tensor([gold[0], [3, -100, -100]])
        mask = labels != -100
        expected_loss = torch.zeros(())
        expected_paths = []
        for row, length in enumerate(lengths):
            scored = {}
            for path in product(range(len(BIO_LABELS)), repeat=length):
                previous = "O"
                for label in path:
                    tag = BIO_LABELS[label]
                    if tag.startswith("I-") and tag[2:] != previous[2:]:
                        break
                    previous = tag
                else:
                    score = crf.start[path[0]] + crf.end[path[-1]]
                    score += sum(emissions[row, i, label] for i, label in enumerate(path))
                    score += sum(crf.transitions[left, right] for left, right in zip(path, path[1:]))
                    scored[path] = score
            expected_loss += torch.logsumexp(torch.stack(list(scored.values())), 0) - scored[tuple(gold[row])]
            expected_paths.append(list(max(scored, key=scored.get)))
        loss = crf(emissions, labels, mask)
        torch.testing.assert_close(loss, expected_loss)
        self.assertEqual(crf.decode(emissions, lengths), expected_paths)
        loss.backward()
        self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in crf.parameters()))
        self.assertTrue(torch.all(emissions.grad[1, 1:] == 0))

    def test_bilstm_ignores_right_padding_and_uses_training_vocabulary(self):
        settings = {"min_char_frequency": 1, "embedding_dim": 4, "hidden_size": 5,
                    "num_layers": 1, "dropout": 0.0}
        tagger = NeuralCRF.for_training("bilstm_crf", settings, [{"text": "北京大学"}], torch.device("cpu"))
        tagger.model.eval()
        short, long = tagger.encode("北京"), tagger.encode("陌生北京")
        self.assertEqual(long[:2], [1, 1])
        with torch.no_grad():
            torch.testing.assert_close(tagger.emissions([short])[0], tagger.emissions([short, long])[0, :2])

    def test_bilstm_checkpoint_with_flattened_parameter_storage(self):
        settings = {"min_char_frequency": 1, "embedding_dim": 4, "hidden_size": 5,
                    "num_layers": 1, "dropout": 0.0}
        method = "bilstm_crf"
        tagger = NeuralCRF.for_training(method, settings, [{"text": "北京大学"}], torch.device("cpu"))
        # Reproduce the disjoint views into a flat buffer created by cuDNN on CUDA.
        with torch.no_grad():
            weights = list(tagger.model.lstm.parameters())
            flat = torch.cat([weight.flatten() for weight in weights])
            for weight, chunk in zip(weights, flat.split([weight.numel() for weight in weights]), strict=True):
                weight.set_(chunk.view_as(weight))

        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint"
            tagger.save(checkpoint, settings, {"best_epoch": 1})
            reloaded = NeuralCRF.from_checkpoint(method, checkpoint, "cpu")
            torch.testing.assert_close(reloaded.model.state_dict(), tagger.model.state_dict())
            self.assertEqual(reloaded.predict("北京大学"), tagger.predict("北京大学"))

    def test_bert_crf_checkpoint_keeps_entity_across_windows(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "pretrained"
            source.mkdir()
            vocab = source / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n北\n京\n", encoding="utf-8")
            tokenizer = BertTokenizerFast(vocab_file=str(vocab))
            tokenizer.save_pretrained(source)
            BertModel(BertConfig(
                vocab_size=len(tokenizer), hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
                intermediate_size=16, max_position_embeddings=8,
            ), add_pooling_layer=False).save_pretrained(source)
            settings = {"pretrained": str(source), "max_length": 8, "context_characters": 1, "eval_batch_size": 1}
            model = NeuralCRF.for_training("bert_crf", settings, [], torch.device("cpu"))
            with torch.no_grad():
                model.model.classifier.weight.zero_()
                model.model.classifier.bias.fill_(-20)
                model.model.classifier.bias[LABEL_IDS["B-ORG"]] = 0
                model.model.classifier.bias[LABEL_IDS["I-ORG"]] = 10
            checkpoint = Path(directory) / "checkpoint"
            model.save(checkpoint, settings, {"best_epoch": 1})
            reloaded = NeuralCRF.from_checkpoint("bert_crf", checkpoint, "cpu")
            text = "北京 😀北京"
            self.assertEqual(len(reloaded.encoder.windows(text)), 2)
            self.assertEqual(reloaded.predict(text), [Entity(0, len(text), "ORG", text)])
            self.assertEqual(reloaded.predict(""), [])
