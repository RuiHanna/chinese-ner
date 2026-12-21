"""Character-level BiLSTM-CRF and BERT-CRF training and local inference."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .bert import CharacterEncoder, IGNORE_INDEX, LABEL_IDS, Window, select_device
from .entities import BIO_LABELS, bio_to_entities
from .io import read_json, write_json
from .sequence_crf import LinearChainCRF

PAD = 0
UNKNOWN = 1
BILSTM_SETTINGS = ("embedding_dim", "hidden_size", "num_layers", "dropout")


class BiLSTMCRF(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embedding_dim, hidden_size, num_layers=num_layers,
                            batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0)
        self.classifier = nn.Linear(2 * hidden_size, len(BIO_LABELS))
        self.crf = LinearChainCRF()

    def forward(self, input_ids: torch.Tensor, lengths: list[int]) -> torch.Tensor:
        embedded = self.dropout(self.embedding(input_ids))
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        encoded, _ = self.lstm(packed)
        padded, _ = pad_packed_sequence(encoded, batch_first=True)
        return self.classifier(self.dropout(padded))


class BertCRF(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(backbone.config.hidden_dropout_prob)
        self.classifier = nn.Linear(backbone.config.hidden_size, len(BIO_LABELS))
        self.crf = LinearChainCRF()

    def forward(self, **inputs) -> torch.Tensor:
        hidden = self.backbone(**inputs).last_hidden_state
        return self.classifier(self.dropout(hidden))


@dataclass
class Sentence:
    row: int
    inputs: list[int] | list[Window]
    labels: torch.Tensor


class NeuralCRF:
    def __init__(self, method, model, device, *, encoder=None, vocab=None, batch_size=1):
        self.method = method
        self.model = model.to(device)
        self.device = device
        self.encoder = encoder
        self.vocab = vocab
        self.batch_size = batch_size

    @classmethod
    def for_training(cls, method, options, rows, device):
        if method == "bert_crf":
            tokenizer = AutoTokenizer.from_pretrained(options["pretrained"], use_fast=True)
            encoder = CharacterEncoder(tokenizer, options["max_length"], options["context_characters"])
            model = BertCRF(AutoModel.from_pretrained(options["pretrained"], add_pooling_layer=False))
            return cls(method, model, device, encoder=encoder, batch_size=options["eval_batch_size"])
        counts = Counter(char for row in rows for char in row["text"])
        chars = [char for char in sorted(counts) if counts[char] >= options["min_char_frequency"]]
        vocab = {char: index for index, char in enumerate(chars, 2)}
        model = BiLSTMCRF(len(vocab) + 2, **{key: options[key] for key in BILSTM_SETTINGS})
        return cls(method, model, device, vocab=vocab)

    @classmethod
    def from_checkpoint(cls, method, directory: Path, device_name: str):
        options = read_json(directory / "ner_settings.json")
        if options["method"] != method or read_json(directory / "labels.json") != LABEL_IDS:
            raise ValueError("模型类型或 BIO 标签映射与当前项目不一致")
        device = select_device(device_name)
        if method == "bert_crf":
            tokenizer = AutoTokenizer.from_pretrained(directory, use_fast=True, local_files_only=True)
            encoder = CharacterEncoder(tokenizer, options["max_length"], options["context_characters"])
            backbone = AutoModel.from_config(AutoConfig.from_pretrained(directory, local_files_only=True),
                                             add_pooling_layer=False)
            model = BertCRF(backbone)
            inputs = {"encoder": encoder, "batch_size": options["eval_batch_size"]}
        else:
            vocab = read_json(directory / "vocab.json")
            model = BiLSTMCRF(len(vocab) + 2, **{key: options[key] for key in BILSTM_SETTINGS})
            inputs = {"vocab": vocab}
        model.load_state_dict(load_file(str(directory / "model.safetensors")))
        return cls(method, model.eval(), device, **inputs)

    def save(self, directory: Path, options: dict, metadata: dict) -> None:
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory.parent) as scratch:
            weights = Path(scratch) / "model.safetensors"
            # cuDNN can store LSTM parameters as slices of a shared flat buffer.
            state = {name: value.to(device="cpu", copy=True, memory_format=torch.contiguous_format)
                     for name, value in self.model.state_dict().items()}
            save_file(state, str(weights))
            directory.mkdir(exist_ok=True)
            weights.replace(directory / weights.name)
        if self.encoder is None:
            write_json(directory / "vocab.json", self.vocab)
            keys = BILSTM_SETTINGS
        else:
            self.model.backbone.config.save_pretrained(directory)
            self.encoder.tokenizer.save_pretrained(directory)
            keys = ("max_length", "context_characters", "eval_batch_size")
        write_json(directory / "labels.json", LABEL_IDS)
        write_json(directory / "ner_settings.json", {
            **{key: options[key] for key in keys}, **metadata, "method": self.method,
        })

    def encode(self, text: str) -> list[int] | list[Window]:
        if self.encoder is not None:
            return self.encoder.windows(text)
        return [self.vocab.get(char, UNKNOWN) for char in text]

    def examples(self, rows):
        examples = []
        for row, example in enumerate(rows):
            text, tags = example["text"], example["tags"]
            if not text:
                raise ValueError("神经网络 CRF 的训练和验证样本不能为空")
            bio_to_entities(text, tags)
            examples.append(Sentence(row, self.encode(text), torch.tensor([LABEL_IDS[tag] for tag in tags])))
        return examples

    @staticmethod
    def collate(items):
        labels = pad_sequence([item.labels for item in items], batch_first=True, padding_value=IGNORE_INDEX)
        return items, {"labels": labels}

    def emissions(self, sentences, *, limit_windows=False) -> torch.Tensor:
        if self.encoder is None:
            lengths = [len(ids) for ids in sentences]
            padded = pad_sequence([torch.tensor(ids) for ids in sentences], batch_first=True, padding_value=PAD)
            return self.model(padded.to(self.device), lengths)

        windows = [window for sentence in sentences for window in sentence]
        window_batch = self.batch_size if limit_windows else len(windows)
        pieces = []
        for start in range(0, len(windows), window_batch):
            page = windows[start:start + window_batch]
            batch = self.encoder.batch(page)
            batch.pop("labels")
            logits = self.model(**batch.to(self.device))
            pieces.extend(scores[window.owned_start:window.owned_end]
                          for window, scores in zip(page, logits, strict=True))

        merged = []
        offset = 0
        for sentence in sentences:
            end = offset + len(sentence)
            merged.append(torch.cat(pieces[offset:end]))
            offset = end
        return pad_sequence(merged, batch_first=True)

    def batch_loss(self, items, batch, *, decode=False):
        logits = self.emissions([item.inputs for item in items])
        labels = batch["labels"].to(self.device)
        loss = self.model.crf(logits, labels, labels != IGNORE_INDEX)
        predictions = self.model.crf.decode(logits, [len(item.labels) for item in items]) if decode else None
        return loss, predictions

    @torch.inference_mode()
    def predict(self, text: str):
        if not text:
            return []
        logits = self.emissions([self.encode(text)], limit_windows=True)
        ids = self.model.crf.decode(logits, [len(text)])[0]
        return bio_to_entities(text, [BIO_LABELS[index] for index in ids])
