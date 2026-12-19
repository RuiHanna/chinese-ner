from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from .entities import BIO_LABELS, bio_to_entities
from .io import read_json

IGNORE_INDEX = -100
LABEL_IDS = {label: index for index, label in enumerate(BIO_LABELS)}


def select_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求使用 CUDA，但当前 PyTorch 无法访问 CUDA 设备")
    return device


@dataclass
class Window:
    row: int
    input_ids: list[int]
    owned_start: int
    owned_end: int
    labels: list[int]


class CharacterEncoder:
    def __init__(self, tokenizer, max_length: int, context: int):
        if max_length > tokenizer.model_max_length or not 0 <= context * 2 < max_length - 2:
            raise ValueError("BERT 序列长度或上下文长度不合法")
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.context = context
        self._characters = {}

    def windows(self, text: str, row: int = 0, tags: list[str] | None = None) -> list[Window]:
        if tags is not None and len(tags) != len(text):
            raise ValueError("字符和 BIO 标签数量不一致")
        unfamiliar = list(dict.fromkeys(char for char in text if char not in self._characters))
        if unfamiliar:
            pieces = self.tokenizer(unfamiliar, add_special_tokens=False)["input_ids"]
            for char, ids in zip(unfamiliar, pieces, strict=True):
                self._characters[char] = ids[0] if len(ids) == 1 else self.tokenizer.unk_token_id
        ids = [self._characters[char] for char in text]
        result = []
        block = self.max_length - 2 - 2 * self.context
        for start in range(0, len(ids), block):
            end = min(len(ids), start + block)
            left = max(0, start - self.context)
            right = min(len(ids), end + self.context)
            token_ids = [self.tokenizer.cls_token_id, *ids[left:right], self.tokenizer.sep_token_id]
            first = 1 + start - left
            last = first + end - start
            labels = [IGNORE_INDEX] * len(token_ids)
            if tags is not None:
                labels[first:last] = [LABEL_IDS[tag] for tag in tags[start:end]]
            result.append(Window(row, token_ids, first, last, labels))
        return result

    def batch(self, windows: list[Window]) -> dict[str, torch.Tensor]:
        inputs = self.tokenizer.pad(
            [{"input_ids": window.input_ids} for window in windows], return_tensors="pt"
        )
        width = inputs["input_ids"].shape[1]
        inputs["labels"] = torch.tensor([
            window.labels + [IGNORE_INDEX] * (width - len(window.labels)) for window in windows
        ])
        return inputs


class BertNER:
    def __init__(self, model_path: Path, device: str = "cpu"):
        self.device = select_device(device)
        options = read_json(model_path / "ner_settings.json")
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
        self.encoder = CharacterEncoder(tokenizer, options["max_length"], options["context_characters"])
        self.batch_size = options["eval_batch_size"]
        self.model = AutoModelForTokenClassification.from_pretrained(
            model_path, local_files_only=True
        ).float().to(self.device).eval()
        self.labels = self.model.config.id2label

    @torch.inference_mode()
    def predict(self, text: str):
        windows = self.encoder.windows(text)
        tags = []
        for start in range(0, len(windows), self.batch_size):
            page = windows[start:start + self.batch_size]
            inputs = self.encoder.batch(page)
            inputs.pop("labels")
            logits = self.model(**inputs.to(self.device)).logits
            for window, row in zip(page, logits.argmax(-1).tolist(), strict=True):
                tags.extend(self.labels[index] for index in row[window.owned_start:window.owned_end])
        return bio_to_entities(text, tags, strict=False)
