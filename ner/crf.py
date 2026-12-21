"""Character-level linear-chain CRF for MSRA BIO tagging."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from unicodedata import category

import pycrfsuite

from .data import sha256
from .entities import Entity, bio_to_entities
from .io import read_json, read_jsonl, write_json


FEATURE_VERSION = 1


def character_features(text: str) -> list[list[str]]:
    padded = ["<BOS2>", "<BOS>", *text, "<EOS>", "<EOS2>"]
    return [
        [
            "bias",
            f"char={char}",
            f"category={category(char)}",
            f"prev={padded[i - 1]}",
            f"next={padded[i + 1]}",
            f"prev2={padded[i - 2]}",
            f"next2={padded[i + 2]}",
            f"left_pair={padded[i - 1]}{char}",
            f"right_pair={char}{padded[i + 1]}",
        ]
        for i, char in enumerate(text, 2)
    ]


def train_crf(config: dict) -> None:
    paths = config["paths"]
    options = config["crf"]
    source = paths["processed"] / "train.jsonl"
    output = paths["crf_model"]
    train_sha256 = sha256(source)
    rows = read_jsonl(source)
    if not rows:
        raise ValueError("CRF 训练集为空")

    params = {
        "c1": options["l1"],
        "c2": options["l2"],
        "max_iterations": options["max_iterations"],
        "feature.possible_transitions": True,
    }
    trainer = pycrfsuite.Trainer(algorithm="lbfgs", verbose=True, params=params)
    print(f"CRF CPU 训练，读取 {len(rows):,} 条标注样本", flush=True)
    for row in rows:
        text, tags = row["text"], row["tags"]
        bio_to_entities(text, tags)
        trainer.append(character_features(text), tags)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / output.name
        trainer.train(str(temporary))
        temporary.replace(output)
    write_json(output.with_suffix(".json"), {
        "feature_version": FEATURE_VERSION,
        "train_sha256": train_sha256,
        "train_examples": len(rows),
        "algorithm": "lbfgs",
        "parameters": params,
    })
    print(f"CRF 模型已保存至 {output}", flush=True)


class CRFNER:
    def __init__(self, model_path: Path, train_path: Path):
        metadata = read_json(model_path.with_suffix(".json"))
        if metadata["feature_version"] != FEATURE_VERSION:
            raise ValueError("CRF 字符特征版本不匹配，请重新运行 train-crf")
        if train_path.is_file() and metadata["train_sha256"] != sha256(train_path):
            raise ValueError("CRF 模型与当前训练集不匹配，请重新运行 train-crf")
        self.tagger = pycrfsuite.Tagger()
        # Keep the backing bytes alive for the tagger. This also avoids holding a file lock.
        self._model_bytes = model_path.read_bytes()
        self.tagger.open_inmemory(self._model_bytes)
        self.lock = Lock()

    def predict(self, text: str) -> list[Entity]:
        if not text:
            return []
        features = character_features(text)
        # Streamlit shares cached models across sessions. Tagger holds the last input.
        with self.lock:
            tags = self.tagger.tag(features)
        return bio_to_entities(text, tags, strict=False)
