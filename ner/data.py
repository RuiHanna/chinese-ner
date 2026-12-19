from collections import Counter
from hashlib import file_digest
from pathlib import Path
from random import Random
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .entities import ENTITY_TYPES, bio_to_entities
from .io import write_json, write_jsonl


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def download_msra(config: dict) -> None:
    raw = config["paths"]["raw"]
    raw.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        source = config["data"][split]
        target = raw / source["file"]
        if target.exists():
            if sha256(target) != source["sha256"]:
                raise ValueError(f"文件与配置中的校验值不一致 {target}")
            continue
        temporary = None
        try:
            with urlopen(source["url"], timeout=config["data"]["download_timeout"]) as response:
                with NamedTemporaryFile(dir=raw, delete=False) as output:
                    temporary = Path(output.name)
                    copyfileobj(response, output)
            if sha256(temporary) != source["sha256"]:
                raise ValueError(f"下载内容校验失败 {source['url']}")
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def read_bio(
    path: Path, prefix: str, encoding: str = "utf-8-sig", *, allow_missing_o: bool = False,
) -> list[dict]:
    rows = []
    chars = []
    tags = []

    def finish_sentence() -> None:
        if chars:
            text = "".join(chars)
            try:
                bio_to_entities(text, tags)
            except ValueError as error:
                raise ValueError(f"{path} 第 {len(rows) + 1} 句：{error}") from error
            rows.append({"id": f"{prefix}-{len(rows) + 1:06d}", "text": text, "tags": tags.copy()})
            chars.clear()
            tags.clear()

    with path.open(encoding=encoding) as source:
        for line_number, raw_line in enumerate(source, 1):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                finish_sentence()
                continue
            # A tab delimiter preserves tokens that are themselves spaces.
            columns = line.rsplit("\t", 1) if "\t" in line else line.split()
            if len(columns) != 2 or len(columns[0]) != 1:
                raise ValueError(f"{path}:{line_number} 需要一列字符和一列 BIO 标签")
            chars.append(columns[0])
            tag = columns[1].strip()
            tags.append("O" if not tag and allow_missing_o else tag)
    finish_sentence()
    return rows


def split_training(rows: list[dict], test_texts: set[str], fraction: float, seed: int):
    if not 0 < fraction < 1:
        raise ValueError("validation_fraction 必须介于 0 和 1 之间")
    eligible = [row for row in rows if row["text"] not in test_texts]
    texts = list(dict.fromkeys(row["text"] for row in eligible))
    if len(texts) < 2:
        raise ValueError("排除和测试集重合的句子后，至少需要两种不同训练文本")
    validation_size = min(len(texts) - 1, max(1, round(len(texts) * fraction)))
    validation_texts = set(Random(seed).sample(texts, validation_size))
    train = [row for row in eligible if row["text"] not in validation_texts]
    validation = [row for row in eligible if row["text"] in validation_texts]
    return train, validation, len(rows) - len(eligible)


def sample_test(rows: list[dict], size: int, seed: int) -> list[str]:
    if not rows or size < 1:
        raise ValueError("测试集和抽样大小必须为正")
    positions = sorted(Random(seed).sample(range(len(rows)), min(size, len(rows))))
    return [rows[index]["id"] for index in positions]


def statistics(rows: list[dict]) -> dict:
    counts = Counter(
        entity.label for row in rows for entity in bio_to_entities(row["text"], row["tags"])
    )
    return {
        "sentences": len(rows),
        "characters": sum(len(row["text"]) for row in rows),
        "entities": counts.total(),
        "by_label": {label: counts[label] for label in ENTITY_TYPES},
    }


def prepare_msra(config: dict) -> dict:
    options = config["data"]
    raw = config["paths"]["raw"]
    output = config["paths"]["processed"]
    sources = {}
    rows = {}
    for split in ("train", "test"):
        source = options[split]
        path = raw / source["file"]
        digest = sha256(path)
        if source["sha256"] and digest != source["sha256"]:
            raise ValueError(f"校验失败 {path}")
        allow_missing_o = source.get("allow_missing_o", False)
        sources[split] = {
            "file": path.name, "url": source["url"], "sha256": digest,
            "missing_tag_defaults_to_o": allow_missing_o,
        }
        rows[split] = read_bio(path, split, options["encoding"], allow_missing_o=allow_missing_o)

    train, validation, removed = split_training(
        rows["train"], {row["text"] for row in rows["test"]},
        options["validation_fraction"], config["seed"],
    )
    splits = {"train": train, "validation": validation, "test": rows["test"]}
    summary = {name: statistics(examples) for name, examples in splits.items()}
    for name, examples in splits.items():
        write_jsonl(output / f"{name}.jsonl", examples)
    write_json(output / "statistics.json", summary)
    write_json(output / "manifest.json", {
        "sources": sources,
        "seed": config["seed"],
        "validation_fraction_of_unique_texts": options["validation_fraction"],
        "training_rows_removed_for_exact_test_overlap": removed,
        "split_sha256": {name: sha256(output / f"{name}.jsonl") for name in splits},
        "test_subset_ids": sample_test(rows["test"], options["test_subset_size"], config["seed"]),
    })
    return summary
