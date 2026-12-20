from collections import Counter
from dataclasses import asdict
from hashlib import sha256 as hash_bytes
from pathlib import Path
import json
import os
import platform
from statistics import mean, median
from time import perf_counter

from .data import sha256
from .dictionary import build_dictionary, vocabulary
from .entities import bio_to_entities
from .evaluation import analyze_errors, evaluate
from .io import read_json, read_jsonl, write_csv, write_json, write_jsonl
from .predict import load_predictor


def run_experiment(config: dict, methods: list[str], split: str) -> None:
    from .plots import plot_experiment

    paths = config["paths"]
    processed = paths["processed"]
    source = "validation" if split == "validation" else "test"
    test = read_jsonl(processed / f"{source}.jsonl")
    manifest = read_json(processed / "manifest.json")
    if "bert" in methods:
        settings = read_json(paths["bert_model"] / "ner_settings.json")
        for name, digest in settings.get("split_sha256", {}).items():
            if manifest["split_sha256"][name] != digest:
                raise ValueError(f"BERT 权重对应的 {name} 划分与本机不一致，请核对数据清单")
    for name in ("train", source):
        if sha256(processed / f"{name}.jsonl") != manifest["split_sha256"][name]:
            raise ValueError(f"{name}.jsonl 与数据切分清单不一致，请重新预处理")
    if split == "subset":
        by_id = {row["id"]: row for row in test}
        test = [by_id[row_id] for row_id in manifest["test_subset_ids"]]
    if not test:
        raise ValueError("评价样本为空")
    ids = [row["id"] for row in test]
    comparison_id = hash_bytes(json.dumps({
        "ids": ids, "split_sha256": manifest["split_sha256"],
    }, sort_keys=True).encode()).hexdigest()
    known = vocabulary(build_dictionary(read_jsonl(processed / "train.jsonl")))
    output = paths["results"] / split
    for method in dict.fromkeys(methods):
        evaluate_method(config, output / method, method, test, known, comparison_id)
    plot_experiment(output, comparison_id)


def evaluate_method(config, output: Path, method, rows, known, comparison_id):
    start = perf_counter()
    model = load_predictor(method, config)
    load_seconds = perf_counter() - start
    examples = []
    predictions = []
    errors = []
    times = []
    uncached = []
    for row in rows:
        text = row["text"]
        gold = bio_to_entities(text, row["tags"])
        start = perf_counter()
        predicted = model.predict(text)
        elapsed = perf_counter() - start
        hit = getattr(model, "last_cache_hit", False)
        times.append(elapsed)
        if not hit:
            uncached.append(elapsed)
        predictions.append({
            "id": row["id"], "text": text, "gold": [asdict(entity) for entity in gold],
            "prediction": [asdict(entity) for entity in predicted],
            "seconds": elapsed, "cache_hit": hit,
            "api_requests": getattr(model, "last_requests", 0),
            "cached_chunks": getattr(model, "last_cached_chunks", 0),
            "llm_validation": getattr(model, "audit", None),
        })
        examples.append((text, gold, predicted))
        errors.extend({"id": row["id"], "text": text, **error} for error in analyze_errors(gold, predicted))
    metrics = evaluate(examples, known)
    device = str(getattr(model, "device", "cpu")) if method != "llm" else "remote_api"
    cpu = os.getenv("PROCESSOR_IDENTIFIER") or platform.processor() or platform.machine()
    gpu = None
    if device.startswith("cuda"):
        import torch

        gpu = torch.cuda.get_device_name(model.device)
    metadata = {
        "method": method, "comparison_id": comparison_id,
        "dictionary_settings": config["dictionary"] if method == "dictionary" else None,
        "sample_ids": [row["id"] for row in rows],
        "device": device, "cpu": cpu, "gpu": gpu, "platform": platform.platform(),
        "remote_model": config["llm"]["model"] if method == "llm" else None,
        "llm_output_mode": getattr(model, "output_mode", None),
        "network_notes": config["experiment"]["network_notes"] if method == "llm" else None,
        "examples": len(rows), "cache_hits": len(times) - len(uncached),
        "api_requests": sum(row["api_requests"] for row in predictions),
        "cached_chunks": sum(row["cached_chunks"] for row in predictions),
        "llm_validation": {
            key: sum(row["llm_validation"].get(key, 0) for row in predictions)
            for key in ("repaired", "invalid", "duplicate", "overlap", "ambiguous")
        } if method == "llm" else None,
        "load_seconds": load_seconds, "wall_inference_seconds": sum(times),
        "mean_uncached_ms": 1000 * mean(uncached) if uncached else None,
        "median_uncached_ms": 1000 * median(uncached) if uncached else None,
        "uncached_examples_per_second": len(uncached) / sum(uncached) if sum(uncached) else None,
        "errors": dict(Counter(error["type"] for error in errors)),
    }
    write_jsonl(output / "predictions.jsonl", predictions)
    write_jsonl(output / "errors.jsonl", errors)
    write_csv(output / "metrics.csv",
              ["group", "tp", "fp", "fn", "support", "precision", "recall", "f1"],
              ({"group": name, **values} for name, values in metrics.items()))
    write_json(output / "summary.json", {"metrics": metrics, **metadata})
    print(f"{method}: {metrics['overall']}", flush=True)
