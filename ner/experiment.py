from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256 as hash_bytes
from pathlib import Path
import json
import os
import platform
from statistics import mean, median
from threading import local
from time import perf_counter

from .data import sha256
from .dictionary import build_dictionary, vocabulary
from .entities import Entity, bio_to_entities, validate_entity
from .evaluation import analyze_errors, evaluate, score_counts
from .io import read_json, read_jsonl, write_csv, write_json, write_jsonl
from .offsets import OFFSET_PROMPT
from .predict import load_predictor


def comparison_key(rows, manifest):
    return hash_bytes(json.dumps({
        "ids": [row["id"] for row in rows], "split_sha256": manifest["split_sha256"],
    }, sort_keys=True).encode()).hexdigest()


def run_experiment(config: dict, methods: list[str], split: str, *,
                   llm_workers: int = 1, from_full: bool = False) -> None:
    from .plots import plot_experiment

    if llm_workers < 1:
        raise ValueError("LLM 并发数必须为正整数")
    if from_full and split != "subset":
        raise ValueError("--from-full 必须配合 --split subset 使用")
    paths = config["paths"]
    processed = paths["processed"]
    source = "validation" if split == "validation" else "test"
    test = read_jsonl(processed / f"{source}.jsonl")
    manifest = read_json(processed / "manifest.json")
    for method in ("bert", "bilstm_crf", "bert_crf"):
        if from_full or method not in methods:
            continue
        settings = read_json(paths[f"{method}_model"] / "ner_settings.json")
        for name, digest in settings.get("split_sha256", {}).items():
            if manifest["split_sha256"][name] != digest:
                raise ValueError(f"{method} 权重对应的 {name} 划分与本机不一致，请核对数据清单")
    for name in ("train", source):
        if sha256(processed / f"{name}.jsonl") != manifest["split_sha256"][name]:
            raise ValueError(f"{name}.jsonl 与数据切分清单不一致，请重新预处理")
    full_id = comparison_key(test, manifest) if from_full else None
    if split == "subset":
        by_id = {row["id"]: row for row in test}
        test = [by_id[row_id] for row_id in manifest["test_subset_ids"]]
    if not test:
        raise ValueError("评价样本为空")
    comparison_id = comparison_key(test, manifest)
    known = vocabulary(build_dictionary(read_jsonl(processed / "train.jsonl")))
    output = paths["results"] / split
    for method in dict.fromkeys(methods):
        evaluate_method(config, output / method, method, test, known, comparison_id,
                        workers=llm_workers if method == "llm" else 1, full_id=full_id)
    plot_experiment(output, comparison_id)


def infer_row(model, row):
    start = perf_counter()
    predicted = model.predict(row["text"])
    elapsed = perf_counter() - start
    stats = {
        "seconds": elapsed,
        "cache_hit": getattr(model, "last_cache_hit", False),
        "api_requests": getattr(model, "last_requests", 0),
        "cached_chunks": getattr(model, "last_cached_chunks", 0),
        "llm_validation": dict(model.audit) if hasattr(model, "audit") else None,
    }
    if hasattr(model, "raw_chunks"):
        stats["raw_chunks"] = list(model.raw_chunks)
    return predicted, stats


def infer_llm_rows(config, model, rows, workers):
    # Exercise one real sample before dispatching a batch so setup failures stop early.
    results = [None] * len(rows)
    results[0] = infer_row(model, rows[0])
    print(f"llm: 1/{len(rows)} 样本完成，最多 {workers} 个并发", flush=True)
    state = local()

    def predict(row):
        if not hasattr(state, "model"):
            state.model = load_predictor("llm", config)
        return infer_row(state.model, row)

    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        pending = {pool.submit(predict, row): index for index, row in enumerate(rows[1:], 1)}
        for completed, future in enumerate(as_completed(pending), 2):
            index = pending[future]
            try:
                results[index] = future.result()
            except (OSError, RuntimeError, ValueError) as exc:
                raise RuntimeError(f"{rows[index]['id']} 推理失败：{exc}") from exc
            if completed % 25 == 0 or completed == len(rows):
                print(f"llm: {completed}/{len(rows)} 样本完成", flush=True)
    finally:
        pool.shutdown(cancel_futures=True)
    return results


def before_validation_counts(text: str, gold: list[Entity], chunks: list[dict]) -> tuple[int, int, int]:
    """Score raw outputs one by one, before offset repair, deduplication or overlap removal."""
    unmatched = set(gold)
    fp = 0
    for chunk in chunks:
        offset, length = chunk["offset"], chunk["length"]
        window = text[offset:offset + length]
        for item in chunk["entities"]:
            if isinstance(item, dict):
                start = item.get("start")
                # Context is repeated in adjacent windows. Count only the owning core.
                if (type(start) is int and 0 <= start < length
                        and not chunk["start"] <= offset + start < chunk["end"]):
                    continue
                local_entity = Entity(start, item.get("end"), item.get("label"), item.get("text"))
                if validate_entity(window, local_entity):
                    candidate = Entity(offset + start, offset + local_entity.end,
                                       local_entity.label, local_entity.text)
                    if candidate in unmatched:
                        unmatched.remove(candidate)
                        continue
            fp += 1
    return len(gold) - len(unmatched), fp, len(unmatched)


def load_full_predictions(directory: Path, method, rows, full_id):
    source = read_json(directory / "summary.json")
    if source.get("method") != method or source.get("comparison_id") != full_id:
        raise ValueError(f"{method} 完整测试集预测与当前划分不一致")
    records = read_jsonl(directory / "predictions.jsonl")
    by_id = {record["id"]: record for record in records}
    if len(by_id) != len(records) or list(by_id) != source["sample_ids"]:
        raise ValueError(f"{method} 完整测试集预测 ID 缺失、重复或顺序不一致")
    inference = []
    for row in rows:
        record = by_id.get(row["id"])
        if record is None or record["text"] != row["text"]:
            raise ValueError(f"{method} 缺少匹配的完整测试集预测：{row['id']}")
        stats = {key: value for key, value in record.items()
                 if key not in ("id", "text", "gold", "prediction")}
        inference.append(([Entity(**item) for item in record["prediction"]], stats))
    return source, inference


def evaluate_method(config, output: Path, method, rows, known, comparison_id, *,
                    workers=1, full_id=None):
    if full_id is not None:
        source, inference = load_full_predictions(config["paths"]["results"] / "full" / method,
                                                  method, rows, full_id)
        environment = {key: source.get(key) for key in (
            "dictionary_settings", "device", "cpu", "gpu", "platform", "remote_model",
            "llm_output_mode", "llm_protocol", "workers", "network_notes", "load_seconds",
        )}
        environment["derived_from_full"] = full_id
    else:
        start = perf_counter()
        model = load_predictor(method, config)
        load_seconds = perf_counter() - start
        if workers > 1:
            inference = infer_llm_rows(config, model, rows, workers)
        else:
            inference = (infer_row(model, row) for row in rows)
        device = str(getattr(model, "device", "cpu")) if method != "llm" else "remote_api"
        gpu = None
        if device.startswith("cuda"):
            import torch

            gpu = torch.cuda.get_device_name(model.device)
        environment = {
            "dictionary_settings": config["dictionary"] if method == "dictionary" else None,
            "device": device, "gpu": gpu, "platform": platform.platform(),
            "cpu": os.getenv("PROCESSOR_IDENTIFIER") or platform.processor() or platform.machine(),
            "remote_model": config["llm"]["model"] if method == "llm" else None,
            "llm_output_mode": "offsets" if method == "llm" else None,
            "workers": workers,
            "network_notes": config["experiment"]["network_notes"] if method == "llm" else None,
            "load_seconds": load_seconds,
        }
        if method == "llm":
            keys = ("model", "temperature", "max_tokens", "chunk_characters", "context_characters",
                    "json_mode", "thinking", "timeout", "max_attempts", "retry_delay")
            environment["llm_protocol"] = {
                "prompt": OFFSET_PROMPT,
                **{key: config["llm"].get(key) for key in keys},
            }
    examples = []
    predictions = []
    errors = []
    times = []
    uncached = []
    compare_offsets = method == "llm" and environment["llm_output_mode"] == "offsets"
    raw_tp = raw_fp = raw_fn = 0
    for row, (predicted, stats) in zip(rows, inference, strict=True):
        text = row["text"]
        gold = bio_to_entities(text, row["tags"])
        if compare_offsets:
            if not isinstance(stats.get("raw_chunks"), list):
                raise ValueError(f"{row['id']} 缺少原始 LLM 输出，无法进行校验前评价")
            tp, fp, fn = before_validation_counts(text, gold, stats["raw_chunks"])
            raw_tp += tp
            raw_fp += fp
            raw_fn += fn
        elapsed = stats["seconds"]
        times.append(elapsed)
        if not stats["cache_hit"]:
            uncached.append(elapsed)
        predictions.append({
            "id": row["id"], "text": text, "gold": [asdict(entity) for entity in gold],
            "prediction": [asdict(entity) for entity in predicted],
            **stats,
        })
        examples.append((text, gold, predicted))
        errors.extend({"id": row["id"], "text": text, **error} for error in analyze_errors(gold, predicted))
    metrics = evaluate(examples, known)
    metadata = {
        **environment,
        "method": method, "comparison_id": comparison_id,
        "sample_ids": [row["id"] for row in rows],
        "examples": len(rows), "cache_hits": len(times) - len(uncached),
        "api_requests": sum(row["api_requests"] for row in predictions),
        "cached_chunks": sum(row["cached_chunks"] for row in predictions),
        "llm_validation": {
            key: sum((row.get("llm_validation") or {}).get(key, 0) for row in predictions)
            for key in ("invalid", "duplicate", "overlap", "ambiguous", "corrected")
        } if method == "llm" else None,
        "wall_inference_seconds": sum(times),
        "mean_uncached_ms": 1000 * mean(uncached) if uncached else None,
        "median_uncached_ms": 1000 * median(uncached) if uncached else None,
        "uncached_examples_per_second": len(uncached) / sum(uncached) if sum(uncached) else None,
        "errors": dict(Counter(error["type"] for error in errors)),
    }
    if compare_offsets:
        metadata["new_api_requests"] = 0 if full_id is not None else metadata["api_requests"]
        before = score_counts(raw_tp, raw_fp, raw_fn)
        metadata["before_validation"] = before
        write_csv(output / "validation_comparison.csv",
                  ["stage", *before],
                  [{"stage": "before", **before}, {"stage": "after", **metrics["overall"]}])
    elif method == "llm":
        (output / "validation_comparison.csv").unlink(missing_ok=True)
    write_jsonl(output / "predictions.jsonl", predictions)
    write_jsonl(output / "errors.jsonl", errors)
    write_csv(output / "metrics.csv",
              ["group", "tp", "fp", "fn", "support", "precision", "recall", "f1"],
              ({"group": name, **values} for name, values in metrics.items()))
    write_json(output / "summary.json", {"metrics": metrics, **metadata})
    print(f"{method}: {metrics['overall']}", flush=True)
