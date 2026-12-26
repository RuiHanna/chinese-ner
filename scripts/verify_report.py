"""Recompute the report's paired comparisons offline from local per-sample files.

Run from the project root with: python -m scripts.verify_report
"""
from collections import Counter

from ner.config import load_config
from ner.entities import Entity, bio_to_entities, validate_entity
from ner.evaluation import score_counts
from ner.experiment import comparison_key
from ner.io import read_json, read_jsonl, write_json

METHODS = ("dictionary", "crf", "bilstm_crf", "bert", "bert_crf", "llm")


def raw_matches(text, gold, chunks):
    """Use the model's own coordinates. A gold span can only contribute one TP."""
    matched = set()
    count = 0
    for chunk in chunks:
        offset, length = chunk["offset"], chunk["length"]
        for item in chunk["entities"]:
            row = item if isinstance(item, dict) else {}
            start = row.get("start")
            if type(start) is int and 0 <= start < length:
                if not chunk["start"] <= offset + start < chunk["end"]:
                    continue
                local = Entity(start, row.get("end"), row.get("label"), row.get("text"))
                if validate_entity(text[offset:offset + length], local):
                    entity = Entity(offset + start, offset + local.end, local.label, local.text)
                    if entity in gold:
                        matched.add(entity)
            count += 1
    return matched, count


def review(paths):
    data = paths["processed"]
    manifest = read_json(data / "manifest.json")
    full = read_jsonl(data / "test.jsonl")
    index = {row["id"]: row for row in full}
    sample = [index[key] for key in manifest["test_subset_ids"]]
    dense = max(sample, key=lambda row: sum(t.startswith("B-") for t in row["tags"]))
    report = {"dense_sample": dense["id"], "remaining_subset": {}, "dense_only": {}}
    bert_hits = set()
    llm_full = {}
    for split, rows in (("full", full), ("subset", sample)):
        key = comparison_key(rows, manifest)
        raw_tp = raw_total = added = removed = 0
        usage = Counter()
        for method in METHODS:
            directory = paths["results"] / split / method
            meta = read_json(directory / "summary.json")
            records = read_jsonl(directory / "predictions.jsonl")
            if key != meta["comparison_id"] or meta["sample_ids"] != [r["id"] for r in rows]:
                raise ValueError(f"{split}/{method} 的样本或数据版本有误")
            counts = Counter()
            hits = set()
            for row, record in zip(rows, records, strict=True):
                text = row["text"]
                if row["id"] != record["id"] or text != record["text"]:
                    raise ValueError(f"{split}/{method} 预测顺序不一致")
                gold = set(bio_to_entities(text, row["tags"]))
                pred = {Entity(**e) for e in record["prediction"]}
                matched = gold & pred
                items = Counter(tp=len(matched), fp=len(pred - gold), fn=len(gold - pred))
                counts.update(items)
                if split == "subset" and row["id"] == dense["id"]:
                    report["dense_only"][method] = score_counts(**items)
                if split == "full" and method in ("bert", "bert_crf"):
                    hits.update((row["id"], e) for e in matched)
                if method != "llm":
                    continue
                if split == "full":
                    llm_full[row["id"]] = record
                elif record != llm_full[row["id"]]:
                    raise ValueError("固定子集和全量的 DeepSeek 响应不一致")
                before, n = raw_matches(text, gold, record["raw_chunks"])
                raw_total += n
                raw_tp += len(before)
                added += len(matched - before)
                removed += len(before - matched)
                if split == "full" and not record["cached_chunks"]:
                    for chunk in record["raw_chunks"]:
                        usage.update({k: v for k, v in chunk["usage"].items() if type(v) is int})
            if score_counts(**counts) != meta["metrics"]["overall"]:
                raise ValueError(f"{method} 实体计数与主表不符")
            if split == "subset":
                excluded = report["dense_only"][method]
                rest = {k: counts[k] - excluded[k] for k in counts}
                report["remaining_subset"][method] = score_counts(**rest)
            elif method == "bert":
                bert_hits = hits
            elif method == "bert_crf":
                report["paired_bert"] = {"both": len(hits & bert_hits), "bert_only": len(bert_hits - hits),
                                         "bert_crf_only": len(hits - bert_hits),
                                         "neither": counts["tp"] + counts["fn"] - len(hits | bert_hits)}
            if method == "llm":
                before = score_counts(raw_tp, raw_total - raw_tp, counts["tp"] + counts["fn"] - raw_tp)
                if before != meta["before_validation"]:
                    raise ValueError(f"{split} 校验前指标不符")
                report[split] = {"before": before, "after": score_counts(**counts),
                                 "added_matches": added, "lost_matches": removed}
                if split == "full":
                    report["usage_for_uncached_texts"] = dict(usage)
    return report


if __name__ == "__main__":
    paths = load_config()["paths"]
    destination = paths["results"] / "report_checks.json"
    write_json(destination, review(paths))
    print(f"全量和固定子集核对通过，汇总已保存到 {destination}")
