from datetime import timedelta
from functools import partial
import math
import os
import platform
import subprocess
import sys
from time import monotonic

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

from .bert import CharacterEncoder, IGNORE_INDEX, LABEL_IDS, select_device
from .config import ROOT
from .data import sha256
from .entities import BIO_LABELS, bio_to_entities
from .evaluation import evaluate
from .io import read_json, read_jsonl, write_csv, write_json


def make_windows(encoder, rows):
    return [
        window for index, row in enumerate(rows)
        for window in encoder.windows(row["text"], index, row["tags"])
    ]


def loss_sum(logits, labels):
    return F.cross_entropy(
        logits.flatten(0, 1), labels.flatten(), ignore_index=IGNORE_INDEX, reduction="sum"
    )


def format_progress(epoch, epochs, completed, total, loss=None, eta_seconds=None):
    width = 16
    filled = completed * width // total
    bar = "#" * filled + "-" * (width - filled)
    loss_text = "--" if loss is None else f"{loss:.4f}"
    eta = "--" if eta_seconds is None else str(timedelta(seconds=math.ceil(eta_seconds)))
    return f"Epoch {epoch}/{epochs} [{bar}] {completed}/{total} batches | loss {loss_text} | ETA {eta}"


@torch.inference_mode()
def validate(model, loader, rows, device, amp, batch_loss):
    model.eval()
    tags = [[] for _ in rows]
    total_loss = 0.0
    total_chars = 0
    for items, batch in loader:
        total_chars += int((batch["labels"] != IGNORE_INDEX).sum())
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            loss, predictions = batch_loss(items, batch, decode=True)
        total_loss += float(loss)
        for item, ids in zip(items, predictions, strict=True):
            tags[item.row].extend(BIO_LABELS[index] for index in ids)
    scores = evaluate(
        (row["text"], bio_to_entities(row["text"], row["tags"]),
         bio_to_entities(row["text"], prediction, strict=False))
        for row, prediction in zip(rows, tags, strict=True)
    )
    return total_loss / total_chars, scores["overall"]


def train_bert(config: dict) -> None:
    train_neural(config, "bert")


def bert_batch_loss(model, device, windows, batch, *, decode=False):
    batch.to(device)
    labels = batch.pop("labels")
    logits = model(**batch).logits
    predictions = None
    if decode:
        predictions = [ids[window.owned_start:window.owned_end]
                       for window, ids in zip(windows, logits.argmax(-1).tolist(), strict=True)]
    return loss_sum(logits, labels), predictions


def train_neural(config: dict, method: str) -> None:
    from .plots import plot_training

    options = config[method]
    for key in ("max_epochs", "train_batch_size", "eval_batch_size", "gradient_accumulation"):
        if options[key] < 1:
            raise ValueError(f"{key} 必须为正整数")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    set_seed(config["seed"])
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = select_device(options["train_device"])
    amp = options["fp16"] and device.type == "cuda"
    paths = config["paths"]
    data = paths["processed"]
    output = paths[f"{method}_model"]
    history_path = paths[f"{method}_history"]
    if output.exists() or history_path.exists():
        raise FileExistsError(f"已有 {method} 训练产物，请在配置中为本次运行设置新的输出路径")
    files = {name: data / f"{name}.jsonl" for name in ("train", "validation")}
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(f"缺少 {path}，请复制预处理数据或运行 prepare")
    split_hashes = {name: sha256(path) for name, path in files.items()}
    manifest = data / "manifest.json"
    if manifest.is_file():
        expected = read_json(manifest)["split_sha256"]
        if any(expected.get(name) != digest for name, digest in split_hashes.items()):
            raise ValueError("训练或验证数据与 manifest.json 不一致，请重新复制数据")
    train_rows = read_jsonl(files["train"])
    validation_rows = read_jsonl(files["validation"])
    if not train_rows or not validation_rows:
        raise ValueError("训练集和验证集须包含数据")
    if method == "bert":
        tokenizer = AutoTokenizer.from_pretrained(options["pretrained"], use_fast=True)
        encoder = CharacterEncoder(tokenizer, options["max_length"], options["context_characters"])
        model = AutoModelForTokenClassification.from_pretrained(
            options["pretrained"], id2label=dict(enumerate(BIO_LABELS)), label2id=LABEL_IDS,
        ).to(device)
        training = make_windows(encoder, train_rows)
        validation = make_windows(encoder, validation_rows)

        def collate(windows):
            return windows, encoder.batch(windows)

        def save(directory, options, metadata):
            model.save_pretrained(directory)
            tokenizer.save_pretrained(directory)
            write_json(directory / "labels.json", LABEL_IDS)
            write_json(directory / "ner_settings.json", {
                "max_length": options["max_length"],
                "context_characters": options["context_characters"],
                "eval_batch_size": options["eval_batch_size"],
                **metadata,
            })

        batch_loss = partial(bert_batch_loss, model, device)
    else:
        from .neural_crf import NeuralCRF

        tagger = NeuralCRF.for_training(method, options, train_rows, device)
        model = tagger.model
        training = tagger.examples(train_rows)
        validation = tagger.examples(validation_rows)
        collate, batch_loss, save = tagger.collate, tagger.batch_loss, tagger.save

    train_loader = DataLoader(
        training, batch_size=options["train_batch_size"],
        shuffle=True, collate_fn=collate, generator=torch.Generator().manual_seed(config["seed"]),
    )
    valid_loader = DataLoader(
        validation, batch_size=options["eval_batch_size"], collate_fn=collate,
    )
    parameters = model.parameters()
    if method == "bert_crf":
        parameters = [
            {"params": model.backbone.parameters()},
            {"params": list(model.classifier.parameters()) + list(model.crf.parameters()),
             "lr": options["head_learning_rate"]},
        ]
    optimizer = torch.optim.AdamW(parameters, lr=options["learning_rate"],
                                  weight_decay=options["weight_decay"])
    accumulation = options["gradient_accumulation"]
    epochs = options["max_epochs"]
    batches = len(train_loader)
    updates = math.ceil(batches / accumulation) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, round(updates * options["warmup_fraction"]), updates,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history = []
    best = -1.0
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
        commit = git.stdout.strip() or None
    except FileNotFoundError:
        commit = None
    write_json(history_path.with_name("run.json"), {
        "method": method, "seed": config["seed"], "settings": options, "device": str(device), "fp16_active": amp,
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "pytorch": str(torch.__version__), "cuda_build": torch.version.cuda,
        "git_commit": commit,
        "train_sha256": split_hashes["train"],
        "validation_sha256": split_hashes["validation"],
    })
    interactive = sys.stderr.isatty() and os.getenv("TERM") != "dumb"
    report_interval = 1.0 if interactive else 10.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_chars = 0
        update_chars = 0
        optimizer.zero_grad(set_to_none=True)
        epoch_start = monotonic()
        next_report = epoch_start
        print(format_progress(epoch, epochs, 0, batches), file=sys.stderr, flush=True)
        for step, (items, batch) in enumerate(train_loader, 1):
            chars = int((batch["labels"] != IGNORE_INDEX).sum())
            total_chars += chars
            update_chars += chars
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss, _ = batch_loss(items, batch)
            scaler.scale(loss).backward()
            total_loss += float(loss.detach())
            if step % accumulation == 0 or step == batches:
                scaler.unscale_(optimizer)
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(update_chars)
                torch.nn.utils.clip_grad_norm_(model.parameters(), options["max_grad_norm"])
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                update_chars = 0

            now = monotonic()
            if now >= next_report or step == batches:
                eta = (now - epoch_start) * (batches - step) / step
                line = format_progress(epoch, epochs, step, batches, total_loss / total_chars, eta)
                if interactive:
                    print("\r\033[K" + line, end="\n" if step == batches else "",
                          file=sys.stderr, flush=True)
                else:
                    print(line, file=sys.stderr, flush=True)
                next_report = now + report_interval

        print(f"Epoch {epoch}/{epochs} 验证中…", flush=True)
        val_loss, scores = validate(model, valid_loader, validation_rows, device, amp, batch_loss)
        record = {
            "epoch": epoch, "train_loss": total_loss / total_chars, "validation_loss": val_loss,
            "precision": scores["precision"], "recall": scores["recall"], "f1": scores["f1"],
        }
        if scores["f1"] > best:
            best = scores["f1"]
            save(output, options, {
                "best_epoch": epoch,
                "split_sha256": split_hashes,
            })
        history.append(record)
        write_csv(history_path, list(record), history)
        plot_training(history, history_path.with_name("training.png"))
        print(record, flush=True)
