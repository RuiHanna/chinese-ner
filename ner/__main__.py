import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .config import ROOT, load_config
from .data import download_msra, prepare_msra
from .predict import load_predictor, train_dictionary

METHODS = ("dictionary", "crf", "bilstm_crf", "bert", "bert_crf", "llm")
TRAIN_COMMANDS = {
    "train-bert": ("bert", "BERT"),
    "train-bilstm-crf": ("bilstm_crf", "BiLSTM-CRF"),
    "train-bert-crf": ("bert_crf", "BERT-CRF"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="中文命名实体识别课程设计")
    parser.add_argument("--config", type=Path, default=ROOT / "config.toml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="下载 MSRA BIO 文件并校验")
    commands.add_parser("prepare", help="生成统一 JSONL 数据与划分统计")
    commands.add_parser("build-dictionary", help="仅从训练集构建实体词典")
    commands.add_parser("train-crf", help="在 CPU 上用训练集训练线性链 CRF")
    for command, (_, name) in TRAIN_COMMANDS.items():
        train = commands.add_parser(command, help=f"训练 {name}，保存验证集 F1 最佳权重")
        train.add_argument("--device", choices=("cpu", "cuda", "auto"), help="覆盖配置中的训练设备")
    predict = commands.add_parser("predict", help="对单段文本执行推理")
    predict.add_argument("--method", choices=METHODS, required=True)
    predict.add_argument("--text", required=True)
    predict.add_argument("--show-validation", action="store_true", help="输出 LLM 原始窗口和校验后实体")
    evaluate = commands.add_parser("evaluate", help="评价指定方法并保存指标、案例和图表")
    evaluate.add_argument("--methods", choices=METHODS, nargs="+", required=True)
    evaluate.add_argument("--split", choices=("validation", "full", "subset"), required=True)
    evaluate.add_argument("--llm-workers", type=int, default=1, help="大语言模型评估的并发数")
    evaluate.add_argument("--from-full", action="store_true",
                          help="仅用于 subset，从同一数据划分的 full 预测中离线提取，不加载模型或调用 API")
    args = parser.parse_args()
    config = load_config(args.config)

    try:
        match args.command:
            case "download":
                download_msra(config)
                print(config["paths"]["raw"])
            case "prepare":
                print(json.dumps(prepare_msra(config), ensure_ascii=False, indent=2))
            case "build-dictionary":
                print(train_dictionary(config))
            case "train-crf":
                from .crf import train_crf

                train_crf(config)
            case command if command in TRAIN_COMMANDS:
                from .train import train_neural

                method, _ = TRAIN_COMMANDS[command]
                if args.device:
                    config[method]["train_device"] = args.device
                train_neural(config, method)
            case "predict":
                if args.show_validation and args.method != "llm":
                    raise ValueError("--show-validation 只适用于 llm")
                model = load_predictor(args.method, config)
                entities = [asdict(entity) for entity in model.predict(args.text)]
                result = {"raw_chunks": model.raw_chunks, "entities": entities, "audit": model.audit} if args.show_validation else entities
                print(json.dumps(result, ensure_ascii=False))
            case "evaluate":
                from .experiment import run_experiment

                run_experiment(config, args.methods, args.split, llm_workers=args.llm_workers,
                               from_full=args.from_full)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"运行失败：{error}\n")


if __name__ == "__main__":
    main()
