import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .config import ROOT, load_config
from .data import download_msra, prepare_msra
from .predict import load_predictor, train_dictionary

METHODS = ("dictionary", "bert", "llm")


def main() -> None:
    parser = argparse.ArgumentParser(description="中文命名实体识别课程设计")
    parser.add_argument("--config", type=Path, default=ROOT / "config.toml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="下载 MSRA BIO 文件并校验")
    commands.add_parser("prepare", help="生成统一 JSONL 数据与划分统计")
    commands.add_parser("build-dictionary", help="仅从训练集构建实体词典")
    train = commands.add_parser("train-bert", help="训练 BERT，保存验证集 F1 最佳权重")
    train.add_argument("--device", choices=("cpu", "cuda", "auto"), help="覆盖配置中的训练设备")
    predict = commands.add_parser("predict", help="对单段文本执行推理")
    predict.add_argument("--method", choices=METHODS, required=True)
    predict.add_argument("--text", required=True)
    evaluate = commands.add_parser("evaluate", help="评价指定方法并保存指标、案例和图表")
    evaluate.add_argument("--methods", choices=METHODS, nargs="+", required=True)
    evaluate.add_argument("--split", choices=("validation", "full", "subset"), required=True)
    evaluate.add_argument("--llm-workers", type=int, default=1, help="大语言模型评估的并发数")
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
            case "train-bert":
                from .train import train_bert

                if args.device:
                    config["bert"]["train_device"] = args.device
                train_bert(config)
            case "predict":
                model = load_predictor(args.method, config)
                print(json.dumps([asdict(entity) for entity in model.predict(args.text)], ensure_ascii=False))
            case "evaluate":
                from .experiment import run_experiment

                run_experiment(config, args.methods, args.split, llm_workers=args.llm_workers)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"运行失败：{error}\n")


if __name__ == "__main__":
    main()
