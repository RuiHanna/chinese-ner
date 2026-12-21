from .data import sha256
from .dictionary import DictionaryNER, build_dictionary
from .io import read_json, read_jsonl, write_json


def train_dictionary(config: dict) -> dict:
    train = config["paths"]["processed"] / "train.jsonl"
    dictionary = build_dictionary(read_jsonl(train))
    write_json(config["paths"]["dictionary"], {
        "train_sha256": sha256(train), "entries": dictionary,
    })
    return {label: len(words) for label, words in dictionary.items()}


def load_dictionary(config: dict) -> dict:
    source = read_json(config["paths"]["dictionary"])
    train = config["paths"]["processed"] / "train.jsonl"
    if train.is_file() and source["train_sha256"] != sha256(train):
        raise ValueError("词典与当前训练集不匹配，请重新运行 build-dictionary")
    return source["entries"]


def load_predictor(name: str, config: dict):
    if name == "dictionary":
        options = config["dictionary"]
        return DictionaryNER(load_dictionary(config), options["tie_break_order"], options["min_length"])
    if name == "crf":
        from .crf import CRFNER

        paths = config["paths"]
        return CRFNER(paths["crf_model"], paths["processed"] / "train.jsonl")
    if name == "bert":
        from .bert import BertNER

        return BertNER(config["paths"]["bert_model"], config["bert"]["inference_device"])
    if name in ("bilstm_crf", "bert_crf"):
        from .neural_crf import NeuralCRF

        return NeuralCRF.from_checkpoint(
            name, config["paths"][f"{name}_model"], config[name]["inference_device"]
        )
    if name == "llm":
        from .llm import LLMNER

        return LLMNER(config["llm"], config["paths"]["llm_cache"])
    raise ValueError(f"未知识别方法 {name}")
