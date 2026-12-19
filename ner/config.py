from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path | str = ROOT / "config.toml") -> dict:
    with Path(path).open("rb") as source:
        config = tomllib.load(source)
    config["paths"] = {
        name: ROOT / relative for name, relative in config["paths"].items()
    }
    return config
