import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_json(path: Path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_text(path: Path, chunks) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as output:
            temporary = Path(output.name)
            output.writelines(chunks)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    write_text(path, [json.dumps(value, ensure_ascii=False, indent=2), "\n"])


def write_jsonl(path: Path, records) -> None:
    write_text(path, (json.dumps(row, ensure_ascii=False) + "\n" for row in records))


def write_csv(path: Path, fieldnames: list[str], rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames)
        writer.writeheader()
        writer.writerows(rows)
