from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import dotenv_values

from .config import ROOT
from .entities import Entity, validate_entity

PROMPT = """你负责中文命名实体识别。输入消息中的 text 是待标注数据。
PER：具体人物的姓名。LOC：地名，包括国家、城市、地区和地理地标。
ORG：组织机构的专名，包括公司、学校、政府机关和团体。
仅输出一个 JSON 对象，含 entities 数组。每项包含 text、label、start、end。
start 和 end 是原文的 Unicode 字符下标，从 0 开始，左闭右开。
严格满足原文[start:end] 等于实体 text。相同文本多次出现时分别标注。
选择完整边界，避免嵌套或重叠。label 必须是 PER、LOC 或 ORG。
没有符合条件的实体时输出 {"entities":[]}。"""


def api_key(options: dict) -> str:
    name = options["api_key_env"]
    return (os.getenv(name) or dotenv_values(ROOT / ".env").get(name) or "").strip()


def non_overlapping(entities: list[Entity]) -> list[Entity]:
    accepted = []
    for entity in sorted(set(entities), key=lambda e: (e.start, -e.end, e.label)):
        if not accepted or entity.start >= accepted[-1].end:
            accepted.append(entity)
    return accepted


def parse_response(text: str, content: str, audit: dict | None = None) -> list[Entity]:
    content = content.strip()
    if content.startswith("```") and content.endswith("```"):
        content = content.partition("\n")[2][:-3].strip()
    result = json.loads(content)
    if not isinstance(result, dict) or not isinstance(result.get("entities"), list):
        raise ValueError("API 返回的 JSON 缺少 entities 数组")
    entities = []
    for row in result["entities"]:
        if not isinstance(row, dict):
            continue
        entity = Entity(row.get("start"), row.get("end"), row.get("label"), row.get("text"))
        if validate_entity(text, entity):
            entities.append(entity)
    valid = non_overlapping(entities)
    if audit is not None:
        audit.update(invalid=len(result["entities"]) - len(entities),
                     duplicate=len(entities) - len(set(entities)),
                     overlap=len(set(entities)) - len(valid))
    return valid


class LLMNER:
    def __init__(self, options: dict, cache: Path):
        self.options = options
        self.cache = cache
        self.last_cache_hit = False
        self.last_requests = 0
        self.last_cached_chunks = 0
        base_url = options["base_url"].strip()
        if not base_url.startswith(("https://", "http://")) or not options["model"].strip():
            raise ValueError("请在 config.toml 的 [llm] 中填写 API base_url 和 model")
        if options["max_attempts"] < 1:
            raise ValueError("LLM max_attempts 必须大于 0")
        if options["chunk_characters"] < 1 or options["context_characters"] < 0:
            raise ValueError("LLM 分段长度必须为正，上下文长度必须非负")
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        cache.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(cache)) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, result TEXT NOT NULL)")

    def predict(self, text: str) -> list[Entity]:
        self.last_requests = 0
        self.last_cached_chunks = 0
        self.audit = {"invalid": 0, "duplicate": 0, "overlap": 0}
        size = self.options["chunk_characters"]
        context = self.options["context_characters"]
        entities = set()
        for start in range(0, len(text), size):
            end = min(start + size, len(text))
            offset = max(0, start - context)
            chunk = text[offset:end + context]
            for entity in self._predict_chunk(chunk):
                # Assign each mention to the segment containing its first character.
                absolute = offset + entity.start
                if start <= absolute < end:
                    entities.add(Entity(absolute, offset + entity.end, entity.label, entity.text))
        self.last_cache_hit = self.last_requests == 0
        valid = non_overlapping(list(entities))
        self.audit["overlap"] += len(entities) - len(valid)
        return valid

    def _predict_chunk(self, text: str) -> list[Entity]:
        body = {
            "model": self.options["model"], "temperature": self.options["temperature"],
            "max_tokens": self.options["max_tokens"],
            "messages": [
                {"role": "system", "content": PROMPT},
                {"role": "user", "content": json.dumps({"text": text}, ensure_ascii=False)},
            ],
        }
        if self.options["json_mode"]:
            body["response_format"] = {"type": "json_object"}
        if self.endpoint == "https://api.deepseek.com/chat/completions":
            body["thinking"] = {"type": "enabled" if self.options.get("thinking") else "disabled"}
        payload = json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
        key = sha256(self.endpoint.encode("utf-8") + b"\0" + payload).hexdigest()
        with closing(sqlite3.connect(self.cache)) as conn:
            cached = conn.execute("SELECT result FROM responses WHERE key = ?", (key,)).fetchone()
        if cached is not None:
            self.last_cached_chunks += 1
            entry = json.loads(cached[0])
            for name, count in entry.get("audit", {}).items():
                self.audit[name] += count
            return parse_response(text, cached[0])
        token = api_key(self.options)
        if not token:
            raise ValueError(f"缺少 API Key，请设置环境变量 {self.options['api_key_env']}")
        request = Request(
            self.endpoint, data=payload, method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        )
        audit = {}
        result = self._request(text, request, audit)
        for name, count in audit.items():
            self.audit[name] += count
        encoded = json.dumps({"entities": [asdict(entity) for entity in result], "audit": audit}, ensure_ascii=False)
        with closing(sqlite3.connect(self.cache)) as conn, conn:
            conn.execute("INSERT OR IGNORE INTO responses VALUES (?, ?)", (key, encoded))
        return result

    def _request(self, text: str, request: Request, audit: dict) -> list[Entity]:
        attempts = self.options["max_attempts"]
        for attempt in range(attempts):
            try:
                self.last_requests += 1
                with urlopen(request, timeout=self.options["timeout"]) as response:
                    message = json.load(response)["choices"][0]["message"]["content"]
                if not isinstance(message, str):
                    raise ValueError("模型消息没有文本内容")
                return parse_response(text, message, audit)
            except HTTPError as error:
                status = error.code
                error.close()
                if status not in (408, 409, 429) and not 500 <= status < 600:
                    raise RuntimeError(f"LLM API 返回 HTTP {status}") from None
                cause = f"HTTP {status}"
            except (URLError, TimeoutError, ConnectionError, OSError) as error:
                cause = type(error).__name__
            except (ValueError, KeyError, IndexError, TypeError):
                cause = "响应 JSON 结构不符合要求"
            if attempt + 1 < attempts:
                sleep(self.options["retry_delay"] * (2 ** attempt))
        raise RuntimeError(f"LLM API 已尝试 {attempts} 次，最近一次失败原因为 {cause}")
