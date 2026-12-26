from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from threading import Lock
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import dotenv_values

from .config import ROOT
from .entities import Entity
from .offsets import OFFSET_PROMPT, non_overlapping, parse_offsets

_CACHE_LOCK = Lock()
_REQUEST_LOCKS = tuple(Lock() for _ in range(1024))


def api_key(options: dict) -> str:
    name = options["api_key_env"]
    return (os.getenv(name) or dotenv_values(ROOT / ".env").get(name) or "").strip()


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
        with _CACHE_LOCK, closing(sqlite3.connect(cache, timeout=30)) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, result TEXT NOT NULL)")

    def predict(self, text: str) -> list[Entity]:
        self.last_requests = 0
        self.last_cached_chunks = 0
        self.audit = {"invalid": 0, "ambiguous": 0, "duplicate": 0, "overlap": 0, "corrected": 0}
        self.raw_chunks = []
        size = self.options["chunk_characters"]
        context = self.options["context_characters"]
        entities = set()
        for start in range(0, len(text), size):
            end = min(start + size, len(text))
            offset = max(0, start - context)
            chunk = text[offset:end + context]
            self._chunk = {"offset": offset, "start": start, "end": end, "length": len(chunk)}
            predicted = self._predict_chunk(chunk)
            self.raw_chunks.append(self._chunk)
            for entity in predicted:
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
                {"role": "system", "content": OFFSET_PROMPT},
                {"role": "user", "content": json.dumps({"text": text}, ensure_ascii=False)},
            ],
        }
        if self.options["json_mode"]:
            body["response_format"] = {"type": "json_object"}
        if self.endpoint == "https://api.deepseek.com/chat/completions":
            body["thinking"] = {"type": "enabled" if self.options.get("thinking") else "disabled"}
        payload = json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
        key = sha256(self.endpoint.encode("utf-8") + b"\0" + payload).hexdigest()
        # Keep concurrent callers for the same request from all missing the cache.
        with _REQUEST_LOCKS[int(key[:4], 16) % len(_REQUEST_LOCKS)]:
            return self._predict_cached_chunk(text, payload, key)

    def _predict_cached_chunk(self, text: str, payload: bytes, key: str) -> list[Entity]:
        with _CACHE_LOCK, closing(sqlite3.connect(self.cache, timeout=30)) as conn:
            cached = conn.execute("SELECT result FROM responses WHERE key = ?", (key,)).fetchone()
        record = json.loads(cached[0]) if cached else {}
        if not record.get("response"):
            token = api_key(self.options)
            if not token:
                raise ValueError(f"缺少 API Key，请设置环境变量 {self.options['api_key_env']}")
            request = Request(
                self.endpoint, data=payload, method="POST",
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
            )
            record, parsed = self._request(text, request)
            encoded = json.dumps(record, ensure_ascii=False)
            with _CACHE_LOCK, closing(sqlite3.connect(self.cache, timeout=30)) as conn, conn:
                conn.execute("INSERT INTO responses VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET result=excluded.result",
                             (key, encoded))
        else:
            parsed = parse_offsets(text, record["response"])
            self.last_cached_chunks += 1
        rows, result, audit = parsed
        self._chunk.update(entities=rows, model=record.get("model"), usage=record.get("usage", {}))
        for name, count in audit.items():
            self.audit[name] += count
        return result

    def _request(self, text: str, request: Request) -> tuple[dict, tuple]:
        attempts = self.options["max_attempts"]
        for attempt in range(attempts):
            try:
                self.last_requests += 1
                with urlopen(request, timeout=self.options["timeout"]) as response:
                    payload = json.load(response)
                    message = payload["choices"][0]["message"]["content"]
                if not isinstance(message, str):
                    raise ValueError("模型消息没有文本内容")
                record = {"response": message, "model": payload.get("model"), "usage": payload.get("usage") or {}}
                return record, parse_offsets(text, message)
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
