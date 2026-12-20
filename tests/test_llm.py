from io import BytesIO
import json
from pathlib import Path
from contextlib import closing
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import URLError

from ner.config import load_config
from ner.entities import Entity
from ner.llm import LLMNER, parse_response


class LLMTests(unittest.TestCase):
    def test_deepseek_json_validation_and_cached_audit(self):
        config = load_config()["llm"] | {"base_url": "https://api.deepseek.com", "model": "deepseek-flash",
                                          "thinking": False, "json_mode": True}
        org = {"text": "北京大学", "label": "ORG", "start": 0, "end": 4}
        items = [org, {**org, "end": 5}, {**org, "text": "清华大学"},
                 {"text": "北京", "label": "LOC", "start": 0, "end": 2}]
        content = json.dumps({"entities": items})
        response = BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())
        with TemporaryDirectory() as folder, patch.dict("os.environ", {config["api_key_env"]: "mock"}):
            model = LLMNER(config, Path(folder) / "cache.sqlite3")
            with patch("ner.llm.urlopen", return_value=response) as send:
                for _ in range(2):
                    self.assertEqual(model.predict("北京大学"), [Entity(0, 4, "ORG", "北京大学")])
                    self.assertEqual(model.audit, {"repaired": 1, "invalid": 1, "duplicate": 1, "overlap": 1})
                send.assert_called_once()
                request = send.call_args.args[0]
                self.assertEqual(request.full_url, "https://api.deepseek.com/chat/completions")
                body = json.loads(request.data)
                self.assertEqual(body["thinking"], {"type": "disabled"})
                self.assertEqual(body["response_format"], {"type": "json_object"})

    def test_demo_offset_repair_refreshes_legacy_cache_once(self):
        text = "姚明从上海来到北京大学，与师生交流。随后，他前往清华大学参加座谈会。"
        wrong = {"text": "清华大学", "label": "ORG", "start": 23, "end": 27}
        content = json.dumps({"entities": [wrong]})
        response = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        config = load_config()["llm"] | {"base_url": "http://localhost/v1", "model": "mock"}
        with TemporaryDirectory() as directory, patch.dict("os.environ", {config["api_key_env"]: "mock"}):
            cache = Path(directory) / "test.sqlite3"
            with patch("ner.llm.urlopen", side_effect=[BytesIO(response), BytesIO(response)]) as send:
                model = LLMNER(config, cache)
                expected = [Entity(24, 28, "ORG", "清华大学")]
                self.assertEqual(model.predict(text), expected)
                with closing(sqlite3.connect(cache)) as conn, conn:
                    # Emulate the cache format used before raw API responses were kept.
                    conn.execute("UPDATE responses SET result = ?", (
                        json.dumps({"entities": [], "audit": {"invalid": 1, "overlap": 0, "duplicate": 0}}),
                    ))
                self.assertEqual(model.predict(text), expected)
                self.assertEqual(model.audit["repaired"], 1)
                self.assertFalse(model.last_cache_hit)
                self.assertEqual(model.predict(text), expected)
                self.assertEqual(model.audit["repaired"], 1)
                self.assertTrue(model.last_cache_hit)
                self.assertEqual(send.call_count, 2)

    def test_chunk_repair_checks_entire_original_text(self):
        chunk = "去清华大学"
        row = {"text": "清华大学", "label": "ORG", "start": 0, "end": 4}
        payload = json.dumps({"entities": [row]})
        self.assertEqual(parse_response(chunk, payload, source="从北京去清华大学", offset=3),
                         [Entity(1, 5, "ORG", "清华大学")])
        self.assertEqual(parse_response(chunk, payload, source="清华大学代表去清华大学", offset=6), [])
        self.assertEqual(parse_response("去颐和园", payload, source="在清华大学去颐和园", offset=5), [])

    def test_chunk_context_and_absolute_offsets(self):
        options = load_config()["llm"] | {
            "base_url": "http://localhost/v1", "model": "mock",
            "chunk_characters": 4, "context_characters": 2,
        }
        with TemporaryDirectory() as directory:
            model = LLMNER(options, Path(directory) / "test.sqlite3")
            with patch.object(model, "_predict_chunk", side_effect=[
                [Entity(3, 5, "LOC", "北京")],
                [Entity(1, 3, "LOC", "北京"), Entity(4, 6, "LOC", "上海")],
            ]) as chunk:
                entities = model.predict("我想去北京和上海")
            self.assertEqual([call.args[0] for call in chunk.call_args_list], ["我想去北京和", "去北京和上海"])
            self.assertEqual(entities, [Entity(3, 5, "LOC", "北京"), Entity(6, 8, "LOC", "上海")])

    def test_invalid_positions_types_and_duplicates(self):
        row = {"text": "北京", "label": "LOC", "start": 1, "end": 3}
        result = parse_response("在北京北京", json.dumps({"entities": [
            row, row, {**row, "label": "MISC"}, {**row, "start": True},
            {**row, "end": 2}, {**row, "start": 3, "end": 5}, None,
        ]}))
        self.assertEqual(result, [Entity(1, 3, "LOC", "北京"), Entity(3, 5, "LOC", "北京")])
        with self.assertRaises(ValueError):
            parse_response("在北京", '{"results": []}')

    def test_retry_and_reopen_cache_without_request(self):
        config = load_config()["llm"] | {"base_url": "http://localhost/v1", "model": "local-mock", "retry_delay": 0}
        content = '{"entities":[{"text":"北京","label":"LOC","start":0,"end":2}]}'
        response = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        with TemporaryDirectory() as directory, patch.dict("os.environ", {"NER_API_KEY": "dummy"}):
            cache = Path(directory) / "cache.sqlite3"
            with patch("ner.llm.urlopen", side_effect=[URLError("mock timeout"), BytesIO(response)]) as urlopen:
                predictor = LLMNER(config, cache)
                self.assertEqual(predictor.predict("北京"), [Entity(0, 2, "LOC", "北京")])
                self.assertFalse(predictor.last_cache_hit)
                self.assertEqual(urlopen.call_count, 2)
            with patch("ner.llm.urlopen") as urlopen:
                resumed = LLMNER(config, cache)
                self.assertEqual(resumed.predict("北京"), [Entity(0, 2, "LOC", "北京")])
                self.assertTrue(resumed.last_cache_hit)
                urlopen.assert_not_called()
