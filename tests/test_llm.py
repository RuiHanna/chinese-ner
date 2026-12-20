from io import BytesIO
import json
from pathlib import Path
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
        items = [org, org, {**org, "end": 5}, {"text": "北京", "label": "LOC", "start": 0, "end": 2}]
        content = json.dumps({"entities": items})
        response = BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())
        with TemporaryDirectory() as folder, patch.dict("os.environ", {config["api_key_env"]: "mock"}):
            model = LLMNER(config, Path(folder) / "cache.sqlite3")
            with patch("ner.llm.urlopen", return_value=response) as send:
                for _ in range(2):
                    self.assertEqual(model.predict("北京大学"), [Entity(0, 4, "ORG", "北京大学")])
                    self.assertEqual(model.audit, {"invalid": 1, "duplicate": 1, "overlap": 1})
                send.assert_called_once()
                request = send.call_args.args[0]
                self.assertEqual(request.full_url, "https://api.deepseek.com/chat/completions")
                body = json.loads(request.data)
                self.assertEqual(body["thinking"], {"type": "disabled"})
                self.assertEqual(body["response_format"], {"type": "json_object"})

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
