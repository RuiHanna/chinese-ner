from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch
from urllib.error import URLError

from ner.config import load_config
from ner.entities import Entity
from ner.llm import LLMNER, OFFSET_PROMPT
from dataclasses import asdict


class LLMTests(unittest.TestCase):
    def test_concurrent_calls_share_a_cached_response(self):
        config = load_config()["llm"] | {"base_url": "http://localhost/v1", "model": "mock"}
        text = "北京"
        content = '{"entities":[{"text":"北京","label":"LOC"}]}'
        response = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        workers = 8
        barrier = Barrier(workers, timeout=10)
        with TemporaryDirectory() as directory, patch.dict("os.environ", {config["api_key_env"]: "mock"}):
            cache = Path(directory) / "test.sqlite3"

            def run(_):
                model = LLMNER(config, cache)
                barrier.wait()
                return model.predict(text)

            with patch("ner.llm.urlopen", return_value=BytesIO(response)) as send:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    results = list(executor.map(run, range(workers)))
                self.assertEqual(results, [[Entity(0, 2, "LOC", "北京")]] * workers)
                send.assert_called_once()

    def test_program_locates_both_occurrences_in_repeated_demo(self):
        text = "姚明从上海来到北京大学，与师生交流。随后，他前往清华大学参加座谈会，第二天又回到上海。"
        expected = [
            Entity(0, 2, "PER", "姚明"), Entity(3, 5, "LOC", "上海"),
            Entity(7, 11, "ORG", "北京大学"), Entity(24, 28, "ORG", "清华大学"),
            Entity(40, 42, "LOC", "上海"),
        ]
        rows = [asdict(entity) for entity in expected]
        response = json.dumps({"choices": [{"message": {"content": json.dumps({"entities": rows})}}]}).encode()
        config = load_config()["llm"] | {
            "base_url": "http://localhost/v1", "model": "mock",
        }
        with TemporaryDirectory() as directory, patch.dict("os.environ", {config["api_key_env"]: "mock"}):
            cache = Path(directory) / "test.sqlite3"
            with patch("ner.llm.urlopen", return_value=BytesIO(response)) as send:
                model = LLMNER(config, cache)
                self.assertEqual(model.predict(text), expected)
                self.assertEqual(model.audit["ambiguous"], 0)
                request = json.loads(send.call_args.args[0].data)
                self.assertEqual(request["messages"][0]["content"], OFFSET_PROMPT)
                self.assertEqual(model.predict(text), expected)
                self.assertTrue(model.last_cache_hit)
                send.assert_called_once()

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
                    self.assertEqual(model.audit, {"invalid": 1, "ambiguous": 0, "duplicate": 1, "overlap": 1, "corrected": 1})
                    self.assertEqual(model.raw_chunks[0]["entities"], items)
                send.assert_called_once()
                request = send.call_args.args[0]
                self.assertEqual(request.full_url, "https://api.deepseek.com/chat/completions")
                body = json.loads(request.data)
                self.assertEqual(body["messages"][0]["content"], OFFSET_PROMPT)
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
