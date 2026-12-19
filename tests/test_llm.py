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
