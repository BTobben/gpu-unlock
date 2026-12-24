import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cache_regression import placement_hash, verify_cache


class CacheRegressionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        fixture = Path(temp.name) / "fixture.json"
        expected = {
            "prompt_sha256": "prompt",
            "output_tokens_sha256": hashlib.sha256(json.dumps([1, 2]).encode()).hexdigest(),
            "stop": "limit",
            "output_tokens": 2,
        }
        fixture.write_text(json.dumps([{"model": "flint", "probes": {"write-b": expected}}]))
        self.enterContext(patch("cache_regression.FIXTURES", fixture))
        self.settings = [
            "0.01.000.000 I load_tensors: offloaded 50/50 layers to GPU",
            "0.01.000.000 I load_tensors: CUDA0 model buffer size = 5466.19 MiB",
        ]
        self.enterContext(patch("cache_regression.REFERENCE_PLACEMENT",
                                {"flint": placement_hash(self.settings)}))


        def row(kind, depth, cache, tokens=None):
            return {
                "kind": kind, "depth": depth,
                "timings": {"cache_n": cache, "prompt_n": depth - cache, "predicted_n": 2},
                "prompt_hash": "prompt", "stop": "limit", "text": "a", "tokens": tokens or [],
            }

        steps = [row("reset" if size == 512 else "prime", size, size - 512)
                 for size in range(512, 8192, 512)]
        self.rows = steps + [row("write-a", 8192, 7680, [1, 2]), row("json-schema", 8192, 9)]
        self.rows += copy.deepcopy(steps) + [row("write-b", 8192, 7680, [1, 2])]
        self.first = len(steps)

    def test_exact_repeat_passes(self):
        verify_cache("flint", self.rows, self.settings)

    def test_output_mismatch_fails(self):
        self.rows[-1]["tokens"][1] = 3
        with self.assertRaisesRegex(ValueError, "differs from token 2"):
            verify_cache("flint", self.rows, self.settings)

    def test_matching_but_changed_token_ids_fail(self):
        self.rows[self.first]["tokens"][1] = self.rows[-1]["tokens"][1] = 3
        with self.assertRaisesRegex(ValueError, "stock reference"):
            verify_cache("flint", self.rows, self.settings)

    def test_changed_placement_is_reported_without_hiding_different_tokens(self):
        changed = [line.replace("5466.19", "5535.56") for line in self.settings]
        self.rows[self.first]["tokens"][1] = self.rows[-1]["tokens"][1] = 3
        verdict = verify_cache("flint", self.rows, changed)
        self.assertTrue(verdict["repeat_matches"])
        self.assertFalse(verdict["placement_matches_release"])
        self.assertFalse(verdict["tokens_match_release"])

    def test_changed_prompt_or_cache_fails(self):
        self.rows[-1]["prompt_hash"] = "different"
        with self.assertRaisesRegex(ValueError, "frozen fixture"):
            verify_cache("flint", self.rows, self.settings)
        self.rows[-1]["prompt_hash"] = "prompt"
        self.rows[0]["timings"] |= {"cache_n": 1, "prompt_n": 511}
        with self.assertRaisesRegex(ValueError, "cached prefix"):
            verify_cache("flint", self.rows, self.settings)

    def test_missing_trial_fails(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            verify_cache("flint", self.rows[:-1], self.settings)


if __name__ == "__main__":
    unittest.main()
