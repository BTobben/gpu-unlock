import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from flint_placement import CONTEXT, CPU_OVERRIDES, DEPTH, GPU_LAYERS, MODEL_BUFFER_MIB
from verify_flint_placement import PROBES, token_hash, verify


class FlintPlacementChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        fixture = root / "reference.json"
        fixture.write_text(json.dumps([{"model": "flint", "probes": {"write-a": {
            "prompt_sha256": "fixture-prompt", "stop": "limit",
            "output_tokens_sha256": token_hash([1, 2]),
        }}}]))
        self.enterContext(patch("verify_flint_placement.FIXTURES", fixture))
        self.native = root / "native.json"
        self.pinned = [root / f"pinned-{i}.json" for i in range(3)]

        def row(kind, depth, cache):
            return {
                "kind": kind, "depth": depth,
                "timings": {"prompt_n": depth-cache, "cache_n": cache, "predicted_n": 2,
                            "predicted_per_second": 10},
                "prompt_hash": "fixture-prompt", "tokens": [1, 2], "text": "test", "stop": "limit",
            }

        self.run = {
            "error": None, "key": "flint", "name": "Flint", "ctx": CONTEXT,
            "ngl": "auto", "fixed_placement": False, "cuda_disable_fusion": None,
            "mode_before": 0, "mode_after": 0, "counters": [0, 0, 0],
            "samples": [[0, "test", 66, 610]],
            "settings": ["0.0 I load_tensors: offloaded 50/50 layers to GPU",
                         f"0.0 I load_tensors: CUDA0 model buffer size = {MODEL_BUFFER_MIB} MiB"],
            "tensor_buffers": [["blk.22.ffn_up.weight", "CPU"]],
            "context_layers": [["22", "CUDA0"]],
            "rows": [row("reset" if size == 512 else "prime", size, size-512)
                     for size in range(512, DEPTH, 512)] +
                    [row(kind, DEPTH, DEPTH-512) for kind in PROBES],
        }
        self.native.write_text(json.dumps(self.run))
        for path in self.pinned:
            path.write_text(json.dumps(self.run | {"ngl": GPU_LAYERS, "fixed_placement": True}))

    def test_requires_three_distinct_restarts(self):
        self.assertEqual(len(verify(self.native, self.pinned)), 4)
        with self.assertRaisesRegex(ValueError, "distinct"):
            verify(self.native, [self.pinned[0]] * 3)

    def test_rejects_output_and_tensor_drift(self):
        for changed in ("text", "tensors"):
            candidate = copy.deepcopy(self.run) | {"ngl": GPU_LAYERS, "fixed_placement": True}
            if changed == "text":
                candidate["rows"][-1]["text"] = "different"
            else:
                candidate["tensor_buffers"][0][1] = "CUDA0"
            self.pinned[-1].write_text(json.dumps(candidate))
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "differs from native"):
                verify(self.native, self.pinned)

    def test_override_patterns_cover_only_selected_ffn_layers(self):
        import re
        patterns = [arg.removesuffix("=CPU") for arg in CPU_OVERRIDES.split(",")]
        self.assertEqual(len(patterns), 28)
        self.assertTrue(any(re.search(p,"blk.22.ffn_down_exps.weight") for p in patterns))
        self.assertFalse(any(re.search(p,"blk.22.ffn_up_exps.weight") for p in patterns))
        self.assertTrue(any(re.search(p,"blk.49.ffn_gate_exps.weight") for p in patterns))
        self.assertFalse(any(re.search(p,"blk.21.ffn_up_exps.weight") for p in patterns))
        self.assertFalse(any(re.search(p,"blk.23.attn_q_a.weight") for p in patterns))


if __name__ == "__main__":
    unittest.main()
