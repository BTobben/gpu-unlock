import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from flint_placement import CONTEXT, CPU_OVERRIDES, DEPTH, GPU_LAYERS, MODEL_BUFFER_MIB
from verify_flint_placement import PROBES, WRITE_PROMPT_16K, read_run, token_hash, verify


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

    def test_16k_requires_release_placement_and_full_depth(self):
        _, placement, _ = read_run(self.native, fixed=False)
        import hashlib
        digest = hashlib.sha256(json.dumps(placement).encode()).hexdigest()
        release = self.native.parent / "release-8k.json"
        release.write_text(json.dumps([{"placement_sha256": digest}]))
        self.enterContext(patch("verify_flint_placement.REFERENCE_8K", release))
        blocks = copy.deepcopy(self.run["rows"][:-len(PROBES)])
        for size in range(DEPTH, 16384, 512):
            row = copy.deepcopy(blocks[-1])
            row["depth"] = size
            row["timings"]["cache_n"] = size - 512
            blocks.append(row)
        probes = copy.deepcopy(self.run["rows"][-len(PROBES):])
        for row in probes:
            row["depth"] = 16384
            row["timings"]["cache_n"] = 16384 - 512
        probes[0]["prompt_hash"] = WRITE_PROMPT_16K
        full = self.run | {"rows": blocks + probes}
        self.native.write_text(json.dumps(full))
        for path in self.pinned:
            path.write_text(json.dumps(full | {"ngl": GPU_LAYERS, "fixed_placement": True}))
        self.assertEqual(len(verify(self.native, self.pinned, depth=16384)), 4)
        with self.assertRaisesRegex(ValueError, "unexpected test sequence"):
            verify(self.native, self.pinned)
        release.write_text(json.dumps([{"placement_sha256": "wrong"}]))
        with self.assertRaisesRegex(ValueError, "verified 8K release"):
            verify(self.native, self.pinned, depth=16384)

    def test_32k_keeps_topology_and_requires_larger_kv_buffers(self):
        import hashlib
        _, placement, _ = read_run(self.native, fixed=False)
        topology_sha256 = hashlib.sha256(json.dumps(placement[:2]).encode()).hexdigest()
        self.enterContext(patch("verify_flint_placement.WEIGHT_AND_CONTEXT_PLACEMENT_SHA256",
                                topology_sha256))
        blocks = copy.deepcopy(self.run["rows"][:-len(PROBES)])
        for size in range(DEPTH, 32768, 512):
            row = copy.deepcopy(blocks[-1])
            row["depth"] = size
            row["timings"]["cache_n"] = size - 512
            blocks.append(row)
        probes = copy.deepcopy(self.run["rows"][-len(PROBES):])
        for row in probes:
            row["depth"] = 32768
            row["timings"]["cache_n"] = 32768 - 512
        settings = self.run["settings"] + [
            "0.0 I llama_kv_cache: CUDA0 KV buffer size = 910.00 MiB",
            "0.0 I llama_kv_cache: CUDA0 KV buffer size = 52.50 MiB",
        ]
        full = self.run | {"ctx": 33280, "rows": blocks + probes, "settings": settings}
        self.native.write_text(json.dumps(full))
        for path in self.pinned:
            path.write_text(json.dumps(full | {"ngl": GPU_LAYERS, "fixed_placement": True}))
        self.assertEqual(len(verify(self.native, self.pinned, depth=32768)), 4)
        pinned = full | {"ngl": GPU_LAYERS, "fixed_placement": True}
        changed = copy.deepcopy(pinned)
        changed["rows"][6]["text"] = "different"
        self.pinned[-1].write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "prefix build differs"):
            verify(self.native, self.pinned, depth=32768)
        self.pinned[-1].write_text(json.dumps(pinned))
        self.native.write_text(json.dumps(full | {"settings": settings[:-1]}))
        with self.assertRaisesRegex(ValueError, "full-size 32K F16 KV"):
            verify(self.native, self.pinned, depth=32768)
        other = full | {"tensor_buffers": [["blk.22.ffn_up_exps.weight", "CPU"]]}
        self.native.write_text(json.dumps(other))
        with self.assertRaisesRegex(ValueError, "tensor or cache placement"):
            verify(self.native, self.pinned, depth=32768)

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
