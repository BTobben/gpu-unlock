"""Require a fresh native baseline and three equivalent Flint starts."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from cache_regression import FIXTURES
from flint_placement import (DEPTH, DEPTHS, GPU_LAYERS, MODEL_BUFFER_MIB,
                             WEIGHT_AND_CONTEXT_PLACEMENT_SHA256, context_for_depth)

PROBES = ("write-a", "write-en", "lookup")
REFERENCE_8K = FIXTURES.with_name("flint-placement.json")
WRITE_PROMPT_16K = "9352a93e371ae8e096ddea0fb75e1b7fd1027d548e5b2f805d41700a307ad71f"


def token_hash(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def read_run(path, fixed, depth=DEPTH):
    run = json.loads(path.read_bytes())
    if (run["error"] is not None or run["key"] != "flint" or run["fixed_placement"] is not fixed
            or run["ctx"] != context_for_depth(depth) or run["cuda_disable_fusion"] is not None):
        raise ValueError(f"{path.name}: incomplete or unexpected Flint configuration")
    if run["ngl"] != (GPU_LAYERS if fixed else "auto"):
        raise ValueError(f"{path.name}: unexpected layer setting")
    if run["mode_before"] != run["mode_after"] or run["counters"][1] != 0:
        raise ValueError(f"{path.name}: GPU mode changed or hardware throttled")
    if not run["samples"] or any(row[2] >= 81 or row[3] < 170 for row in run["samples"]):
        raise ValueError(f"{path.name}: unsafe or missing GPU telemetry")
    sizes = re.findall(r"CUDA0 model buffer size =\s*(\d+\.\d+) MiB", "\n".join(run["settings"]))
    if not sizes or sizes[-1] != MODEL_BUFFER_MIB:
        raise ValueError(f"{path.name}: GPU model buffer differs from the release placement")
    tensors = sorted(tuple(item) for item in run["tensor_buffers"])
    layers = sorted(tuple(item) for item in run["context_layers"])
    if not tensors or not layers:
        raise ValueError(f"{path.name}: missing placement evidence")
    load_offsets = [i for i, line in enumerate(run["settings"]) if "offloaded 50/50 layers" in line]
    if not load_offsets:
        raise ValueError(f"{path.name}: missing final model load")
    buffers = sorted(re.sub(r"^\S+ [A-Z] ", "", line)
                     for line in run["settings"][load_offsets[-1]:]
                     if any(kind in line for kind in ("model buffer size", "KV buffer size", "RS buffer size")))
    block = 512
    workload = [("reset" if size == block else "prime", size) for size in range(block, depth, block)]
    workload += [(probe, depth) for probe in PROBES]
    if [(row["kind"], row["depth"]) for row in run["rows"]] != workload:
        raise ValueError(f"{path.name}: unexpected test sequence")
    rows = {r["kind"]: r for r in run["rows"] if r["kind"] in PROBES}
    for row in run["rows"][:depth//block-1]:
        t = row["timings"]
        if t["cache_n"] != row["depth"] - block or t["prompt_n"] != block:
            raise ValueError(f"{path.name}: unexpected cache rebuild")
    first = rows["write-a"]
    if depth == DEPTH:
        fixture = next(record for record in json.loads(FIXTURES.read_bytes()) if record["model"] == "flint")
        original = fixture["probes"]["write-a"]
        if (first["prompt_hash"] != original["prompt_sha256"] or first["stop"] != original["stop"]
                or token_hash(first["tokens"]) != original["output_tokens_sha256"]):
            raise ValueError(f"{path.name}: writing differs from the archived native reference")
    elif depth == 16384:
        if first["prompt_hash"] != WRITE_PROMPT_16K:
            raise ValueError(f"{path.name}: 16K writing prompt differs from the archived prompt")
        release = json.loads(REFERENCE_8K.read_bytes())
        fingerprint = hashlib.sha256(json.dumps((tensors, layers, buffers)).encode()).hexdigest()
        if not release or {entry["placement_sha256"] for entry in release} != {fingerprint}:
            raise ValueError(f"{path.name}: placement differs from the verified 8K release")
    else:
        topology = hashlib.sha256(json.dumps((tensors, layers)).encode()).hexdigest()
        if topology != WEIGHT_AND_CONTEXT_PLACEMENT_SHA256:
            raise ValueError(f"{path.name}: tensor or cache placement differs from the verified release")
        kv = sorted(re.findall(
            r"CUDA0 KV buffer size =\s*(\d+\.\d+) MiB", "\n".join(buffers)))
        if kv != ["52.50", "910.00"]:
            raise ValueError(f"{path.name}: the expected full-size 32K F16 KV buffers were not found")
    return run, (tensors, layers, buffers), rows


def verify(native, pinned, depth=DEPTH):
    if depth not in DEPTHS:
        raise ValueError(f"unsupported Flint input depth: {depth}")
    if len(pinned) != 3 or len({p.resolve() for p in (native, *pinned)}) != 4:
        raise ValueError("one native reference and three distinct pinned runs are required")
    base, reference_placement, reference_rows = read_run(native, fixed=False, depth=depth)
    report = []
    for path in (native, *pinned):
        run, placement, rows = read_run(path, fixed=path != native, depth=depth)
        if placement != reference_placement:
            raise ValueError(f"{path.name}: effective tensor or context-layer placement differs from native")
        if run["name"] != base["name"]:
            raise ValueError(f"{path.name}: model differs from native")
        if depth == 32768:
            # These one-token requests build the prefix and also exercise
            # generation immediately before the final test prompts.
            for reference, current in zip(base["rows"][:-len(PROBES)], run["rows"][:-len(PROBES)]):
                if any(reference[field] != current[field] for field in ("prompt_hash", "text", "tokens", "stop")):
                    raise ValueError(f"{path.name}: prefix build differs at {current['depth']} tokens")
        for key in PROBES:
            reference, current = reference_rows[key], rows[key]
            if any(reference[field] != current[field] for field in ("prompt_hash", "text", "tokens", "stop")):
                raise ValueError(f"{path.name}: {key} output or prompt differs from native")
            if any(reference["timings"][field] != current["timings"][field]
                   for field in ("prompt_n", "cache_n", "predicted_n")):
                raise ValueError(f"{path.name}: {key} used a different token or cache path")
        report.append({
            "trial": path.stem,
            **({"input_tokens": depth} if depth != DEPTH else {}),
            **({"server_context": run["ctx"], "gpu_kv_mib": [52.50, 910.00],
                "compared_prefix_requests": len(run["rows"]) - len(PROBES)} if depth == 32768 else {}),
            "model_buffer_mib": MODEL_BUFFER_MIB,
            "placement_sha256": hashlib.sha256(json.dumps(placement).encode()).hexdigest(),
            "native_fit_target_mib": None if run["fixed_placement"] else run.get("margin"),
            "overridden_tensors": len(placement[0]),
            "context_layer_entries": len(placement[1]),
            "peak_c": max(row[2] for row in run["samples"]),
            "minimum_free_mib": min(row[3] for row in run["samples"]),
            "probes": {
                key: {"prompt_sha256": rows[key]["prompt_hash"],
                      "output_tokens_sha256": token_hash(rows[key]["tokens"]), "stop": rows[key]["stop"],
                      "n": rows[key]["timings"]["predicted_n"],
                      "decode_tokens_per_s": rows[key]["timings"]["predicted_per_second"]}
                for key in PROBES
            },
        })
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=DEPTHS, default=DEPTH)
    parser.add_argument("native", type=Path)
    parser.add_argument("pinned", nargs=3, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.native, args.pinned, depth=args.depth), indent=2))
