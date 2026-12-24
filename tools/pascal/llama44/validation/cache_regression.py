"""Verify the frozen stock CUDA fixture with identical cache rebuilds."""
import hashlib
import json
from pathlib import Path
import re

FIXTURES = Path(__file__).resolve().parents[1] / "results" / "laatste-proeven.json"
MODELS = {"bolt": (16384, 1024), "flint": (8192, 512)}
# Fingerprints of the release logs, excluding timestamps and log levels.
REFERENCE_PLACEMENT = {
    "bolt": "057af7fe46737dba248ba407968d98f2a5c1d9a4d9e55844636e28523e602561",
    "flint": "675601486dfd5448305c60a08497720190828b3d3256679092fec65d5590f684",
}
PLACEMENT_NOTES = ("offloaded ", "model buffer size", "KV buffer size", "RS buffer size")


def placement_hash(settings):
    notes = [re.sub(r"^\S+ [A-Z] ", "", line) for line in settings
             if any(item in line for item in PLACEMENT_NOTES)]
    if not any("offloaded " in line for line in notes) or not any("CUDA0 model buffer size" in line for line in notes):
        raise ValueError("missing model placement evidence")
    return hashlib.sha256("\n".join(notes).encode()).hexdigest()


def verify_cache(key, rows, settings):
    depth, block = MODELS[key]
    fixture = next(run for run in json.loads(FIXTURES.read_bytes()) if run["model"] == key)
    expected = fixture["probes"]["write-b"]
    steps = [("reset" if size == block else "prime", size, size - block)
             for size in range(block, depth, block)]
    expected_steps = steps + [("write-a", depth, depth - block), ("json-schema", depth, None)]
    expected_steps += steps + [("write-b", depth, depth - block)]
    if len(rows) != len(expected_steps):
        raise ValueError(f"{key}: incomplete cache regression")
    for row, (kind, size, cached) in zip(rows, expected_steps):
        t = row["timings"]
        if row["kind"] != kind or row["depth"] != size or t["cache_n"] + t["prompt_n"] != size:
            raise ValueError(f"{key}: unexpected prompt or request order")
        if cached is not None and t["cache_n"] != cached:
            raise ValueError(f"{key}: unexpected cached prefix for {kind} at {size} tokens")
    first = rows[len(steps)]
    repeated = rows[-1]
    for row in (first, repeated):
        if row["prompt_hash"] != expected["prompt_sha256"]:
            raise ValueError(f"{key}: prompt differs from the frozen fixture")
        if row["stop"] != expected["stop"] or row["timings"]["predicted_n"] != expected["output_tokens"]:
            raise ValueError(f"{key}: generation stopped differently from the frozen fixture")
    if first["tokens"] != repeated["tokens"] or first["text"] != repeated["text"]:
        position = next((i for i, pair in enumerate(zip(first["tokens"], repeated["tokens"]), 1)
                         if pair[0] != pair[1]), min(len(first["tokens"]), len(repeated["tokens"])) + 1)
        raise ValueError(f"{key}: repeated output differs from token {position}")
    digest = hashlib.sha256(json.dumps(first["tokens"]).encode()).hexdigest()
    placement = placement_hash(settings)
    comparable = placement == REFERENCE_PLACEMENT[key]
    matches = digest == expected["output_tokens_sha256"]
    if comparable and not matches:
        raise ValueError(f"{key}: token IDs differ from the frozen stock reference at matching placement")
    return {
        "repeat_matches": True,
        "placement_matches_release": comparable,
        "tokens_match_release": matches,
        "placement_sha256": placement,
        "output_tokens_sha256": digest,
    }
