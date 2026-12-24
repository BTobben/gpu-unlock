"""Check the exact server and shared libraries used in the phase 44 run."""
from pathlib import Path
import hashlib
import json
import sys


def inventory(root):
    files = {}
    for folder in ("llama-b13525", "cudart-llama-b13525-bin-ubuntu-cuda-12.8-x64"):
        base = root / folder
        for file in sorted(base.iterdir()):
            if file.name != "llama-server" and ".so" not in file.name:
                continue
            if not file.is_file() or file.resolve().parent != base.resolve():
                raise SystemExit("Ongeldig runtimebestand " + file.name)
            with file.open("rb") as f:
                files[str(file.relative_to(root))] = hashlib.file_digest(f, "sha256").hexdigest()
    return files


if __name__ == "__main__":
    expected = json.loads(Path(__file__).with_suffix(".json").read_bytes())
    if not expected or inventory(Path(sys.argv[1])) != expected:
        raise SystemExit("De server of bibliotheken wijken af van de geteste versie b13525.")
