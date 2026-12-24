"""Compare checked chat on stock and p44 using the measured launcher."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from unittest.mock import patch

from checked_completion import Rejected, complete, parse_json


def exercise(phase, profile):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_urlsafe(27)
    with tempfile.NamedTemporaryFile(mode="w") as keyfile:
        keyfile.write(key + "\n")
        keyfile.flush()
        env = dict(os.environ, PASCAL_DIR=os.environ["R"], PASCAL_PORT=str(port),
                   PASCAL_KEY_FILE=keyfile.name)
        server = subprocess.Popen(["bash", phase / "serve.sh", "q4", profile],
                                  env=env, stdout=sys.stderr)

        def stop(*args):
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(8)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
            if args:
                raise SystemExit(1)

        signal.signal(signal.SIGTERM, stop)
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            url = f"http://127.0.0.1:{port}/health"
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError("launcher exited during startup")
                try:
                    with opener.open(url, timeout=1) as response:
                        if json.load(response)["status"] == "ok":
                            break
                except OSError:
                    pass
                time.sleep(0.25)
            else:
                raise RuntimeError("server did not become ready")

            request = dict(
                port=port, model="q4", api_key=key,
                instruction="Copy service and minutes from the incident as a JSON object.",
                facts={"service": "billing", "minutes": 12, "code": "6714"},
                input_fields=["service", "minutes"],
                output_fields={"service": "string", "minutes": "integer"},
                expected={"service": "billing", "minutes": 12}, excluded=["6714"],
            )
            with patch("checked_completion.parse_json", wraps=parse_json) as parse:
                answer = complete(**request)
                raw = parse.call_args.args[0]
                response_hash = hashlib.sha256(raw.encode()).hexdigest()
            denied = {}
            for case, override in (
                ("one_token", {"max_tokens": 1}),
                ("wrong_fact", {"expected": {"minutes": 99}}),
                ("sensitive_input", {"input_fields": ["service", "minutes", "code"]}),
                ("wrong_key", {"api_key": "wrong-test-key"}),
            ):
                try:
                    complete(**(request | override))
                except Rejected as exc:
                    denied[case] = str(exc)
                else:
                    raise RuntimeError(f"unchecked response in {case}")
            return {"answer": answer, "raw_response_sha256": response_hash, "rejections": denied}
        finally:
            stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["stock", "p44"])
    args = parser.parse_args()
    phase = Path(os.environ["CHECK_PHASE_DIR"])
    if args.profile:
        print(json.dumps(exercise(phase, args.profile)))
        return
    sys.path.insert(0, str(phase / "src"))
    from measure import run

    result = Path(os.environ["O"])
    for directory in ("driver", "checks"):
        (result / directory).mkdir(exist_ok=True, parents=True)
    records = {}
    for profile in ("stock", "p44"):
        tag = "checked-client-" + profile
        target = result / "checks" / (tag + ".json")
        run(tag, "cuda", [sys.executable, __file__, "--profile", profile], target,
            cfg={"CHECK_PHASE_DIR": str(phase)}, limit=65, minfree=6000)
        records[profile] = json.loads(target.read_text())
    if records["stock"] != records["p44"]:
        raise RuntimeError("phase 44 differs from stock checked-chat result")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
