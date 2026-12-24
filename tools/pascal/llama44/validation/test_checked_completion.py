from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from checked_completion import Rejected, complete


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        self.server.captured = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(self.server.code)
        if self.server.code == 302:
            self.send_header("Location", "http://127.0.0.1:1/")
        self.end_headers()
        self.wfile.write(self.server.reply)

    def log_message(self, *_):
        pass


class CheckedCompletionTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.code = 200
        self.server.captured = None
        thread = threading.Thread(target=self.server.serve_forever)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        self.port = self.server.server_address[1]
        self.request = {
            "instruction": "Return the affected service and recovery duration.",
            "facts": {"service": "billing", "minutes": 12, "code": "6714"},
            "input_fields": ["service", "minutes"],
            "output_fields": {"service": "string", "minutes": "integer"},
            "expected": {"minutes": 12},
            "excluded": ["6714"],
        }

    def set_reply(self, content, stop="stop"):
        self.server.reply = json.dumps({"choices": [{
            "finish_reason": stop, "message": {"role": "assistant", "content": content},
        }]}).encode()

    def call(self):
        return complete(port=self.port, model="q4", **self.request)

    def test_strict_success_and_input_projection(self):
        self.set_reply('{"service":"billing","minutes":12}')
        self.assertEqual(self.call(), {"service": "billing", "minutes": 12})
        sent = self.server.captured
        self.assertEqual(json.loads(sent["messages"][1]["content"]), {"service": "billing", "minutes": 12})
        self.assertNotIn("6714", json.dumps(sent))
        self.assertFalse(sent["stream"])
        self.assertEqual(sent["response_format"]["type"], "json_schema")
        self.assertFalse(sent["response_format"]["json_schema"]["schema"]["additionalProperties"])

    def test_reject_incomplete_or_invalid_before_returning(self):
        cases = [
            ('{"service":"billing","minutes":12}', "length"),
            ('{"service":"billing","minutes":12}', "tool_calls"),
            ('{"service":"billing","minutes":12,"minutes":12}', "stop"),
            ('{"service":"billing","minutes":true}', "stop"),
            ('{"service":"billing","minutes":NaN}', "stop"),
            ('{"service":"billing","minutes":13}', "stop"),
            ('{"service":"billing"}', "stop"),
            ('{"service":"billing","minutes":12,"other":0}', "stop"),
            (r'{"service":"\u0036\u0037\u0031\u0034","minutes":12}', "stop"),
            ('{"service":"6-7-1-4","minutes":12}', "stop"),
            ('```json\n{"service":"billing","minutes":12}\n```', "stop"),
        ]
        for body, stop in cases:
            with self.subTest(body=body, stop=stop):
                self.set_reply(body, stop)
                with self.assertRaises(Rejected):
                    self.call()

    def test_reject_excluded_input_before_contacting_server(self):
        self.request["input_fields"].append("code")
        with self.assertRaises(Rejected):
            self.call()
        self.assertIsNone(self.server.captured)

    def test_reject_redirect(self):
        self.server.code = 302
        self.set_reply('{"service":"billing","minutes":12}')
        with self.assertRaisesRegex(Rejected, "HTTP 302"):
            self.call()

    def test_cli_writes_no_output_when_rejected(self):
        self.set_reply('{"service":"billing","minutes":12}', "length")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "request.json"
            path.write_text(json.dumps(self.request))
            result = subprocess.run(
                [sys.executable, Path(__file__).with_name("checked_completion.py"), "--port", str(self.port), path],
                capture_output=True, check=False,
            )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, b"")
        self.assertIn(b"did not stop normally", result.stderr)


if __name__ == "__main__":
    unittest.main()
