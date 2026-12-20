"""Offline tests for the HTTP and JSONL transports. No listening sockets."""

import base64
import io
import json
import socket
import struct
import sys
import threading
import unittest
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from scripts.server import ChatAPI, RequestHandler, Worker, WorkerUnavailable


CHAT = "/v1/chat/completions"
DECISION = "/v1/systemone"
MODEL = "minicpm-v-4.7-1b-q4"


def png(width=1, height=1):
    def chunk(kind, data=b""):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"\0\0")) + chunk(b"IEND")


# One 1x1 grayscale JPEG with a zero DC coefficient and no AC coefficients.
JPEG = (b"\xff\xd8\xff\xdb\x00\x43\x00" + b"\x01" * 64
        + bytes.fromhex("ffc0000b080001000101011100 ffc40026 0001") + b"\0" * 16
        + bytes.fromhex("1001") + b"\0" * 16 + bytes.fromhex("ffda0008010100003f003fffd9"))


def inline(media, data):
    return {"type": "image_url", "image_url": {
        "url": f"data:image/{media};base64," + base64.b64encode(data).decode(),
    }}


def cortex_schema(field="object", limit=40):
    return {"type": "json_schema", "json_schema": {"name": "inventory", "strict": True, "schema": {
        "type": "object", "properties": {field: {"type": "string", "maxLength": limit}},
        "required": [field], "additionalProperties": False,
    }}}


def chat(content="What do you see?", **options):
    return {"model": MODEL, "messages": [{"role": "user", "content": content}]} | options


def answer(content="A box.", reason="stop", prompt=55, completion=7):
    return {"content": content, "finish_reason": reason, "prompt_tokens": prompt, "completion_tokens": completion}


class ProbeWorker:
    available = True
    decision = False

    def __init__(self, respond):
        self.respond = respond
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        return self.respond(request)


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.worker = ProbeWorker(lambda _: answer())
        self.api = ChatAPI(MODEL, 4096, self.worker)

    def post(self, payload, path=CHAT):
        return self.api.handle("POST", path, json.dumps(payload).encode())

    def test_text_history_usage_and_length(self):
        self.worker.respond = lambda _: answer("unfinished", "length", 29, 11)
        reply = self.post(chat(messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What is red?"},
            {"role": "assistant", "content": "A tomato."},
            {"role": "user", "content": "Et en français ?"},
        ], stream=False, n=1, max_completion_tokens=11))
        status, payload = reply
        self.assertEqual(status, 200)
        self.assertEqual(payload["model"], MODEL)
        self.assertEqual(payload["choices"], [{
            "index": 0, "message": {"role": "assistant", "content": "unfinished"}, "finish_reason": "length",
        }])
        self.assertEqual(payload["usage"], {"prompt_tokens": 29, "completion_tokens": 11, "total_tokens": 40})
        self.assertEqual(self.worker.requests, [{"messages": [
            {"role": "system", "content": [{"text": "Be brief."}]},
            {"role": "user", "content": [{"text": "What is red?"}]},
            {"role": "assistant", "content": [{"text": "A tomato."}]},
            {"role": "user", "content": [{"text": "Et en français ?"}]},
        ], "max_tokens": 11}])

    def test_cortex_order_mixed_images_and_schema(self):
        files = []
        schema_format = cortex_schema()
        before = png()

        def respond(request):
            parts = request["messages"][0]["content"]
            self.assertEqual(len(parts), 5)
            self.assertEqual(parts[::2], [{"text": "Before:"}, {"text": "After:"}, {"text": "Name it."}])
            for part, expected, suffix in zip(parts[1::2], (before, JPEG), (".png", ".jpg"), strict=True):
                path = Path(part["image"])
                files.append(path)
                self.assertTrue(path.is_absolute())
                self.assertEqual(path.read_bytes(), expected)
                self.assertEqual(path.suffix, suffix)
            self.assertEqual(request, {"messages": [{"role": "user", "content": parts}], "max_tokens": 64,
                                       "schema": schema_format["json_schema"]["schema"]})
            return answer('{"object":"box"}')

        self.worker.respond = respond
        status, payload = self.post(chat([
            {"type": "text", "text": "Before:"}, inline("png", before),
            {"type": "text", "text": "After:"}, inline("jpeg", JPEG),
            {"type": "text", "text": "Name it."},
        ], max_tokens=64, temperature=0, cache_prompt=False, response_format=schema_format))
        self.assertEqual(status, 200)
        self.assertEqual(payload["choices"][0]["finish_reason"], "stop")
        self.assertEqual(payload["choices"][0]["message"]["content"], '{"object":"box"}')
        self.assertEqual(len(files), 2)
        for path in files:
            self.assertFalse(path.parent.exists())

    def test_invalid_completions_do_not_reach_worker(self):
        for options, status, text in (
            ({"model": "other"}, 404, "model"),
            ({"temperature": False}, 400, "temperature"),
            ({"temperature": 0.1}, 400, "temperature"),
            ({"cache_prompt": 1}, 400, "cache_prompt"),
            ({"max_tokens": True}, 400, "reply limit"),
            ({"max_tokens": 4097}, 400, "reply limit"),
            ({"max_tokens": 10, "max_completion_tokens": 10}, 400, "only one"),
            ({"stream": True}, 400, "Streaming"),
            ({"n": 2}, 400, "n only"),
            ({"top_p": 1}, 400, "top_p"),
            ({"messages": [{"role": "assistant", "content": "hello"}]}, 400, "final message"),
            ({"messages": [{"role": "user", "content": "\udfff"}]}, 400, "Unicode"),
            ({"messages": [{"role": "user", "content": []}]}, 400, "nonempty"),
        ):
            with self.subTest(options=options):
                actual, payload = self.post(chat(**options))
                self.assertEqual(actual, status)
                self.assertIn(text, payload["error"]["message"])
        self.assertEqual(self.worker.requests, [])

    def test_reject_external_invalid_and_oversized_images(self):
        for part, status in (
            ({"url": "file:///tmp/image.png"}, 400),
            ({"url": "https://example.com/image.png"}, 400),
            ({"url": "data:image/png;base64,@@@"}, 400),
            (inline("png", JPEG)["image_url"], 400),
            (inline("jpeg", b"\xff\xd8\xff\xc0\x00\x04\x00\xff\xd9")["image_url"], 400),
            (inline("png", png(8193))["image_url"], 413),
            (inline("png", png(4097, 4096))["image_url"], 413),
            (inline("png", png())["image_url"] | {"detail": "high"}, 400),
        ):
            with self.subTest(part=part):
                self.assertEqual(self.post(chat([{"type": "image_url", "image_url": part}]))[0], status)
        self.assertEqual(self.post(chat([inline("png", png())] * 9))[0], 413)
        self.assertEqual(self.worker.requests, [])

    def test_reject_schema_refs_and_wrong_types(self):
        for key, value in (("$ref", "file:///tmp/schema.json"), ("additionalProperties", 0),
                           ("required", ["object", "other"])):
            with self.subTest(key=key):
                fmt = cortex_schema()
                fmt["json_schema"]["schema"][key] = value
                self.assertEqual(self.post(chat(response_format=fmt))[0], 400)
        self.assertEqual(self.post(chat(response_format=cortex_schema("object", 40.0)))[0], 400)
        self.assertEqual(self.post(chat(response_format=cortex_schema("scene", 40)))[0], 400)
        self.assertEqual(self.worker.requests, [])

    def test_schema_stop_must_validate_but_length_can_be_partial(self):
        fmt = cortex_schema("scene", 96)
        for raw in ('{"scene":"x","scene":"y"}', '{"scene":42}', '{"scene":"' + 'x' * 97 + '"}'):
            with self.subTest(raw=raw):
                self.worker.respond = lambda _, raw=raw: answer(raw)
                self.assertEqual(self.post(chat(response_format=fmt))[0], 503)
        self.worker.respond = lambda _: answer('{"scene":"', 'length')
        self.assertEqual(self.post(chat(response_format=fmt))[0], 200)

    def test_worker_rejection_cleans_images_and_scrubs_private_path(self):
        private = []

        def reject(request):
            path = Path(request["messages"][0]["content"][0]["image"])
            private.append(path)
            return {"error": f"Cannot decode {path}"}

        self.worker.respond = reject
        status, payload = self.post(chat([inline("png", png())]))
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"]["message"], "Cannot decode <image>/0.png")
        self.assertFalse(private[0].parent.exists())

    def test_invalid_json_and_unavailable_worker(self):
        for data in (b"{", b'{"temperature":NaN}', b'{"model":"wrong","model":"right"}', b'"\xff"'):
            with self.subTest(data=data):
                self.assertEqual(self.api.handle("POST", CHAT, data)[0], 400)
        self.assertEqual(self.api.handle("GET", "/health"), (200, {"status": "ok"}))
        self.assertEqual(self.api.handle("GET", "/v1/models")[1]["data"][0]["id"], MODEL)
        self.worker.available = False
        self.assertEqual(self.api.handle("GET", "/health")[0], 503)
        self.assertEqual(self.post(chat())[0], 503)
        self.assertEqual(self.worker.requests, [])

    def test_decision_body_and_native_usage(self):
        path = Path(__file__).resolve().parents[1] / "benchmarks/inputs/inputs.jsonl"
        request = json.loads(path.read_text().splitlines()[1])
        native = {"answers": {"refund": {"answer": False}, "team": {"answer": "technical"}},
                  "usage": {"input_tokens": 36, "output_tokens": 0}}
        self.assertEqual(self.post(request, DECISION)[0], 404)
        for model in ("omni", "omni2", "d1", "d12", "lev"):
            with self.subTest(model=model):
                self.worker = ProbeWorker(lambda _: native)
                self.worker.decision = True
                self.api = ChatAPI(model, 4096, self.worker)
                self.assertEqual(self.post(request | {"model": model}, DECISION), (200, native))
                self.assertEqual(self.post(request | {"model": "other"}, DECISION)[0], 404)
                self.assertEqual(self.post(request | {"media": ["file:///tmp/example"]}, DECISION)[0], 400)
                self.assertEqual(self.post(request | {"state": False}, DECISION)[0], 400)
                self.assertEqual(self.post(chat(model=model))[0], 404)
                self.assertEqual(self.worker.requests, [request])
                self.worker.respond = lambda _: {"error": "Invalid question type."}
                status, payload = self.post(request, DECISION)
                self.assertEqual(status, 400)
                self.assertEqual(payload["error"]["message"], "Invalid question type.")
        data = b'{"state":{"value":1e999},"questions":{}}'
        status, result = self.api.handle("POST", DECISION, data)
        self.assertEqual(status, 400)
        self.assertIn("JSON", result["error"]["message"])
        self.assertEqual(self.worker.requests[-1], request)

    def test_structured_state_passes_text_but_not_embedded_media(self):
        self.worker.decision = True
        self.worker.respond = lambda _: {"answers": {}, "usage": {"input_tokens": 4, "output_tokens": 0}}
        messages = [{"role": "user", "content": [{"type": "text", "text": "The app stops."}]}]
        for state in (messages, {"messages": messages, "screen": "Status"}, {"screen": "Status"}):
            with self.subTest(state=state):
                payload = {"state": state, "questions": {"health": {"type": "noul"}}}
                self.assertEqual(self.post(payload, DECISION)[0], 200)
                self.assertEqual(self.worker.requests[-1], payload)
        for media in ("image_url", "input_audio", "video_url"):
            with self.subTest(media=media):
                parts = [{"type": media, media: {"url": "file:///tmp/decision"}}]
                messages = [{"role": "user", "content": parts}]
                for state in (messages, {"messages": messages}):
                    self.assertEqual(self.post({"state": state, "questions": {}}, DECISION)[0], 400)
        self.assertEqual(len(self.worker.requests), 3)


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.worker = ProbeWorker(lambda _: answer())
        self.server = SimpleNamespace(api=ChatAPI(MODEL, 4096, self.worker))

    def request(self, raw, *, socket_pair=False):
        if socket_pair:
            client, peer = socket.socketpair()
            with client, peer, client.makefile("rb") as response:
                client.settimeout(1)
                client.sendall(raw)
                client.shutdown(socket.SHUT_WR)
                RequestHandler(peer, ("127.0.0.1", 10), self.server)
                peer.shutdown(socket.SHUT_WR)
                response_bytes = response.read()
        else:
            response = io.BytesIO()

            class BufferHandler(RequestHandler):
                def setup(self):
                    self.rfile = io.BytesIO(raw)
                    self.wfile = response

                def finish(self):
                    pass

            BufferHandler(None, ("127.0.0.1", 10), self.server)
            response_bytes = response.getvalue()
        head, _, body = response_bytes.partition(b"\r\n\r\n")
        version_status, *headers = head.split(b"\r\n")
        headers = dict(line.split(b": ", 1) for line in headers)
        self.assertEqual(headers[b"Content-Length"], str(len(body)).encode())
        self.assertEqual(headers[b"Content-Type"], b"application/json")
        return int(version_status.split()[1]), json.loads(body)

    def test_cortex_http_round_trip(self):
        data = json.dumps(chat(max_tokens=16, cache_prompt=True, temperature=0)).encode()
        raw = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n"
               + f"Content-Length: {len(data)}\r\n".encode()
               + b"Content-Type: application/json; charset=utf-8\r\n\r\n" + data)
        status, payload = self.request(raw, socket_pair=True)
        self.assertEqual(status, 200)
        self.assertEqual(payload["choices"][0]["message"]["content"], "A box.")

    def test_reject_invalid_http_framing(self):
        prefix = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                  b"Content-Type: application/json\r\n")
        for extra, body, status in (
            (b"", b"", 411),
            (b"Content-Length: 0\r\nContent-Length: 0\r\n", b"", 400),
            (b"Content-Length: 0\r\nTransfer-Encoding: chunked\r\n", b"", 400),
            (b"Content-Length: 0\r\nContent-Encoding: gzip\r\n", b"", 415),
            (b"Content-Length: 2\r\nExpect: 100-continue\r\n", b"", 417),
            (b"Content-Length: +2\r\n", b"{}", 400),
            (b"Content-Length: 16777217\r\n", b"", 413),
            (b"Content-Length: 10\r\n", b"{}", 400),
        ):
            with self.subTest(extra=extra):
                self.assertEqual(self.request(prefix + extra + b"\r\n" + body)[0], status)
        self.assertEqual(self.worker.requests, [])

    def test_routes_and_host_checks(self):
        for line, headers, status in (
            (b"GET /health", b"Host: [::1]:8080\r\n", 200),
            (b"GET /v1/models", b"Host: localhost\r\n", 200),
            (b"GET /health", b"Host: outside.example\r\n", 400),
            (b"GET /health", b"Host: localhost\r\nHost: localhost\r\n", 400),
            (b"GET /health", b"", 400),
            (b"POST /health", b"Host: localhost\r\n", 405),
            (b"PUT /health", b"Host: localhost\r\n", 405),
            (b"GET /missing", b"Host: localhost\r\n", 404),
        ):
            with self.subTest(line=line, headers=headers):
                self.assertEqual(self.request(line + b" HTTP/1.1\r\n" + headers + b"\r\n")[0], status)


class WorkerTests(unittest.TestCase):
    def launch(self, code, cls=Worker, args=()):
        worker = cls([sys.executable, "-u", "-c", code, *args])
        self.addCleanup(worker.close)
        worker.start()
        return worker

    def test_persistent_worker_recovers_from_request_error(self):
        worker = self.launch('''
import json
import sys
print('{"ready":true}')
for index, line in enumerate(sys.stdin):
    value = json.loads(line)["messages"][0]["content"][0]["text"]
    if value == "invalid":
        print('{"error":"Prompt outside context."}')
    else:
        print(json.dumps(dict(content=f"{index}: {value}", finish_reason="stop", prompt_tokens=9, completion_tokens=3)))
''')
        api = ChatAPI(MODEL, 4096, worker)
        for text, status, value in (("hello", 200, "0: hello"), ("invalid", 400, "Prompt outside context."),
                                    ("next", 200, "2: next")):
            with self.subTest(text=text):
                actual, payload = api.handle("POST", CHAT, json.dumps(chat(text)).encode())
                self.assertEqual(actual, status)
                if status == 200:
                    self.assertEqual(payload["choices"][0]["message"]["content"], value)
                else:
                    self.assertEqual(payload["error"]["message"], value)

    def test_decision_ready_flag_controls_route(self):
        worker = self.launch('''
import json
import sys
print('{"ready":true,"decision":true}')
for line in sys.stdin:
    data = json.loads(line)
    print(json.dumps({"answers": {"state": data["state"]}, "usage": {"input_tokens": 2, "output_tokens": 0}}))
''')
        api = ChatAPI("omni", 4096, worker)
        request = json.dumps({"state": "request", "questions": {"refund": {"type": "noul"}}}).encode()
        self.assertEqual(api.handle("POST", CHAT, request)[0], 404)
        self.assertEqual(api.handle("POST", DECISION, request), (200, {
            "answers": {"state": "request"}, "usage": {"input_tokens": 2, "output_tokens": 0},
        }))

    def test_eof_and_bad_protocol_fail_without_hanging(self):
        for output in ("", '{"content":true}\n', '{"content":"truncated"'):
            with self.subTest(output=output):
                worker = self.launch('''
import sys
print('{"ready":true}')
sys.stdin.readline()
sys.stdout.write(sys.argv[1])
''', args=(output,))
                api = ChatAPI(MODEL, 4096, worker)
                self.assertEqual(api.handle("POST", CHAT, json.dumps(chat()).encode())[0], 503)
                self.assertEqual(api.handle("GET", "/health")[0], 503)
                worker.close()

    def test_close_cancels_inflight_worker_read(self):
        sent = threading.Event()

        class ObservedWorker(Worker):
            def _write(self, request):
                super()._write(request)
                sent.set()

        worker = self.launch('''
import signal
import sys
print('{"ready":true}')
sys.stdin.readline()
signal.pause()
''', cls=ObservedWorker)
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(worker.complete, {"messages": [], "max_tokens": 4})
            try:
                self.assertTrue(sent.wait(2))
            finally:
                worker.close()
            with self.assertRaises(WorkerUnavailable):
                result.result(timeout=2)


if __name__ == "__main__":
    unittest.main()
