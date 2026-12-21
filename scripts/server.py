"""Loopback HTTP transport for the persistent k3-llm worker."""

import argparse
import base64
import binascii
import ipaddress
import json
import logging
import math
import os
import re
import select
import signal
import socket
import struct
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import TCPServer, ThreadingMixIn

MAX_BODY = 16 * 1024 * 1024
MAX_IMAGE = 8 * 1024 * 1024
MAX_IMAGES = 8
MAX_PIXELS = 4096 * 4096
MAX_MESSAGES = 128
MAX_PARTS = 256
MAX_WORKER_LINE = 1024 * 1024
ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("k3.server")


class APIError(Exception):
    def __init__(self, message, status=400, code="invalid_request"):
        super().__init__(message)
        self.status = status
        self.code = code

    def response(self):
        return self.status, {"error": {
            "message": str(self),
            "type": "invalid_request_error" if self.status < 500 else "server_error",
            "code": self.code,
        }}


class WorkerUnavailable(APIError):
    def __init__(self, message="Model worker is unavailable."):
        super().__init__(message, 503, "worker_unavailable")


def too_large(message):
    return APIError(message, 413, "payload_too_large")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def invalid_constant(_value):
    raise ValueError("Invalid JSON number")


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON number exceeds range")
    return number


def load_json(data):
    return json.loads(data, object_pairs_hook=unique_object, parse_constant=invalid_constant,
                      parse_float=finite_float)


def check_keys(value, allowed, label):
    if not isinstance(value, dict):
        raise APIError(f"{label} must be an object.")
    for key in value:
        if key not in allowed:
            shown = repr(key[:80]) + ("..." if len(key) > 80 else "")
            raise APIError(f"Unsupported {label} field: {shown}.")


def cortex_schema(response_format):
    check_keys(response_format, {"type", "json_schema"}, "response_format")
    if response_format == {"type": "text"}:
        return None
    if response_format.get("type") != "json_schema":
        raise APIError("response_format.type must be text or json_schema.")
    spec = response_format.get("json_schema")
    check_keys(spec, {"name", "strict", "schema"}, "json_schema")
    name = spec.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise APIError("json_schema.name must contain 1 to 64 letters, digits, hyphens or underscores.")
    if spec.get("strict") is not True:
        raise APIError("json_schema.strict must be true.")
    schema = spec.get("schema")
    for field, limit in (("object", 40), ("scene", 96)):
        expected = {
            "type": "object",
            "properties": {field: {"type": "string", "maxLength": limit}},
            "required": [field],
            "additionalProperties": False,
        }
        if schema == expected and type(schema["properties"][field]["maxLength"]) is int \
                and schema["additionalProperties"] is False:
            return expected
    raise APIError("Use a strict Cortex schema: one required string property, object (40) or scene (96).")


def jpeg_size(data):
    # Read header segments only. The worker decodes the image.
    offset = 2
    end = len(data) - 2
    while offset < end and data[offset] == 0xff:
        while offset < end and data[offset] == 0xff:
            offset += 1
        if offset + 3 > end:
            break
        marker = data[offset]
        offset += 1
        length, = struct.unpack_from(">H", data, offset)
        if length < 2 or offset + length > end or marker in (0xd9, 0xda):
            break
        if marker in (0xc0, 0xc1, 0xc2):
            if length >= 8:
                height, width = struct.unpack_from(">HH", data, offset + 3)
                return width, height
            break
        offset += length
    return 0, 0


def inline_image(part):
    check_keys(part, {"url", "detail"}, "image_url")
    if part.get("detail", "auto") != "auto":
        raise APIError("image_url.detail only supports auto.")
    url = part.get("url")
    if not isinstance(url, str):
        raise APIError("image_url.url must be an inline PNG or JPEG data URL.")
    prefix, _, encoded = url.partition(",")
    if prefix not in ("data:image/png;base64", "data:image/jpeg;base64"):
        raise APIError("image_url.url must be an inline PNG or JPEG data URL.")
    if len(encoded) > 4 * ((MAX_IMAGE + 2) // 3):
        raise too_large("An image exceeds the 8 MiB decoded limit.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise APIError("image_url.url contains invalid base64.") from None
    if len(data) > MAX_IMAGE:
        raise too_large("An image exceeds the 8 MiB decoded limit.")

    if prefix == "data:image/png;base64":
        suffix = ".png"
        if (len(data) < 45 or not data.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
                or not data.endswith(b"\x00\x00\x00\x00IEND\xaeB`\x82")):
            raise APIError("Image data does not match the PNG header or end marker.")
        width, height = struct.unpack_from(">II", data, 16)
    else:
        suffix = ".jpg"
        if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
            raise APIError("Image data does not match the JPEG header or end marker.")
        width, height = jpeg_size(data)

    if not width or not height:
        raise APIError("Image dimensions are missing or invalid.")
    pixels = width * height
    if max(width, height) > 8192 or pixels > MAX_PIXELS:
        raise too_large("Image dimensions exceed the limit.")
    return suffix, data, pixels


def check_text(text):
    if not isinstance(text, str) or re.search(r"[\ud800-\udfff]", text):
        raise APIError("Text content must be a Unicode string.")
    return {"text": text}


def check_model(body, model):
    requested_model = body.get("model", model)
    if not isinstance(requested_model, str) or not requested_model:
        raise APIError("model must be a nonempty string.")
    if requested_model != model:
        raise APIError("Requested model is not served here.", 404, "model_not_found")


def worker_request(body, model, ctx_size):
    check_keys(body, {"model", "messages", "temperature", "max_tokens", "max_completion_tokens",
                      "cache_prompt", "response_format", "stream", "n"}, "request")
    check_model(body, model)
    temperature = body.get("temperature", 0)
    if type(temperature) not in (int, float) or temperature != 0:
        raise APIError("temperature only supports 0.")
    if body.get("stream", False) is not False:
        raise APIError("Streaming is not supported; stream must be false.")
    n = body.get("n", 1)
    if type(n) is not int or n != 1:
        raise APIError("n only supports 1.")
    if type(body.get("cache_prompt", True)) is not bool:
        raise APIError("cache_prompt must be a boolean.")
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise APIError("Set only one of max_tokens and max_completion_tokens.")
    max_tokens = body.get("max_tokens", body.get("max_completion_tokens", min(128, ctx_size)))
    if type(max_tokens) is not int or not 1 <= max_tokens <= ctx_size:
        raise APIError(f"The reply limit must be an integer from 1 to {ctx_size}.")
    schema = cortex_schema(body["response_format"]) if "response_format" in body else None

    messages = body.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= MAX_MESSAGES:
        raise APIError(f"messages must contain 1 to {MAX_MESSAGES} messages.")
    request = {"messages": [], "max_tokens": max_tokens}
    if schema is not None:
        request["schema"] = schema
    images = []
    parts = pixels = 0
    for message in messages:
        check_keys(message, {"role", "content"}, "message")
        role = message.get("role")
        if role not in ("system", "user", "assistant"):
            raise APIError("Message roles must be system, user or assistant.")
        content = message.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        if not isinstance(content, list) or not content:
            raise APIError("Message content must be a string or a nonempty list of parts.")
        parts += len(content)
        if parts > MAX_PARTS:
            raise APIError(f"The request must contain at most {MAX_PARTS} content parts.")
        worker_parts = []
        for part in content:
            if not isinstance(part, dict):
                raise APIError("Each content part must be an object.")
            if part.get("type") == "text":
                check_keys(part, {"type", "text"}, "text part")
                worker_parts.append(check_text(part.get("text")))
            elif part.get("type") == "image_url":
                check_keys(part, {"type", "image_url"}, "image part")
                if len(images) == MAX_IMAGES:
                    raise too_large(f"The request must contain at most {MAX_IMAGES} images.")
                suffix, data, size = inline_image(part.get("image_url"))
                pixels += size
                if pixels > MAX_PIXELS:
                    raise too_large("The request exceeds the total image pixel limit.")
                image = {}
                images.append((image, suffix, data))
                worker_parts.append(image)
            else:
                raise APIError("Content part types must be text or image_url.")
        request["messages"].append({"role": role, "content": worker_parts})
    if request["messages"][-1]["role"] != "user":
        raise APIError("The final message must have the user role.")
    return request, images


class Worker:
    """Keep one subprocess and serialize its JSONL exchanges."""

    def __init__(self, command):
        self.decision = False
        self._stopping = False
        self._lock = threading.Lock()
        self._ready = False
        self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         bufsize=0, start_new_session=True)
        for stream in (self._process.stdin, self._process.stdout):
            os.set_blocking(stream.fileno(), False)

    @property
    def available(self):
        return self._ready and not self._stopping and self._process.poll() is None

    def request_stop(self):
        self._stopping = True

    def _wait(self, poller):
        while not self._stopping:
            if poller.poll(200):
                return
            if self._process.poll() is not None:
                break
        raise WorkerUnavailable()

    def _read(self):
        fd = self._process.stdout.fileno()
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        line = bytearray()
        while len(line) <= MAX_WORKER_LINE:
            self._wait(poller)
            try:
                chunk = os.read(fd, min(65536, MAX_WORKER_LINE + 1 - len(line)))
            except BlockingIOError:
                continue
            if not chunk:
                raise WorkerUnavailable()
            line.extend(chunk)
            if b"\n" in chunk:
                if len(line) > MAX_WORKER_LINE or line.count(b"\n") != 1 or line[-1] != 10:
                    break
                return load_json(line.decode("utf-8"))
        raise WorkerUnavailable("Invalid model worker protocol.")

    def _write(self, request):
        fd = self._process.stdin.fileno()
        poller = select.poll()
        poller.register(fd, select.POLLOUT)
        remaining = memoryview(json.dumps(request, separators=(",", ":")).encode() + b"\n")
        while remaining:
            self._wait(poller)
            try:
                remaining = remaining[os.write(fd, remaining):]
            except BlockingIOError:
                continue

    def start(self):
        try:
            ready = self._read()
        except (OSError, ValueError, RecursionError):
            raise WorkerUnavailable("Invalid model worker startup response.") from None
        if (not isinstance(ready, dict) or ready.keys() not in ({"ready"}, {"ready", "decision"})
                or ready["ready"] is not True or ready.get("decision", True) is not True
                or self._process.poll() is not None):
            raise WorkerUnavailable("Model worker did not become ready.")
        self.decision = "decision" in ready
        self._ready = True

    def complete(self, request):
        with self._lock:
            if not self.available:
                raise WorkerUnavailable()
            try:
                self._write(request)
                result = self._read()
                if not valid_worker_reply(result, self.decision):
                    raise WorkerUnavailable("Invalid model worker reply.")
                return result
            except (OSError, ValueError, RecursionError, WorkerUnavailable) as error:
                self._ready = False
                if not self._stopping:
                    self._signal(signal.SIGKILL)
                if isinstance(error, WorkerUnavailable):
                    raise
                raise WorkerUnavailable("Invalid model worker protocol.") from None
            finally:
                if self._stopping:
                    self._close_pipes()

    def _signal(self, signum):
        if self._process.returncode is None:
            try:
                os.killpg(self._process.pid, signum)
            except ProcessLookupError:
                pass

    def _close_pipes(self):
        self._process.stdin.close()
        self._process.stdout.close()

    def close(self):
        self.request_stop()
        self._signal(signal.SIGTERM)
        try:
            self._process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self._signal(signal.SIGKILL)
            try:
                self._process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                LOG.error("Model worker did not exit after SIGKILL.")
        if self._lock.acquire(timeout=0.3):
            try:
                self._close_pipes()
            finally:
                self._lock.release()


def valid_worker_reply(reply, decision):
    if not isinstance(reply, dict):
        return False
    if reply.keys() == {"error"}:
        return isinstance(reply["error"], str) and bool(reply["error"])
    if decision:
        if reply.keys() != {"answers", "usage"} or not isinstance(reply["answers"], dict):
            return False
        usage = reply["usage"]
        return (isinstance(usage, dict) and usage.keys() == {"input_tokens", "output_tokens"}
                and type(usage["input_tokens"]) is int and usage["input_tokens"] >= 0
                and type(usage["output_tokens"]) is int and usage["output_tokens"] == 0)
    return (reply.keys() == {"content", "finish_reason", "prompt_tokens", "completion_tokens"}
            and isinstance(reply["content"], str) and reply["finish_reason"] in ("stop", "length")
            and all(type(reply[key]) is int and reply[key] >= 0
                    for key in ("prompt_tokens", "completion_tokens")))


def check_completion(reply, request):
    if reply["completion_tokens"] > request["max_tokens"]:
        raise WorkerUnavailable("Model worker exceeded the reply token limit.")
    if "schema" in request and reply["finish_reason"] == "stop":
        field, limit = next(iter(request["schema"]["properties"].items()))
        try:
            result = load_json(reply["content"])
        except (ValueError, RecursionError):
            result = None
        if (not isinstance(result, dict) or result.keys() != {field}
                or not isinstance(result[field], str) or len(result[field]) > limit["maxLength"]
                or re.search(r"[\ud800-\udfff]", result[field])):
            raise WorkerUnavailable("Model worker did not return the requested JSON schema.")


class ChatAPI:
    """Handle requests without a socket; the worker provides available, decision and complete()."""

    routes = {"/health": "GET", "/v1/models": "GET", "/v1/chat/completions": "POST",
              "/v1/systemone": "POST"}

    def __init__(self, model, ctx_size, worker):
        self.model = model
        self.ctx_size = ctx_size
        self.worker = worker
        self.created = int(time.time())

    def check_route(self, method, path):
        expected = self.routes.get(path)
        if expected is None:
            raise APIError("Endpoint not found.", 404, "not_found")
        if expected != method:
            raise APIError(f"This endpoint requires {expected}.", 405, "method_not_allowed")
        if path == "/v1/chat/completions" and self.worker.decision:
            raise APIError("This decision model uses /v1/systemone.", 404, "unsupported_endpoint")
        if path == "/v1/systemone" and not self.worker.decision:
            raise APIError("This model does not support /v1/systemone.", 404, "unsupported_endpoint")

    def handle(self, method, path, body=b""):
        try:
            self.check_route(method, path)
            if path == "/health":
                if not self.worker.available:
                    raise WorkerUnavailable()
                return 200, {"status": "ok"}
            if path == "/v1/models":
                return 200, {"object": "list", "data": [
                    {"id": self.model, "object": "model", "created": self.created, "owned_by": "local"}
                ]}
            if len(body) > MAX_BODY:
                raise too_large("Request body exceeds 16 MiB.")
            try:
                payload = load_json(body.decode("utf-8"))
            except (ValueError, RecursionError):
                raise APIError("Request body must be valid UTF-8 JSON with unique keys.") from None
            if path == "/v1/systemone":
                return 200, self._decision(payload)
            return 200, self._completion(payload)
        except APIError as error:
            return error.response()

    def _worker_reply(self, request, directory=None):
        if not self.worker.available:
            raise WorkerUnavailable()
        reply = self.worker.complete(request)
        if "error" in reply:
            message = reply["error"]
            if directory is not None:
                message = message.replace(directory, "<image>")
            raise APIError(message)
        return reply

    def _decision(self, body):
        check_keys(body, {"model", "state", "questions"}, "request")
        check_model(body, self.model)
        state = body.get("state")
        if not isinstance(state, (str, dict, list)) or "questions" not in body:
            raise APIError("Decision requests require a string, object or array state and questions.")
        # The SDK resolves media in chat state before it validates the state.
        messages = state.get("messages") if isinstance(state, dict) else state
        if isinstance(messages, list):
            for message in messages:
                content = message.get("content") if isinstance(message, dict) else None
                if isinstance(content, list) and any(
                    isinstance(part, dict) and part.get("type") in ("image_url", "input_audio", "video_url")
                    for part in content
                ):
                    raise APIError("Decision requests do not support media.")
        return self._worker_reply({"state": state, "questions": body["questions"]})

    def _completion(self, payload):
        request, images = worker_request(payload, self.model, self.ctx_size)
        try:
            with tempfile.TemporaryDirectory(prefix="k3-images-") if images else nullcontext() as directory:
                for index, (image, suffix, data) in enumerate(images):
                    path = Path(directory, f"{index}{suffix}")
                    path.write_bytes(data)
                    image["image"] = str(path)
                if payload.get("cache_prompt"):
                    request["cache_images" if images else "cache_text"] = True
                reply = self._worker_reply(request, directory)
        except OSError:
            LOG.exception("Cannot use temporary image files.")
            raise APIError("Cannot use temporary image files.", 500, "image_io_error") from None
        check_completion(reply, request)
        prompt = reply["prompt_tokens"]
        completion = reply["completion_tokens"]
        return {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model,
            "system_fingerprint": "k3-llm",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply["content"]},
                         "finish_reason": reply["finish_reason"]}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                      "total_tokens": prompt + completion},
        }


def loopback(host):
    if host.lower() == "localhost":
        return "127.0.0.1"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        raise argparse.ArgumentTypeError("Use a loopback host, such as 127.0.0.1 or ::1.") from None
    if not address.is_loopback or "%" in host:
        raise argparse.ArgumentTypeError("Use a loopback host, such as 127.0.0.1 or ::1.")
    return str(address)


class RequestHandler(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self, format, *args):
        if LOG.isEnabledFor(logging.DEBUG):
            LOG.debug("%r", format % args)

    def _send(self, status, payload):
        data = json.dumps(payload, separators=(",", ":")).encode()
        self.close_connection = True
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            if status == 405 and self.path in ChatAPI.routes:
                self.send_header("Allow", ChatAPI.routes[self.path])
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def send_error(self, code, message=None, explain=None):
        if code == 501:
            code, payload = APIError("Method is not supported.", 405, "method_not_allowed").response()
        else:
            code, payload = APIError(message or self.responses[code][0], code).response()
        self._send(code, payload)

    def _check_host(self):
        hosts = self.headers.get_all("Host", [])
        if not hosts and self.request_version in ("HTTP/0.9", "HTTP/1.0"):
            return
        if len(hosts) == 1:
            match = re.fullmatch(r"(\[[0-9a-fA-F:.]+\]|[a-zA-Z0-9.]+)(?::[0-9]{1,5})?", hosts[0])
            if match:
                try:
                    loopback(match[1].strip("[]"))
                    return
                except argparse.ArgumentTypeError:
                    pass
        raise APIError("Host must identify a loopback address.")

    def _body(self):
        if "Transfer-Encoding" in self.headers:
            raise APIError("Transfer-Encoding is not supported; send Content-Length.")
        if self.headers.get_all("Content-Encoding", []) not in ([], ["identity"]):
            raise APIError("Compressed request bodies are not supported.", 415, "unsupported_media_type")
        if "Expect" in self.headers:
            raise APIError("Expect is not supported.", 417, "expectation_failed")
        lengths = self.headers.get_all("Content-Length", [])
        if not lengths:
            raise APIError("Content-Length is required.", 411, "length_required")
        if len(lengths) != 1 or not re.fullmatch(r"[0-9]+", lengths[0]):
            raise APIError("Content-Length must be a single unsigned decimal integer.")
        digits = lengths[0].lstrip("0")
        if len(digits) > len(str(MAX_BODY)) or (length := int(digits or "0")) > MAX_BODY:
            raise too_large("Request body exceeds 16 MiB.")
        types = self.headers.get_all("Content-Type", [])
        if len(types) != 1 or self.headers.get_content_type() != "application/json":
            raise APIError("Content-Type must be application/json.", 415, "unsupported_media_type")
        try:
            body = self.rfile.read(length)
        except TimeoutError:
            raise APIError("Timed out reading the request body.", 408, "request_timeout") from None
        except ConnectionResetError:
            body = b""
        if len(body) != length:
            raise APIError("Incomplete request body.")
        return body

    def do_GET(self):
        self._handle()

    def do_POST(self):
        self._handle()

    def _handle(self):
        api = self.server.api
        try:
            self._check_host()
            api.check_route(self.command, self.path)
            body = self._body() if self.command == "POST" else b""
        except APIError as error:
            self._send(*error.response())
        else:
            self._send(*api.handle(self.command, self.path, body))


class LoopbackServer(ThreadingMixIn, TCPServer):
    timeout = 0.2
    allow_reuse_address = True
    daemon_threads = True
    block_on_close = False

    def __init__(self, host, port, api):
        self.api = api
        self._clients = threading.Condition()
        self._active = 0
        if ":" in host:
            self.address_family = socket.AF_INET6
        super().__init__((host, port), RequestHandler)

    def verify_request(self, request, client_address):
        with self._clients:
            if self._active == 8:
                return False
            self._active += 1
            return True

    def _client_done(self):
        with self._clients:
            self._active -= 1
            if not self._active:
                self._clients.notify_all()

    def process_request(self, request, client_address):
        try:
            super().process_request(request, client_address)
        except RuntimeError:
            self._client_done()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._client_done()

    def drain(self):
        # Give active handlers a bounded chance to respond and remove image files.
        with self._clients:
            self._clients.wait_for(lambda: not self._active, timeout=0.5)


def main():
    parser = argparse.ArgumentParser(description="Serve one local k3-llm model over HTTP.")
    parser.add_argument("model", metavar="MODEL")
    parser.add_argument("--host", type=loopback, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--alias")
    parser.add_argument("--ctx-size", type=int, default=4096)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")
    if not 512 <= args.ctx_size <= 262144:
        parser.error("--ctx-size must be between 512 and 262144.")
    if not args.model or args.alias == "":
        parser.error("MODEL and --alias must not be empty.")

    logging.basicConfig(level=logging.INFO, format="k3 server: %(message)s")
    stopping = False
    worker = server = None

    def stop(*_):
        nonlocal stopping
        stopping = True
        if worker is not None:
            worker.request_stop()

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop)
    try:
        worker = Worker([str(ROOT / "k3.sh"), "worker", args.model, str(args.ctx_size)])
        if stopping:
            return 0
        worker.start()
        if stopping:
            return 0
        api = ChatAPI(args.alias if args.alias is not None else args.model, args.ctx_size, worker)
        with LoopbackServer(args.host, args.port, api) as server:
            LOG.info("Listening on %s port %d for model %s.", args.host, args.port, api.model)
            while not stopping and worker.available:
                server.handle_request()
            if not stopping:
                server.drain()
        if not stopping:
            LOG.error("Model worker stopped.")
            return 1
        return 0
    except (OSError, WorkerUnavailable) as error:
        if stopping:
            return 0
        LOG.error("%s", error)
        return 1
    finally:
        if worker is not None:
            worker.close()
        if stopping and server is not None:
            server.drain()


if __name__ == "__main__":
    raise SystemExit(main())
