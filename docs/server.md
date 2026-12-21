# Local HTTP server

Run one model per server process. Prepare the model and, for a vision model, its matching projector. See [Models](models.md). The server needs `uv` and Python 3. It uses only the Python standard library.

```bash
./k3.sh server mini --host 127.0.0.1 --port 8091 --alias minicpm-v-4.7-1b-q4 --ctx-size 4096
```

The defaults are host `127.0.0.1`, port `8080`, alias `MODEL` and context size `4096`. The context range is 512 to 262144 tokens. The model and available memory can impose lower limits. For IPv6, use `--host ::1`. The equivalent direct command is:

```bash
uv run --offline --no-project python scripts/server.py mini --port 8091 --alias minicpm-v-4.7-1b-q4
```

The server binds only to loopback. It does not provide authentication or TLS. Do not expose it through a proxy or a port forward. It starts to listen after the worker initializes. It keeps one worker and runs one inference request at a time. SIGINT and SIGTERM stop the server and its worker. If the worker fails, the server exits with a nonzero status. A request that detects the worker failure gets HTTP 503 if the connection is still open.

## Optional text prediction

Start `K3_NEXTN=1 ./k3.sh server qwen2 --ctx-size 4096` to try [verified prediction](optimization.md#verified-prediction). This is a worker setting, not an HTTP request field. Check for `NextN: verified drafts` at startup. Use the same environment setting for memory planning. Restart without `K3_NEXTN` to disable it. Image requests, strict JSON and decision requests do not use NextN.

## Endpoints

| Method and path | Result |
|---|---|
| `GET /health` | `{"status":"ok"}` while the worker is ready. |
| `GET /v1/models` | An OpenAI-style list with the served alias. |
| `POST /v1/chat/completions` | One text or vision completion. Not available for decision models. |
| `POST /v1/systemone` | Decision answers. Available only for decision models. |

Send POST bodies as UTF-8 JSON with `Content-Type: application/json` and `Content-Length`. The server does not accept chunked or compressed bodies. The body limit is 16 MiB. The server closes each connection after its response. It handles up to eight connections at a time and closes additional connections without a response. Send `model` only if it matches the served alias. Errors use a JSON `error` object with a `message`, a `type` and a `code`.

## Chat and vision

This text request works with a compatible chat model:

```bash
curl http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data '{"messages":[{"role":"user","content":"What is 6 times 7?"}],"temperature":0,"max_tokens":16}'
```

Use the roles `system`, `user` and `assistant`. The final message must have the `user` role. The limit is 128 messages and 256 content parts. Content can be a string or an ordered list of parts. Use `{"type":"text","text":"Question"}` for text. For an image, use `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`. Replace `...` with standard base64 without line breaks. Use `data:image/jpeg;base64,` for JPEG. The server does not fetch URLs or open paths from requests. It accepts up to 8 images with up to 8 MiB per decoded image. A side can contain at most 8192 pixels. All images in one request can contain at most 16,777,216 pixels in total. If you set `image_url.detail`, use `auto`.

Send `max_tokens` or `max_completion_tokens`, not both. The default is 128. The reply limit must be positive and no larger than the context size. The context must also contain the input, including any image positions. The response contains one assistant choice and token usage. The finish reason is `stop` at the end of the answer, or `length` if the reply or context limit is reached.

Use `temperature: 0`, `stream: false` and `n: 1`, or omit these fields. The server rejects sampling controls, streaming, tools and other unsupported fields.

Set `cache_prompt: true` for adjacent requests from a single trusted client. Always send the complete history. The worker does not cache answers. Token usage counts the full input. Stop the worker to clear entries in memory.

- Text: the worker keeps up to two checkpoints on one prefix. It saves state after the last complete intermediate batch of 128 tokens. If a request extends this prefix, the shorter checkpoint stays available. A shorter request can return to it without reading the whole document again. The worker uses the longest exact match and discards later state on rewind. An image request or a text request without caching clears both checkpoints. FP16 and compact KV support this cache. In-place mixed KV (`K3_KV8=1`) and a sliding ring bypass it.
- Images: the worker keeps at most two embeddings of up to 1 MiB each. The key is the SHA-256 of the image file bytes. Images that produce multiple chunks bypass the cache. Omit the flag or set it to `false` to bypass image lookup and insertion without erasing previous images.

**Optional disk snapshot.** For an A100 text worker with FP16 or compact KV and no sliding window, create a private directory and set `K3_PROMPT_DIR` before launch. Use one directory per worker. This option is off by default.

```bash
mkdir -m 700 "$HOME/k3-private"
K3_PROMPT_DIR="$HOME/k3-private" K3_WORKERS=8 K3_KV8=fp16 ./k3.sh server qwen2 --ctx-size 4096
```

For compact KV, replace `K3_KV8=fp16` with `K3_KV8=compact`. Use the same mode on restart. Compact KV can change the answer relative to FP16.

On a memory miss with `cache_prompt: true`, the worker can save or restore one intermediate prefix of at least 1024 tokens. The batch boundary and prefix tokens must match exactly. Startup verifies the catalog GGUF. Changing the executable, context, KV mode, worker count or projection settings invalidates the snapshot. A checksum failure causes a cold read. Check stderr for `prompt restored=`. A new snapshot replaces the previous one. Snapshots over 64 MiB are skipped.

Treat this file like the input document. It is not encrypted or authenticated. Use only a trusted directory and the pinned SDK. Do not share files between users. Stopping the worker and omitting `cache_prompt` do not erase the file. To clear it, stop the worker and delete `prefix.k3` and any `prefix.k3.tmp` left after interruption.

For unconstrained text, the worker can reuse two short computation graphs even when `cache_prompt` is false. This does not reuse tokens or answers. See [execution paths](optimization.md).

On supported text models the worker verifies short drafts from repeated text in the last 8192 tokens of the request and reply. After two distant drafts with no accepted prediction, it searches only the last 256 tokens for the rest of the reply. If lookup fails, the worker can also verify a prediction from a regular pattern in recent tokens. It does not use drafts for images or strict JSON. For JSON it checks the highest scores first and searches all tokens if necessary.

Cortex can request a strict `json_schema` response format. This example constrains the reply to an object with one required string field:

```json
{
  "type": "json_schema",
  "json_schema": {
    "name": "inventory",
    "strict": true,
    "schema": {
      "type": "object",
      "properties": {"object": {"type": "string", "maxLength": 40}},
      "required": ["object"],
      "additionalProperties": false
    }
  }
}
```

Set this object as `response_format` in the completion request. For a scene description, use `scene` instead of `object` as the property name and set `maxLength` to 96. The server accepts only these two schemas. It does not resolve schema references. A response with `finish_reason: "length"` can contain incomplete JSON.

## Decisions

Use `/v1/systemone` with `omni`, `omni2`, `d1`, `d12` or `lev`. Do not use a chat completion for these models.

```bash
./k3.sh server omni
```

In another terminal, send the first decision [benchmark input](../benchmarks/inputs/inputs.jsonl):

```bash
head -n 1 benchmarks/inputs/inputs.jsonl | curl http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' --data-binary @-
```

A decision request contains `state`, `questions` and an optional matching `model`. The state can be a string, object or array. Media fields and media parts in chat state are not supported. The native worker validates the questions. The server returns `answers` and `usage` directly. Usage has `input_tokens` and `output_tokens`; `output_tokens` is always 0 for decisions.

## Offline checks

From the repository root, run the transport tests without a model or a listening socket:

```bash
uv run --offline --no-project python -m unittest discover -s tests -p test_server.py
```

To check a prepared model without a listening socket, call `ChatAPI.handle` directly. It accepts a method, path and optional body bytes. It returns the HTTP status and a JSON-compatible object.

```bash
uv run --offline --no-project python - <<'PY'
import json
from scripts.server import ChatAPI, Worker

worker = Worker(["./k3.sh", "worker", "smol135", "4096"])
try:
    worker.start()
    api = ChatAPI("smol135", 4096, worker)
    body = {"messages": [{"role": "user", "content": "Reply with OK."}], "max_tokens": 16}
    status, response = api.handle("POST", "/v1/chat/completions", json.dumps(body).encode())
    print(status, json.dumps(response))
finally:
    worker.close()
PY
```

For a decision model, change the worker model and alias, use `/v1/systemone`, and send a decision request body.
