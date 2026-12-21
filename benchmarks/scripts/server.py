"""Measure local requests on K3. Run from the root of the checkout under test."""
import base64
import csv
import json
import struct
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from scripts.server import ChatAPI, Worker


def color(rgb, width=256, height=128, level=-1):
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data))

    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    rows = (b'\0' + bytes(rgb) * width) * height
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', zlib.compress(rows, level))
            + chunk(b'IEND', b''))


def body(images, question, schema=False, cache=True):
    parts = [{'type': 'image_url', 'image_url': {
        'url': 'data:image/png;base64,' + base64.b64encode(data).decode()}} for data in images]
    parts.append({'type': 'text', 'text': question})
    request = {'messages': [{'role': 'user', 'content': parts}], 'max_tokens': 64,
               'temperature': 0, 'cache_prompt': cache and not schema}
    if schema:
        shape = {'type': 'object', 'properties': {'scene': {'type': 'string', 'maxLength': 96}},
                 'required': ['scene'], 'additionalProperties': False}
        request['response_format'] = {'type': 'json_schema', 'json_schema': {
            'name': 'inventory', 'strict': True, 'schema': shape}}
    return json.dumps(request).encode()


def run(worker):
    api = ChatAPI('mini', 4096, worker)
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['case', 'trial', 'ms', 'prompt', 'generated', 'stop', 'answer'])
    clock = Path('benchmarks/inputs/clk1902.png').read_bytes()
    scene = body([clock], 'Describe the visible scene in under ten words. JSON only.', True)
    frames = [color(rgb) for rgb in [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)]]
    pair = 'Name the two colors in order. Use only the two color names.'
    for case in ('new', 'adjacent', 'schema'):
        for i in range(4):
            if case == 'new':
                request = body([frames[(i + 2) % 5]], 'Which color is this? One word.')
            elif case == 'adjacent':
                request = body(frames[i:i + 2], pair)
            else:
                request = scene
            start = time.perf_counter_ns()
            status, reply = api.handle('POST', '/v1/chat/completions', request)
            ms = (time.perf_counter_ns() - start) / 1e6
            if status != 200:
                raise RuntimeError(reply)
            choice = reply['choices'][0]
            answer = choice['message']['content']
            if choice['finish_reason'] != 'stop' or not answer.strip():
                raise RuntimeError(choice)
            if case == 'schema' and not json.loads(answer)['scene']:
                raise RuntimeError(answer)
            if i:
                out.writerow([case, i, round(ms, 3), reply['usage']['prompt_tokens'],
                              reply['usage']['completion_tokens'], choice['finish_reason'], json.dumps(answer)])
                sys.stdout.flush()


if __name__ == '__main__':
    worker = Worker(['./k3.sh', 'worker', 'mini', '4096'])
    try:
        worker.start()
        run(worker)
    finally:
        worker.close()
