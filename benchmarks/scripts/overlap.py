"""Time one vision request and validation of the next request. No listener."""
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns

from server import ChatAPI, Worker, body, color
from scripts.server import load_json, worker_request


def measure(worker):
    api = ChatAPI('mini', 4096, worker)
    current = body([color((0, 0, 255))], 'Which color is this? One word.', cache=False)
    image = color((255, 0, 0), 1920, 1080, 0)
    pending = body([image], 'Which color is this? One word.')

    def prepare():
        start = perf_counter_ns()
        _, images = worker_request(load_json(pending.decode()), 'mini', 4096)
        return perf_counter_ns() - start, images[0][2]

    def infer():
        start = perf_counter_ns()
        status, response = api.handle('POST', '/v1/chat/completions', current)
        if status != 200:
            raise RuntimeError(response)
        return perf_counter_ns() - start, (response['choices'], response['usage'])

    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['trial', 'mode', 'vision_ms', 'prepare_ms', 'total_ms', 'reply'])
    expected = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        for trial in range(4):
            for mode in ('serial', 'parallel') if trial % 2 == 0 else ('parallel', 'serial'):
                start = perf_counter_ns()
                future = pool.submit(infer) if mode == 'parallel' else None
                if not future:
                    vision, reply = infer()
                prep, decoded = prepare()
                if future:
                    vision, reply = future.result()
                total = perf_counter_ns() - start
                if expected is None:
                    expected = reply
                if reply != expected or decoded != image:
                    raise RuntimeError('reply or decoded image changed')
                out.writerow([trial, mode, *(round(t / 1e6, 3) for t in (vision, prep, total)), reply])


if __name__ == '__main__':
    worker = Worker(['./k3.sh', 'worker', 'mini', '4096'])
    try:
        worker.start()
        measure(worker)
    finally:
        worker.close()
