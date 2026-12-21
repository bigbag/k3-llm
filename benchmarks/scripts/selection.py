"""Measure text-only selection with the same worker on both model classes."""
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from scripts.server import ChatAPI, Worker


def run(model, trials):
    worker = Worker(['./k3.sh', 'worker', model, '1024'])
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['case', 'trial', 'ms', 'input', 'generated', 'stop', 'answer'])
    schema = {'type': 'object', 'properties': {'object': {'type': 'string', 'maxLength': 40}},
              'required': ['object'], 'additionalProperties': False}
    fmt = {'type': 'json_schema', 'json_schema': {'name': 'item', 'strict': True, 'schema': schema}}
    try:
        worker.start()
        api = ChatAPI(model, 1024, worker)
        for trial in range(trials):
            for case, prompt in [('plain', 'Say blue. One word only.'),
                                 ('guided', 'Return exactly this JSON: {"object":"blue"}'),
                                 ('conflict', 'Write the word blue. No punctuation. No JSON.')]:
                request = {'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': 24}
                if case != 'plain':
                    request['response_format'] = fmt
                data = json.dumps(request).encode()
                start = time.perf_counter_ns()
                status, result = api.handle('POST', '/v1/chat/completions', data)
                ms = (time.perf_counter_ns() - start) / 1e6
                if status != 200:
                    raise RuntimeError(result)
                choice, usage = result['choices'][0], result['usage']
                answer = choice['message']['content']
                if case != 'plain' and (choice['finish_reason'] != 'stop' or set(json.loads(answer)) != {'object'}):
                    raise RuntimeError(choice)
                out.writerow([case, trial, round(ms, 3), usage['prompt_tokens'], usage['completion_tokens'],
                              choice['finish_reason'], json.dumps(answer)])
                sys.stdout.flush()
    finally:
        worker.close()


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
