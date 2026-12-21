"""Measure complete worker requests without a listening socket. Run from the project root."""
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from scripts.server import ChatAPI, Worker


def user(text):
    return {'role': 'user', 'content': text}


def run(model, case, capacity):
    worker = Worker(['./k3.sh', 'worker', model, str(capacity)])
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['case', 'trial', 'ms', 'input', 'generated', 'stop', 'answer'])

    def ask(name, messages, cache=False, limit=8, **options):
        body = json.dumps(dict(messages=messages, cache_prompt=cache, max_tokens=limit, **options)).encode()
        start = time.perf_counter()
        status, result = api.handle('POST', '/v1/chat/completions', body)
        elapsed = (time.perf_counter() - start) * 1000
        if status != 200:
            raise RuntimeError(result)
        choice = result['choices'][0]
        usage = result['usage']
        row = [usage['prompt_tokens'], usage['completion_tokens'], choice['finish_reason'],
               json.dumps(choice['message']['content'])]
        writer.writerow([name, trial, round(elapsed, 3), *row])
        sys.stdout.flush()
        return row, choice['message']

    try:
        worker.start()
        api = ChatAPI(model, capacity, worker)
        if case == 'restore':
            trial = 0
            doc = 'The pump is working. ' * 800 + 'The key is green. '
            initial = [user(doc + 'What color is the key? Answer with one word.')]
            _, reply = ask('initial', initial, True)
            follow = initial + [reply, user('Repeat the color. One word only.')]
            first = ask('follow', follow, True)
            for trial in range(1, 4):
                if ask('follow', follow, True) != first:
                    raise RuntimeError('inconsistent follow-up')
            if ask('cold', follow) != first:
                raise RuntimeError('follow-up differs from cold request')
            return
        for trial in range(4):
            if case == 'prefix':
                doc = 'The key is green. ' + 'The pump is working. ' * 80
                initial = [user(doc + 'What color is the key? Answer with one word.')]
                _, reply = ask('initial', initial, True)
                follow = initial + [reply, user('Repeat the color. One word only.')]
                hot = ask('follow', follow, True)
                cold = ask('cold', follow)
                if hot != cold:
                    raise RuntimeError('cached answer differs')
            elif case == 'decode':
                short = [user('Say blue. One word only.')]
                ask('short', short, limit=4)
                ask('same_shape', [user('Say green. One word only.')], limit=4)
                ask('ordinary', [user('Explain how a compass works in simple English.')], limit=24)
                ask('changed_shape', short, limit=4)
            elif case in ('generate', 'draft'):
                copy = 'The upstream sensor is offline. Record the timestamp and check the power cable before you restart the controller. Do not erase the event log. Keep a copy of the original log on the host computer.'
                if case == 'draft':
                    doc = 'Notice: ' + copy + '\nRecords:\n' + 'The pump is working. ' * 60
                    ask('distant', [user(doc + '\nRepeat the notice exactly, without the label. Start with The upstream sensor.')], limit=48)
                    ask('unrelated', [user(doc + '\nDescribe how a compass works.')], limit=24)
                ask('copy', [user('Repeat this text exactly. Return only the text.\n' + copy)], limit=48)
                ask('ordinary', [user('Describe how a compass works.')], limit=24)
                schema = {'type': 'object', 'properties': {'object': {'type': 'string', 'maxLength': 40}},
                          'required': ['object'], 'additionalProperties': False}
                fmt = {'type': 'json_schema', 'json_schema': {'name': 'item', 'strict': True, 'schema': schema}}
                ask('grammar', [user('Name the capital of France. Answer in JSON.')], limit=24, response_format=fmt)
            else:
                raise ValueError(case)
    finally:
        worker.close()


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
