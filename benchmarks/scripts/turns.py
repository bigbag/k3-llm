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
            elif case == 'branch':
                doc = 'The pump is working. ' * 90
                for name, extra, color in [('root', 0, 'red'), ('long', 80, 'green'),
                                           ('short', 0, 'blue'), ('other', 80, 'white')]:
                    prompt = [user(doc + 'No alarm. ' * extra +
                                   f'The key is {color}. What color is the key? One word.')]
                    hot = ask(name, prompt, True)
                    if trial == 3 and name == 'other' and ask('cold', prompt) != hot:
                        raise RuntimeError('branch differs from cold request')
            elif case == 'compact':
                doc = 'The pump is working. ' * 200
                ask('python', [user(doc + '\nWrite binary search in Python. Return only code.')], True, limit=48)
                ask('prose', [user(doc + '\nDescribe how a compass works.')], True, limit=48)
                ask('sequence', [user(doc + '\nList the integers 1 through 50, one per line. No comments.')], True, limit=48)
            elif case == 'deep':
                doc = 'The pump is working. ' * 6400
                ask('python', [user(doc + '\nWrite binary search in Python. Return only code.')], True, limit=48)
                ask('prose', [user(doc + '\nDescribe how a compass works.')], True, limit=48)
            elif case == 'coverage':
                ask('rain', [user('请用中文解释下雨后为什么有时会出现彩虹。')], limit=48)
                ask('moon', [user('月が満ち欠けする理由を日本語で説明してください。')], limit=48)
                ask('snow', [user('Объясни, почему снег белый.')], limit=48)
            elif case == 'languages':
                ask('russian', [user('Объясни по-русски, почему зимой дни короче, чем летом.')], limit=48)
                ask('chinese', [user('请用中文解释为什么天空是蓝色的。')], limit=48)
                ask('code', [user('Write a C function that reverses a singly linked list. Code only.')], limit=48)
            elif case == 'records':
                rows = '\n'.join(f'{name}: current sensor status is {state}.'
                                 for name, state in zip(('North', 'South', 'West', 'East', 'Center'),
                                                        ('idle', 'offline', 'ready', 'active', 'unknown')))
                ask('records', [user('Copy exactly, without comments:\n' + rows)], limit=64)
                ask('fields', [user('Return only this CSV unchanged:\n' +
                                    '\n'.join(f'{i},device,active,room,{room}' for i, room in
                                              enumerate(('red', 'blue', 'green', 'yellow', 'white'))))], limit=64)
                ask('ordinary', [user('Explain why leaves change color in autumn.')], limit=32)
            elif case == 'sustained':
                ask('python', [user('Write binary search in Python. Return only code.')], limit=64)
                ask('prose', [user('Describe how a compass works.')], limit=64)
                ask('sequence', [user('List the integers 1 through 50, one per line. No comments.')], limit=64)
            elif case == 'decode':
                short = [user('Say blue. One word only.')]
                ask('short', short, limit=4)
                ask('same_shape', [user('Say green. One word only.')], limit=4)
                ask('ordinary', [user('Explain how a compass works in simple English.')], limit=24)
                ask('changed_shape', short, limit=4)
            elif case in ('generate', 'draft', 'controls'):
                copy = 'The upstream sensor is offline. Record the timestamp and check the power cable before you restart the controller. Do not erase the event log. Keep a copy of the original log on the host computer.'
                if case == 'draft':
                    doc = 'Notice: ' + copy + '\nRecords:\n' + 'The pump is working. ' * 60
                    ask('distant', [user(doc + '\nRepeat the notice exactly, without the label. Start with The upstream sensor.')], limit=48)
                    ask('unrelated', [user(doc + '\nDescribe how a compass works.')], limit=24)
                if case == 'controls':
                    ask('short', [user('What is 6 times 7? Give only the number.')], limit=8)
                    ask('varied', [user('Invent 20 unrelated words in different languages. Do not number them.')], limit=48)
                else:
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
