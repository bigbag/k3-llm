"""Compare complete Qwen worker restarts with and without a private snapshot."""
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path


def run(directory, context=4096, color='green', repeats=400, kv='fp16', continuation=False):
    env = dict(os.environ, K3_WORKERS='8', K3_KV8=kv)
    env.pop('K3_PROMPT_DIR', None)
    if directory:
        env['K3_PROMPT_DIR'] = directory
    prompt = f'The key is {color}. ' + 'The pump is working. ' * repeats
    prompt += ('What color is the key? Then list the numbers 1 through 50, one per line.'
               if continuation else 'What color is the key? One word.')
    request = {'messages': [{'role': 'user', 'content': [{'text': prompt}]}],
               'max_tokens': 48 if continuation else 8, 'cache_text': True}
    start = time.monotonic()
    result = subprocess.run(['./k3.sh', 'worker', 'qwen2', str(context)], env=env, text=True,
                            input=json.dumps(request) + '\n', capture_output=True, check=False)
    ms = (time.monotonic() - start) * 1000
    if result.returncode:
        raise RuntimeError(result.stderr)
    ready, reply = map(json.loads, result.stdout.splitlines())
    if not ready.get('ready') or 'content' not in reply:
        raise RuntimeError(reply)
    return reply, 'prompt restored=' in result.stderr, round(ms, 2)


def main():
    kv = os.environ.get('K3_KV8', 'fp16')
    # At 2048 tokens the compact tail spans both ends of the 384-row ring.
    options = dict(kv=kv, continuation=kv == 'compact', repeats=420 if kv == 'compact' else 400)
    with tempfile.TemporaryDirectory() as directory:
        file = Path(directory, 'prefix.k3')
        expected, hit, ms = run(directory, **options)
        if options['continuation']:
            assert 2048 < expected['prompt_tokens'] <= 2176 and expected['completion_tokens'] == 48
        assert not hit and 0 < file.stat().st_size <= 64 << 20
        print('save', ms, file.stat().st_size, expected, flush=True)
        for trial in range(4):
            for mode, path in [('cold', None), ('restore', directory)]:
                reply, hit, ms = run(path, **options)
                assert reply == expected and hit == bool(path)
                print(trial, mode, ms, reply, flush=True)
        with file.open('r+b') as stream:
            stream.seek(64)
            byte = stream.read(1)[0]
            stream.seek(64)
            stream.write(bytes([byte ^ 1]))
        for change in ({}, {'context': 4095}, {'color': 'red', 'context': 4095},
                       {'color': 'red', 'context': 4095, 'kv': 'compact' if kv == 'fp16' else 'fp16'}):
            case = options | change
            reply, hit, _ = run(directory, **case)
            assert not hit and reply == (run(None, **case)[0] if change else expected)
        print('Corruption, context, prefix and KV mode misses OK')


if __name__ == '__main__':
    main()
