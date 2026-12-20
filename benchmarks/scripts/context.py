"""Prepare one shared corpus, or record one screened chat per process on K3."""
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys


asks = [
    'What are the bookmark colors for Birch, Cedar and Maple, in that order? Reply only with three comma-separated colors.',
    'What is the bookmark color for Birch? Reply with one word.',
    'What is the bookmark color for Cedar? Reply with one word.',
    'What is the bookmark color for Maple? Reply with one word.',
    'Correction: Cedar is now green. Give the current colors of Maple, Cedar and Birch in that order. Reply only with three comma-separated colors.',
    'What is the current bookmark color for Cedar? Reply with one word.',
    'What is the current bookmark color for Cedar? Reply with one word.',
]
gold = ['violet amber silver', 'violet', 'amber', 'silver', 'silver green violet', 'green', 'green']


def prepare(folder, *models):
    book = (folder / 'book').read_bytes()
    if hashlib.sha256(book).hexdigest() != '3f6bb9d6f78e0293b56acd4714dd68cb7d6d1d293402031ce9d5a216bcaf9d75':
        raise ValueError('unexpected Gutenberg edition')
    words = book.decode().split('It is a truth universally acknowledged,', 1)[1].split('*** END OF THE PROJECT', 1)[0].split()
    with subprocess.Popen([folder / 'count', *models], stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding='utf-8') as counter:
        for size in (32768, 65536, 131072):
            n = min(len(words), size * 2 // 3)
            for _ in range(8):
                middle = n // 2
                prompt = ('Read the excerpt and remember the three bookmark colors. '
                          '[Bookmark Birch has color violet.] It is a truth universally acknowledged, '
                          + ' '.join(words[:middle]) + ' [Bookmark Cedar has color amber.] '
                          + ' '.join(words[middle:n]) + ' [Bookmark Maple has color silver.] ' + asks[0])
                print(prompt, file=counter.stdin, flush=True)
                tokens = int(counter.stdout.readline())
                if 480 <= size - tokens <= 640:
                    break
                n = min(len(words), round(n * (size - 560) / tokens))
            else:
                raise ValueError('cannot fit document')
            print(size, n, tokens, hashlib.sha256(prompt.encode()).hexdigest(), flush=True)
            (folder / f'{size}.in').write_text('\n'.join([prompt, *asks[1:]]) + '\n', encoding='utf-8')
        counter.stdin.close()
        if counter.wait():
            raise RuntimeError('token counter failed')


def run(folder, name, mode, size):
    prefix = folder / f'{name}.{mode}.{size}'
    env = dict(os.environ, K3_WORKERS='screened')
    env['K3_KV8'] = mode
    prompts = (folder / f'{size}.in').read_bytes().splitlines(keepends=True)
    cmd = ['taskset', '-c', '0-7', './k3.sh', 'chat', name, size, '24']
    rows = []
    pos = offset = 0
    floor = int(env.get('K3_SCREEN_MIN_GIB', 0))
    placed = not floor
    screened = False
    probes = 0
    with open(f'{prefix}.out', 'w+b') as out, open(f'{prefix}.err', 'wb') as log, subprocess.Popen(
        cmd, env=env, stdin=subprocess.PIPE, stdout=out, stderr=subprocess.PIPE
    ) as proc:
        # Drain startup diagnostics before writing more than a pipeful of input.
        for line in proc.stderr:
            log.write(line)
            if re.search(rb'(errors|read_failed_MiB)=[1-9]', line):
                raise RuntimeError(line)
            if line.startswith(b'A100 placement verified at allocation:'):
                placed = line.rstrip().endswith(f' minimum_GiB={floor}'.encode())
            if line.startswith(b'A100 screened pool='):
                stats = dict(pair.split(b'=') for pair in line.split() if b'=' in pair)
                # An exclusion by physical address is not a failed read.
                excluded = int(stats[b'below_min_MiB'])
                if int(stats[b'read_failed_MiB']) or int(stats[b'rejected_MiB']) != excluded or (excluded and not floor):
                    raise RuntimeError(line)
                screened = True
            if line.startswith(b'A100 workers=') and b' errors=0 ' in line:
                probes += 1
            if line.startswith(b'executor load='):
                if not (placed and screened and probes == 9):
                    raise RuntimeError(f'incomplete admission: {placed=} {screened=} {probes=}')
                break
        else:
            raise RuntimeError(f'load failed: see {prefix}.err')
        for prompt, expected in zip(prompts, gold, strict=True):
            proc.stdin.write(prompt)
            proc.stdin.flush()
            for line in proc.stderr:
                log.write(line)
                if b'context full' in line or re.search(rb'(errors|rejected_MiB)=[1-9]', line):
                    raise RuntimeError(line)
                if line.startswith(b'cached='):
                    break
            else:
                raise RuntimeError(f'see {prefix}.err')
            info = dict(pair.split('=') for pair in line.decode().split() if '=' in pair)
            cached, count, generated, end = (int(info[k]) for k in ('cached', 'input', 'generated', 'position'))
            if cached != pos or end != cached + count + generated or info['stop'] == 'context_full':
                raise ValueError(info)
            pos = end
            length = os.fstat(out.fileno()).st_size - offset
            answer = os.pread(out.fileno(), length, offset).decode().strip()
            offset += length
            ttft = float(info['prefill'][:-1])
            decode = float(info['total'][:-1]) - ttft
            row = dict(cached=cached, tokens=count, generated=generated, prefill_s=ttft, decode_s=round(decode, 3),
                       stop=info['stop'], answer=answer, expected=expected,
                       exact=' '.join(answer.lower().replace(',', ' ').split()) == expected)
            print(name, mode, size, row, flush=True)
            rows.append(row)
        proc.stdin.close()
        for line in proc.stderr:
            log.write(line)
        if proc.wait():
            raise RuntimeError(f'see {prefix}.err')
    data = dict(model=name, kv=mode, capacity=int(size), peak_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                prompt_sha256=hashlib.sha256(prompts[0].rstrip()).hexdigest(), turns=rows)
    Path(f'{prefix}.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    action, directory, *args = sys.argv[1:]
    {'prepare': prepare, 'run': run}[action](Path(directory), *args)
