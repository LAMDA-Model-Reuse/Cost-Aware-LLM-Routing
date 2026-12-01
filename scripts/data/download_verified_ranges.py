"""Resume a large asset in parallel HTTP ranges and verify its published SHA-256."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import time

import requests


def download(url, output, size, digest, *, workers=8, chunk_size=8 * 1024 * 1024, seed=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    parts = output.parent / (output.name + '.parts')
    parts.mkdir(exist_ok=True)
    count = (size + chunk_size - 1) // chunk_size
    if seed is not None and seed.exists():
        with seed.open('rb') as handle:
            for index in range(min(count, seed.stat().st_size // chunk_size)):
                block = handle.read(chunk_size)
                target = parts / f'{index:06d}'
                if not target.exists():
                    target.write_bytes(block)

    def fetch(index):
        start = index * chunk_size
        end = min(size, start + chunk_size) - 1
        path = parts / f'{index:06d}'
        if path.exists() and path.stat().st_size == end - start + 1:
            return index
        for attempt in range(12):
            try:
                with requests.get(url, headers={'Range': f'bytes={start}-{end}'},
                                  stream=True, timeout=(20, 45)) as response:
                    response.raise_for_status()
                    expected = f'bytes {start}-{end}/{size}'
                    if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                        raise ValueError(f'Invalid HTTP range response for part {index}')
                    temp = path.with_suffix('.partial')
                    with temp.open('wb') as handle:
                        for block in response.iter_content(1024 * 1024):
                            handle.write(block)
                    if temp.stat().st_size != end - start + 1:
                        raise ValueError(f'Incomplete range {index}')
                    temp.replace(path)
                    return index
            except (requests.RequestException, ValueError) as error:
                print('RETRY', index, attempt + 1, type(error).__name__, flush=True)
                if attempt == 11:
                    raise
                time.sleep(min(2 ** attempt, 15))

    complete = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(fetch, i) for i in range(count)]):
            future.result()
            complete += 1
            if complete % 10 == 0 or complete == count:
                print('PARTS', complete, '/', count, flush=True)
    temp = output.with_suffix(output.suffix + '.assembled')
    computed = hashlib.sha256()
    with temp.open('wb') as handle:
        for index in range(count):
            content = (parts / f'{index:06d}').read_bytes()
            computed.update(content)
            handle.write(content)
    if temp.stat().st_size != size or computed.hexdigest() != digest:
        raise ValueError('Downloaded asset does not match the published size/SHA-256')
    temp.replace(output)
    print('VERIFIED', output, size, digest, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('url')
    p.add_argument('output', type=Path)
    p.add_argument('--size', type=int, required=True)
    p.add_argument('--sha256', required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=Path)
    a = p.parse_args()
    download(a.url, a.output, a.size, a.sha256, workers=a.workers, seed=a.seed)
