"""Verified original PDF retrieval using the Python standard library."""
import argparse
import functools
import hashlib
import json
import os
import re
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = 'https://github.com/a01044772585-tech/nano-science-rag-public/releases/download/papers-v1/'
APP = 'Scientific_PDF_Cleaner_v2.1.3_Source'
FILE = Path(__file__).resolve()
BUNDLE = FILE.parent if FILE.name == 'download.py' else FILE.parents[3] / 'papers'
PDF_ROOT = BUNDLE.parent / APP / 'data' / 'pdfs'
GATE = threading.BoundedSemaphore(3)


@functools.lru_cache(maxsize=1)
def manifest():
    src = BUNDLE / 'pdfs.json'
    if not src.is_file():
        return {}
    entries = {}
    for row in json.loads(src.read_text('utf8')):
        key = row['id']
        name = row['name']
        if (not re.fullmatch('[a-f0-9]{16}', key)
                or not re.fullmatch('[a-f0-9]{64}', row['sha256'])
                or key in entries or not 0 < row['size'] <= 250_000_000
                or not name.lower().endswith('.pdf') or re.search(r'[:/\\\x00]', name)):
            raise ValueError('Invalid PDF manifest')
        entries[key] = row
    return entries


@functools.lru_cache(maxsize=256)
def lock_for(key):
    return threading.Lock()


def valid(path, row):
    if not path.is_file() or path.stat().st_size != row['size']:
        return False
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest() == row['sha256']


def obtain(key, folder=None, *, verify=False):
    row = manifest()[key]
    folder = PDF_ROOT if folder is None else Path(folder)
    path = folder / row['name']
    with lock_for(key), GATE:
        if path.is_symlink():
            raise FileExistsError('Refusing to follow a symbolic link')
        if path.exists():
            if not valid(path, row):
                raise FileExistsError('Existing PDF has a different checksum')
            return path
        if verify:
            raise FileNotFoundError('Not downloaded')
        folder.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(BASE + key + '.pdf', headers={'User-Agent': 'NanoScienceRAG/2'})
        for attempt in range(3):
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
                    tmp = Path(f.name)
                    with urllib.request.urlopen(request, timeout=90) as stream:
                        if stream.status != 200:
                            raise OSError('Unexpected download status')
                        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                            if f.tell() + len(chunk) > row['size']:
                                raise OSError('PDF is longer than expected')
                            f.write(chunk)
                if not valid(tmp, row):
                    raise OSError('Incomplete PDF or SHA-256 mismatch')
                try:
                    if os.name == 'nt':
                        tmp.rename(path)
                    else:
                        os.link(tmp, path)
                except FileExistsError:
                    if not valid(path, row):
                        raise
                return path
            except FileExistsError:
                raise
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
            finally:
                if tmp:
                    tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    pick = parser.add_mutually_exclusive_group(required=True)
    pick.add_argument('--doi', help='DOI, including its supplementary files')
    pick.add_argument('--id', help='One document ID')
    pick.add_argument('--all', action='store_true')
    parser.add_argument('--verify', action='store_true', help='Only verify stored PDFs')
    parser.add_argument('--output', type=Path, help='Override the application PDF directory')
    args = parser.parse_args()
    rows = manifest()
    doi = (args.doi or '').strip().lower().removeprefix('https://doi.org/')
    selected = [k for k, r in rows.items() if args.all or k == args.id or r['doi'].lower() == doi]
    if not selected:
        parser.error('No matching entries. Check the manifest or the supplied ID/DOI.')
    if not args.output and not (BUNDLE.parent / APP).is_dir():
        parser.error('Place papers beside the application folder, or supply --output DIR.')
    print(f"{len(selected)} files, {sum(rows[k]['size'] for k in selected):,} bytes", flush=True)
    failures = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(obtain, k, args.output, verify=args.verify): k for k in selected}
        for n, future in enumerate(as_completed(pending), 1):
            key = pending[future]
            try:
                future.result()
                message = 'verified'
            except Exception as exc:
                failures.append(key)
                message = 'failed: ' + str(exc)
            print(f'[{n}/{len(selected)}] {key} {message}', flush=True)
    if failures:
        print('Failed IDs:', ', '.join(failures))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
