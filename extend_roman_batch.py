"""Extend a saved caller selection to a total call count without repeating completed clips."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from batch_roman_bangla import select_clips


def extend_selection(manifest, target_calls):
    existing = manifest['clips']
    old_calls = {row['call'] for row in existing}
    if target_calls <= len(old_calls):
        return manifest
    config = manifest['config']
    candidates, _ = select_clips(Path(config['source']), 0, config['seed'])
    expected = [(row['id'], row['source']) for row in existing]
    if expected != [(row['id'], row['source']) for row in candidates[:len(existing)]]:
        raise ValueError('Source selection changed. Use a new output folder.')
    available = list(dict.fromkeys(row['call'] for row in candidates if row['call'] not in old_calls))
    needed = target_calls - len(old_calls)
    if len(available) < needed:
        raise ValueError(f'Only {len(available)} additional calls have eligible parts')
    chosen = set(available[:needed])
    added = [row for row in candidates if row['call'] in chosen]
    for clip in added:
        clip['sha256'] = hashlib.sha256(Path(clip['source']).read_bytes()).hexdigest()
    return {**manifest, 'clips': [*existing, *added]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--target-calls', required=True, type=int)
    args = parser.parse_args()
    if args.target_calls < 1:
        parser.error('Target calls must be positive')
    lock = args.output / 'running.lock'
    with lock.open('x') as handle:
        handle.write(str(os.getpid()))
    try:
        path = args.output / 'manifest.json'
        original = path.read_bytes()
        updated = extend_selection(json.loads(original), args.target_calls)
        content = json.dumps(updated, ensure_ascii=False, indent=2).encode('utf8')
        if content != original:
            # Keep each previous selection for recovery and replace atomically.
            backup = args.output / ('manifest-' + hashlib.sha256(original).hexdigest()[:12] + '.json')
            backup.write_bytes(original)
            temporary = args.output / 'manifest.tmp'
            temporary.write_bytes(content)
            temporary.replace(path)
        print(json.dumps(dict(calls=len({r['call'] for r in updated['clips']}), clips=len(updated['clips']))))
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
