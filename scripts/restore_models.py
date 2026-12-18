"""Install verified Team 20 weights without overwriting a different checkpoint."""
import argparse
import hashlib
import shutil
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def restore(root):
    plan = []
    for line in Path('docs/MODEL-SHA256.txt').read_text().splitlines():
        expected, rel = line.split()
        target = Path(rel)
        name = target.parent.name
        source = root / ('caption_lstm/best.pt' if name == 'caption_lstm' else name + '.pt')
        if target.exists():
            if digest(target) == expected:
                print('Verified', target)
                continue
            if target.stat().st_size > 512 or not target.read_bytes().startswith(b'version https://git-lfs.github.com/spec/v1'):
                raise FileExistsError(f'Different checkpoint at {target}')
        if not source.is_file() or digest(source) != expected:
            raise ValueError(f'Missing or incorrect model file: {source}')
        plan.append((source, target, expected))
    for source, target, expected in plan:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix('.pt.partial')
        with source.open('rb') as r, tmp.open('xb') as w:
            shutil.copyfileobj(r, w)
        if digest(tmp) != expected:
            raise ValueError(f'Copy verification failed: {tmp}')
        tmp.replace(target)
        print('Installed', target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', type=Path, help='Extracted Google Drive Models folder')
    restore(parser.parse_args().models)
