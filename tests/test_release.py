"""Fast offline safeguards for the published model and benchmark package."""
import hashlib
import json
from pathlib import Path

import pytest
from scripts.restore_models import restore
from scripts.paired import sample


def test_restore_checks_before_copy_and_preserves_local_models(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path('docs').mkdir()
    root = Path('Models')
    root.mkdir()
    digest = hashlib.sha256(b'weights').hexdigest()
    target = Path('outputs/runs/demo/best.pt')
    Path('docs/MODEL-SHA256.txt').write_text(f'{digest}  {target.as_posix()}\n')
    (root / 'demo.pt').write_bytes(b'bad')
    with pytest.raises(ValueError):
        restore(root)
    assert not target.exists()
    (root / 'demo.pt').write_bytes(b'weights')
    restore(root)
    restore(root)
    assert target.read_bytes() == b'weights'
    target.write_bytes(b'new training')
    with pytest.raises(FileExistsError):
        restore(root)
    assert target.read_bytes() == b'new training'


def test_balanced_sample_excludes_gray():
    labels = [0, 0, 1, 1, 2, 2]
    assert sample(labels, [0, 3, 4]) == [1, 2, 5]


def test_published_benchmark_alignment():
    root = Path(__file__).resolve().parents[1] / 'outputs'
    def read(name):
        return json.loads((root / name).read_text(encoding='utf-8'))
    ids = read('paired/indices.json')
    assert len(ids) == len(set(ids)) == 200
    assert set(ids).isdisjoint(read('verified/data_audit.json')['test']['gray'])
    assert ids == [r['index'] for r in read('paired/blip.json')]
    for name in ['paired/color.json', 'paired/caption.json']:
        assert all(row['n_images'] == 200 for row in read(name).values())
    for name in ['cub_cpu_transformer', 'cub_cpu_lstm_attention']:
        assert read(f'runs/{name}/config.json')['config']['model']['freeze_encoder'] is True
        assert read(f'runs/{name}/summary.json')['test']['n_images'] == 5794
