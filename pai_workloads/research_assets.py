"""Prepare immutable, checksummed research inputs before opening a DAQ run."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
from pathlib import Path
import urllib.request
import zipfile

DATASETS = {
    'qa': ('rajpurkar/squad', None, 'validation'),
    'summary': ('FiscalNote/billsum', None, 'test'),
    'code': ('google-research-datasets/mbpp', 'full', 'test'),
}
MODELS = {'qwen': 'Qwen/Qwen2.5-7B-Instruct', 'embedding': 'intfloat/e5-small-v2'}
ELECTRICITY = 'https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


def prepare(root: Path):
    """Resolve upstream revisions ONCE. Keep original downloads and a lock file."""
    if (root / 'assets.lock.json').exists():
        verify(root)
        return
    from huggingface_hub import HfApi, snapshot_download
    from datasets import load_dataset
    import numpy as np
    import pandas as pd
    import torch
    from torchvision.datasets import CIFAR10
    from torchvision.models import resnet18, ResNet18_Weights
    root.mkdir(parents=True, exist_ok=True)
    api = HfApi(); lock = {'schema': 1, 'sources': {}, 'files': {}, 'models': {}}
    for family, (repo, config, split) in DATASETS.items():
        revision = api.dataset_info(repo).sha
        ds = load_dataset(repo, config, split=split, revision=revision, cache_dir=str(root/'hf'/'datasets'))
        path = root / f'{family}.jsonl'
        with path.open('w') as out:
            for i, row in enumerate(ds):
                out.write(json.dumps(dict(row, source_index=i)) + '\n')
        lock['sources'][family] = {'repository': repo, 'revision': revision, 'config': config, 'split': split,
                                   'rows': len(ds), 'license_note': 'Retain upstream attribution/license when publishing.'}
    for key, repo in MODELS.items():
        revision = api.model_info(repo).sha
        local = snapshot_download(repo, revision=revision, cache_dir=str(root/'hf'/'hub'))
        link = root / 'models' / key
        link.parent.mkdir(exist_ok=True)
        if link.is_symlink(): link.unlink()
        link.symlink_to(local, target_is_directory=True)
        lock['models'][key] = {'repository': repo, 'revision': revision, 'path': local}
    for split in ('train', 'test'):
        ds = CIFAR10(str(root / 'originals'), train=split == 'train', download=True)
        np.save(root / f'cifar_{split}_images.npy', ds.data)
        np.save(root / f'cifar_{split}_labels.npy', np.array(ds.targets))
    # ImageNet weights are used for a frozen representation; fit a CIFAR head
    # during preparation, rather than pretending ImageNet classes are CIFAR labels.
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    torch.save(model.state_dict(), root / 'resnet18-imagenet.pt')
    lock['sources']['vision'] = {'dataset': 'CIFAR-10', 'weights': 'ResNet18_Weights.IMAGENET1K_V1',
                                 'url': ResNet18_Weights.IMAGENET1K_V1.url}
    archive = root / 'originals' / 'electricity.zip'
    if not archive.exists():
        urllib.request.urlretrieve(ELECTRICITY, archive)
    with zipfile.ZipFile(archive) as z:
        name = next(n for n in z.namelist() if n.endswith('.txt') and not n.startswith('__MACOSX'))
        with z.open(name) as f:
            frame = pd.read_csv(f, sep=';', decimal=',', index_col=0, parse_dates=True)
    # Provider clock labels are kept naive; do not invent UTC alignment around DST.
    hourly = frame.resample('h').mean().loc['2012':'2014']
    if hourly.isna().any().any(): raise ValueError('Electricity has missing hourly observations')
    values = hourly.to_numpy(dtype='float32')
    np.save(root / 'electricity.npy', values)
    (root / 'electricity_times.json').write_text(json.dumps([str(t) for t in hourly.index]))
    lock['sources']['electricity'] = {'url': ELECTRICITY, 'license': 'CC BY 4.0',
        'units': 'hourly mean kW, as recorded', 'clock': 'provider local labels; no UTC/DST inference',
        'train': '2012', 'validation': '2013', 'test': '2014', 'sha256_original': digest(archive)}
    for path in sorted(root.iterdir()):
        if path.is_file() and path.name != 'assets.lock.json': lock['files'][path.name] = digest(path)
    lock['packages'] = {}
    for package in ('torch', 'torchvision', 'transformers', 'datasets', 'numpy', 'pandas'):
        lock['packages'][package] = importlib.metadata.version(package)
    # Include model weight digests, not only a directory pointer.
    for spec in lock['models'].values():
        spec['files'] = {str(p.relative_to(spec['path'])): digest(p)
                         for p in Path(spec['path']).rglob('*') if p.is_file()}
    write_json(root / 'assets.lock.json', lock)
    verify(root)


def verify(root):
    lock = json.loads((root / 'assets.lock.json').read_text())
    for name, expected in lock['files'].items():
        if digest(root / name) != expected: raise ValueError(f'Asset checksum mismatch: {name}')
    for spec in lock['models'].values():
        for name, expected in spec['files'].items():
            if digest(Path(spec['path']) / name) != expected: raise ValueError(f'Model checksum mismatch: {name}')
    return lock
