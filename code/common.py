"""Shared utilities for local research runs."""
from __future__ import annotations
import csv
import hashlib
import json
import os
import random
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('ESCLMC_ROOT', CODE_DIR.parent)).resolve()
TARGETS = ('PCR', 'OS', 'PFS')
VARIANTS = ('full', 'conv_only', 'vit_only', 'radio_only', 'linear_softmax', 'no_ma_10', 'cosine_softmax')


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_json(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return json.load(f)


def read_manifest(path):
    """Image paths are relative to the manifest, not the caller's current directory."""
    path = project_path(path).resolve()
    data = read_json(path)
    for row in data['records']:
        row['images'] = [str(p if p.is_absolute() else path.parent / p)
                         for p in map(Path, row.get('images', []))]
    return data


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_config(path=None):
    return read_json(path or CODE_DIR / 'config.json')


def derived_seed(*values):
    # Only short sample IDs/epoch numbers, never image/weight file hashing.
    return int.from_bytes(hashlib.blake2s('|'.join(map(str, values)).encode(), digest_size=4).digest(), 'little')


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def rng_state():
    import numpy as np
    import torch
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def save_checkpoint(path, state):
    import torch
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def read_checkpoint(path):
    import torch
    # Resume files contain optimizer/RNG objects: only load your own trusted checkpoints.
    return torch.load(path, map_location='cpu', weights_only=False)
