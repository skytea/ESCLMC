"""Prepare an authorized local manifest and ordinary, rotating five-fold splits."""
from __future__ import annotations
import argparse
from collections import Counter
from sklearn.model_selection import KFold
from common import load_config, project_path, read_json, read_manifest, write_json


def make_splits(ids, seed=42):
    groups = [[ids[int(i)] for i in test] for _, test in
              KFold(n_splits=5, shuffle=True, random_state=seed).split(ids)]
    return {str(i + 1): {'train': [sid for j, group in enumerate(groups)
                                  if j not in (i, (i + 1) % 5) for sid in group],
                         'validation': groups[(i + 1) % 5], 'test': groups[i]}
            for i in range(5)}


def check_splits(splits, ids):
    """Check membership, not model settings; saved splits are never silently changed."""
    universe = set(ids)
    for split in splits.values():
        flat = [sid for name in ('train', 'validation', 'test') for sid in split[name]]
        if len(flat) != len(set(flat)) or set(flat) != universe:
            raise ValueError('Each split must assign every record exactly once to train/validation/test')


def prepare(cfg, rebuild=False):
    out = project_path(cfg['data']['prepared'])
    if (out / 'records.json').exists() and (out / 'splits.json').exists() and not rebuild:
        print(f'Using prepared data and saved five folds: {out}', flush=True)
        return out
    data = read_manifest(cfg['data']['manifest'])
    ids = [row['id'] for row in data['records']]
    if len(ids) != len(set(ids)):
        raise ValueError('Record IDs must be unique patient/sample IDs, not slice IDs')
    split_path = cfg['data'].get('splits')
    splits = read_json(project_path(split_path)) if split_path else make_splits(ids, cfg['seed'])
    check_splits(splits, ids)
    write_json(out / 'records.json', data)
    write_json(out / 'splits.json', splits)
    write_json(out / 'summary.json', {
        'total': len(ids), 'sources': dict(Counter(r.get('source', 'real') for r in data['records'])),
        'folds': {fold: {part: len(values) for part, values in split.items()}
                  for fold, split in splits.items()}})
    print(f'Prepared {len(ids)} samples and saved five folds: {out}', flush=True)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--rebuild', action='store_true', help='Re-read your manifest and explicitly replace prepared files')
    args = parser.parse_args()
    prepare(load_config(args.config), args.rebuild)
