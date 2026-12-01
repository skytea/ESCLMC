"""Supplementary experiments reuse the existing trainer, data and saved folds."""
import copy
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from common import read_json, write_json, write_csv
from metrics import METRICS
from test_reports import write_run_report, write_html

EXPERIMENTS = {'dim64': 64, 'dim128': 128, 'dim512': 512, 'real_only': 256}


def experiment_config(base, name):
    cfg = copy.deepcopy(base)
    cfg['model']['embedding_dim'] = EXPERIMENTS[name]
    cfg['data']['real_only'] = name == 'real_only'
    cfg['experiment'] = name
    return cfg


def real_only_split(data, split):
    # Retain assignment and ordering; do not resample/rebalance or modify saved splits.
    real_ids = {r['id'] for r in data['records']
                if r.get('source', r['id'].split(':', 1)[0]) == 'real'}
    return {part: [sid for sid in ids if sid in real_ids] for part, ids in split.items()}


def split_counts(data, split):
    by_id = {r['id']: r for r in data['records']}
    return {part: dict(n=len(ids), sources=dict(Counter(by_id[s].get('source', s.split(':', 1)[0]) for s in ids)))
            for part, ids in split.items()}


def summarize_experiments(directory):
    directory = Path(directory)
    rows = []
    for name in EXPERIMENTS:
        folder = directory / name
        if folder.is_dir():
            rows.extend(dict(experiment=name, **row) for row in write_run_report(folder))
    if not rows:
        return []
    write_csv(directory / 'test_results_all.csv', rows)
    write_html(directory / 'test_results_all.html', rows, 'Embedding dimensions and real-only experiments')
    groups = defaultdict(list)
    for row in rows:
        groups[(row['experiment'], row['dataset'], row['target'], row['variant'])].append(row)
    means = []
    for (experiment, dataset, target, variant), group in groups.items():
        item = dict(experiment=experiment, dataset=dataset, target=target, variant=variant, completed_folds=len(group))
        for metric in METRICS:
            values = [r[metric] for r in group if r[metric] is not None]
            item[metric + '_mean'] = statistics.mean(values) if values else None
            item[metric + '_sd'] = statistics.stdev(values) if len(values) > 1 else None
            item[metric + '_valid_folds'] = len(values)
        means.append(item)
    write_csv(directory / 'summary_mean_sd.csv', means)
    write_json(directory / 'summary.json', dict(folds=rows, mean_sample_sd=means))
    return rows


def run_experiments(args, cfg, names, folds, targets, variants, root, code_dir):
    from filelock import FileLock
    directory = Path(root) / 'runs' / args.run_name
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / '.running.lock'), timeout=0):
        write_json(directory / 'latest_launch.json', vars(args))
        count = len(names) * len(folds) * len(targets) * len(variants)
        print(f'Supplementary experiments: {names}; {count} sequential fits.', flush=True)
        for name in names:
            effective = experiment_config(cfg, name)
            config_path = directory / name / 'launch_config.json'
            write_json(config_path, effective)
            print(f'\n=== {name}: embedding={effective["model"]["embedding_dim"]}, '
                  f'real_only={effective["data"]["real_only"]} ===', flush=True)
            command = [sys.executable, '-u', str(Path(code_dir) / 'run.py'),
                       '--folds', ','.join(folds), '--targets', ','.join(targets),
                       '--variants', ','.join(variants), '--run-name', f'{args.run_name}/{name}',
                       '--config', str(config_path.resolve())]
            if args.restart:
                command.append('--restart')
            if args.test_only:
                command.append('--test-only')
            try:
                # Same process group: the existing stop/auto-shutdown scripts cover every child.
                subprocess.run(command, check=True)
            finally:
                summarize_experiments(directory)
        print(f'Supplementary experiments finished: {directory / "test_results_all.html"}', flush=True)
