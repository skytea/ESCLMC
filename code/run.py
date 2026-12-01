"""Select one/multiple folds, targets and variants; each job is a separate sequential process."""
from __future__ import annotations
import argparse
import os
import subprocess
import sys
from common import CODE_DIR, ROOT, TARGETS, VARIANTS, load_config, project_path, read_json, write_json


def selected(value, choices, upper=False):
    if value.lower() == 'all':
        return list(choices)
    items = [item.strip().upper() if upper else item.strip() for item in value.split(',')]
    bad = [item for item in items if item not in choices]
    if bad:
        raise ValueError(f'Unknown selection {bad}; options: {", ".join(choices)} or all')
    return list(dict.fromkeys(items))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folds', default='1', help='1, 1,3, or all')
    parser.add_argument('--targets', default='PCR', help='PCR,OS,PFS or all')
    parser.add_argument('--variants', default='full', help=','.join(VARIANTS) + ' or all')
    parser.add_argument('--experiments', help='Supplementary groups: dim64,dim128,dim512,real_only; all selects these four')
    parser.add_argument('--run-name', default='main', help='Output group under runs; use a new name for a new experiment')
    parser.add_argument('--config', default=str(CODE_DIR / 'config.json'))
    parser.add_argument('--restart', action='store_true', help='Explicitly restart selected jobs from official initialization')
    parser.add_argument('--test-only', action='store_true', help='Load each existing best.pt; separately rerun internal and external tests, without training')
    parser.add_argument('--job', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    folds = selected(args.folds, ('1', '2', '3', '4', '5'))
    targets = selected(args.targets, TARGETS, upper=True)
    variants = selected(args.variants, VARIANTS)
    cfg = load_config(args.config)
    if args.experiments:
        from experiments import EXPERIMENTS, run_experiments
        names = selected(args.experiments, tuple(EXPERIMENTS))
        run_experiments(args, cfg, names, folds, targets, variants, ROOT, CODE_DIR)
        return
    prepared = project_path(cfg['data']['prepared'])
    if args.job:
        from training import train_one
        fold, target, variant = int(folds[0]), targets[0], variants[0]
        directory = ROOT / 'runs' / args.run_name / target / variant / f'fold_{fold}'
        train_one(cfg, read_json(prepared / 'records.json'), read_json(prepared / 'splits.json')[str(fold)],
                  target, variant, fold, directory, args.restart, args.test_only)
        return
    from filelock import FileLock
    from prepare_data import prepare
    from summarize import summarize
    run_dir = ROOT / 'runs' / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    # Only a live-process lock: it releases on exit/crash, and never compares configurations.
    with FileLock(str(run_dir / '.running.lock'), timeout=0):
        prepare(cfg)
        write_json(run_dir / 'latest_launch.json', vars(args))
        count = len(folds) * len(targets) * len(variants)
        print(f'{count} sequential fits; saved common folds; config={args.config}; output={run_dir}', flush=True)
        done = 0
        for target in targets:
            for variant in variants:
                for fold in folds:
                    done += 1
                    print(f'\n=== Job {done}/{count}: {target} / {variant} / fold {fold} ===', flush=True)
                    command = [sys.executable, '-u', str(CODE_DIR / 'run.py'), '--job', '--folds', fold,
                               '--targets', target, '--variants', variant, '--run-name', args.run_name,
                               '--config', str(os.path.abspath(args.config))]
                    if args.restart:
                        command.append('--restart')
                    if args.test_only:
                        command.append('--test-only')
                    subprocess.run(command, check=True)
                    summarize(run_dir)
        print('All selected experiments completed.', flush=True)


if __name__ == '__main__':
    main()
