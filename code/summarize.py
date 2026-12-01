"""Fold mean/sample SD and pooled out-of-fold metrics are reported separately."""
from __future__ import annotations
import argparse
import csv
import numpy as np
from common import ROOT, TARGETS, VARIANTS, read_json, write_csv, write_json
from metrics import METRICS, classification_metrics
from test_reports import write_run_report


def summarize(run_dir):
    fold_rows, summary_rows, pooled_rows = [], [], []
    for target in TARGETS:
        for variant in VARIANTS:
            found, predictions = [], []
            for fold in range(1, 6):
                folder = run_dir / target / variant / f'fold_{fold}'
                path = folder / 'internal_test_metrics.json'
                if not path.exists():
                    continue
                result = read_json(path)
                row = {'target': target, 'variant': variant, 'fold': fold, 'best_epoch': result['best_epoch'], **result['metrics']}
                fold_rows.append(row)
                found.append(row)
                with (folder / 'internal_test_predictions.csv').open(encoding='utf-8-sig', newline='') as f:
                    predictions.extend(dict(row, fold=fold) for row in csv.DictReader(f))
            if not found:
                continue
            entry = {'target': target, 'variant': variant, 'completed_folds': len(found)}
            for name in METRICS:
                values = [row[name] for row in found if row[name] is not None]
                entry[name + '_mean'] = float(np.mean(values)) if values else None
                entry[name + '_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
                entry[name + '_valid_folds'] = len(values)
            summary_rows.append(entry)
            metrics = classification_metrics([int(row['label']) for row in predictions],
                                             [float(row['probability']) for row in predictions])
            pooled_rows.append({'target': target, 'variant': variant, 'completed_folds': len(found), **metrics})
            write_csv(run_dir / target / variant / 'oof_predictions.csv', predictions)
    if fold_rows:
        write_csv(run_dir / 'fold_metrics.csv', fold_rows)
        write_csv(run_dir / 'summary_mean_sd.csv', summary_rows)
        write_csv(run_dir / 'pooled_oof_metrics.csv', pooled_rows)
    write_json(run_dir / 'summary.json', {'folds': fold_rows, 'mean_sample_sd': summary_rows, 'pooled_oof': pooled_rows})
    all_rows = write_run_report(run_dir)
    external_rows = [row for row in all_rows if row['dataset'] == 'external_test']
    if external_rows:
        write_csv(run_dir / 'external_fold_metrics.csv', external_rows)
        external_summary = []
        for target in TARGETS:
            for variant in VARIANTS:
                group = [r for r in external_rows if r['target'] == target and r['variant'] == variant]
                if not group:
                    continue
                entry = {'target': target, 'variant': variant, 'completed_folds': len(group)}
                for name in METRICS:
                    values = [r[name] for r in group if r[name] is not None]
                    entry[name + '_mean'] = float(np.mean(values)) if values else None
                    entry[name + '_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
                external_summary.append(entry)
        write_csv(run_dir / 'external_summary_mean_sd.csv', external_summary)
        # Repeated evaluation of the same external cohort is not a pooled OOF cohort.
    print(f'Summary: {run_dir} ({len(fold_rows)} completed fits)', flush=True)
    return summary_rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', default='main')
    args = parser.parse_args()
    summarize(ROOT / 'runs' / args.run_name)
