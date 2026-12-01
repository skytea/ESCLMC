"""Readable result files. Internal and external test sets ALWAYS remain separate rows."""
from __future__ import annotations
import html
from pathlib import Path
from common import TARGETS, VARIANTS, read_json, write_csv, write_json
from metrics import METRICS

DATASETS = {'internal_test': 'Internal test', 'external_test': 'Independent test'}


def result_row(dataset, result):
    return {'dataset': dataset, 'target': result['target'], 'variant': result['variant'], 'fold': result['fold'],
            'best_epoch': result['best_epoch'], **result['metrics']}


def write_html(path, rows, title):
    fields = ['dataset', 'target', 'variant', 'fold', 'best_epoch', 'n', *METRICS, 'tn', 'fp', 'fn', 'tp', 'loss']
    names = {'dataset': 'Dataset', 'target': 'Target', 'variant': 'Model', 'fold': 'Fold', 'best_epoch': 'Best epoch',
             'n': 'Patients', 'auroc': 'AUROC', 'auprc': 'AUPRC', 'accuracy': 'Accuracy', 'precision': 'Precision',
             'sensitivity': 'Sensitivity', 'specificity': 'Specificity', 'f1': 'F1', 'loss': 'Loss'}
    if any('experiment' in row for row in rows):
        fields.insert(0, 'experiment')
        names['experiment'] = 'Experiment'
    head = ''.join(f'<th>{html.escape(names.get(key, key.upper()))}</th>' for key in fields)
    body = []
    for row in rows:
        cells = []
        for key in fields:
            value = row.get(key)
            if key == 'dataset':
                value = DATASETS[value]
            text = '—' if value is None else (f'{value:.4f}' if isinstance(value, float) else str(value))
            cells.append(f'<td>{html.escape(text)}</td>')
        body.append('<tr>' + ''.join(cells) + '</tr>')
    document = ('<!doctype html><html lang="en"><meta charset="utf-8">'
                f'<title>{html.escape(title)}</title><style>'
                'body{font:15px system-ui,Arial,sans-serif;margin:28px;color:#172536;background:#f6f8fb}'
                'h1{font-size:24px}p{line-height:1.7}table{border-collapse:collapse;background:white;white-space:nowrap}'
                'td,th{padding:10px 12px;border:1px solid #dce3eb;text-align:right}'
                'th{background:#173a59;color:white}td:first-child{text-align:left}tr:nth-child(even){background:#edf5fa}'
                '.scroll{overflow:auto}</style>'
                f'<h1>{html.escape(title)}</h1>'
                '<p>The best validation checkpoint is evaluated separately on the internal and optional independent test sets. '
                'AUPRC is average precision; positive predictions use p&gt;0.5. AUROC is unavailable for single-class sets.</p>'
                f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
                '<p>Per-patient predictions are saved separately for each dataset. Keep these local files private.</p></html>')
    Path(path).write_text(document, encoding='utf-8')


def write_fold_report(directory):
    directory = Path(directory)
    results = {name: read_json(directory / f'{name}_metrics.json') for name in DATASETS
               if (directory / f'{name}_metrics.json').exists()}
    rows = [result_row(name, result) for name, result in results.items()]
    write_json(directory / 'test_results.json', results)
    write_csv(directory / 'test_results.csv', rows)
    write_html(directory / 'test_results.html', rows, 'Best checkpoint test results')
    return rows


def write_run_report(run_dir):
    rows = []
    for target in TARGETS:
        for variant in VARIANTS:
            for fold in range(1, 6):
                directory = Path(run_dir) / target / variant / f'fold_{fold}'
                for dataset in DATASETS:
                    path = directory / f'{dataset}_metrics.json'
                    if path.exists():
                        rows.append(result_row(dataset, read_json(path)))
    if rows:
        write_csv(Path(run_dir) / 'test_results_all.csv', rows)
        write_html(Path(run_dir) / 'test_results_all.html', rows, 'Test results by task and fold')
    return rows
