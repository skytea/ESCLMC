"""One augmented training pass per epoch, validation selection, then restored-best testing."""
from __future__ import annotations
import json
import time
from pathlib import Path
import torch
from common import (cpu_state, project_path, read_checkpoint, read_manifest, restore_rng,
                    rng_state, save_checkpoint, seed_all, write_csv, write_json)
from model import ESCLMC, classification_loss
from patient_data import make_loader
from metrics import classification_metrics
from test_reports import write_fold_report


def skip_inactive_prototype_updates(model, output):
    """Adam skips momentum AND weight decay when a parameter's grad is None.

    A batch may select both centers; then both receive their usual updates.
    Preserve momentum history for the next batch that actually selects the center.
    """
    winners = output.get('positive_wins')
    if winners is None:  # Softmax variants have no hard winner; keep all gradients.
        return
    if not winners.any().item():
        model.ebed_1.grad = None
    if winners.all().item():
        model.ebed_0.grad = None


def run_pass(model, loader, cfg, optimizer=None, name='eval'):
    training = optimizer is not None
    model.train(training)  # False switches Dropout etc. to evaluation mode.
    labels, probabilities, predictions = [], [], []
    total_loss = 0.
    device = cfg['training']['device']
    every = cfg['training'].get('log_every_batches', 10)
    for step, batch in enumerate(loader, 1):
        if training:
            optimizer.zero_grad(set_to_none=True)
        images = batch['images'].to(device, non_blocking=True)
        radio = batch['radio'].to(device, non_blocking=True)
        y = batch['labels'].to(device, non_blocking=True)
        # Intentionally FP32, with no autocast / GradScaler.
        with torch.set_grad_enabled(training):
            output = model(images, batch['sizes'], radio)
            loss = classification_loss(output, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'{name}: non-finite loss at batch {step}')
            if training:
                loss.backward()
                if cfg['training'].get('skip_inactive_prototype_updates', True):
                    skip_inactive_prototype_updates(model, output)
                optimizer.step()
        probability = output['probability'].detach().cpu().tolist()
        batch_y = batch['labels'].int().tolist()
        total_loss += float(loss.detach()) * len(batch_y)
        probabilities.extend(probability)
        labels.extend(batch_y)
        predictions.extend({'patient_id': sid, 'label': label, 'probability': p, 'prediction': int(p > .5)}
                           for sid, label, p in zip(batch['ids'], batch_y, probability))
        if every and (step == 1 or step % every == 0 or step == len(loader)):
            print(f'  {name}: batch {step}/{len(loader)}, patients {len(labels)}/{len(loader.dataset)}, '
                  f'loss={float(loss.detach()):.5f}', flush=True)
    metrics = classification_metrics(labels, probabilities)
    metrics['loss'] = total_loss / len(labels)
    return metrics, predictions


def trim_uncommitted_log(path, last_epoch):
    if Path(path).exists():
        rows = []
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue  # An interrupted final line is not a completed epoch.
            if item['epoch'] <= last_epoch:
                rows.append(item)
        Path(path).write_text(''.join(json.dumps(item) + '\n' for item in rows), encoding='utf-8')


def best_from_last(state):
    return {key: state[key] for key in ('state_dict', 'config', 'variant', 'target', 'fold',
                                       'epoch', 'feature_names', 'validation', 'validation_predictions')}


def fit(model, train_data, val_data, cfg, directory, metadata, resume_state=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    params = cfg['training']
    optimizer = torch.optim.Adam(model.parameters(), lr=params['learning_rate'], weight_decay=params['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=params['lr_factor'], patience=params['lr_patience'],
        threshold=params['early_stop_min_delta'], threshold_mode='abs', min_lr=params['min_learning_rate'])
    epoch, best_epoch, bad_epochs = 0, 0, 0
    best_loss = stop_reference = float('inf')
    if resume_state is not None:
        model.load_state_dict(resume_state['state_dict'])
        optimizer.load_state_dict(resume_state['optimizer'])
        scheduler.load_state_dict(resume_state['scheduler'])
        old_cfg = resume_state['config']['training']
        for group in optimizer.param_groups:
            if old_cfg['learning_rate'] != params['learning_rate']:
                group['lr'] = params['learning_rate']
            group['weight_decay'] = params['weight_decay']
        scheduler.factor, scheduler.patience = params['lr_factor'], params['lr_patience']
        scheduler.threshold = params['early_stop_min_delta']
        scheduler.min_lrs = [params['min_learning_rate']] * len(optimizer.param_groups)
        epoch, best_epoch = resume_state['epoch'], resume_state['best_epoch']
        best_loss, stop_reference, bad_epochs = (resume_state[k] for k in ('best_loss', 'stop_reference', 'bad_epochs'))
        if resume_state['epoch_is_best']:
            save_checkpoint(directory / 'best.pt', best_from_last(resume_state))
            write_json(directory / 'best_validation.json', {'epoch': epoch, 'metrics': resume_state['validation']})
            write_csv(directory / 'best_validation_predictions.csv', resume_state['validation_predictions'])
        restore_rng(resume_state['rng'])
        trim_uncommitted_log(directory / 'epochs.jsonl', epoch)
        print(f'Resuming after epoch {epoch}; current config controls learning rate/batch/early stop.', flush=True)
    resume_state = None
    while epoch < params['max_epochs'] and not (epoch >= params['min_epochs'] and bad_epochs >= params['patience']):
        epoch += 1
        started = time.monotonic()
        if params['device'].startswith('cuda'):
            torch.cuda.reset_peak_memory_stats()
        print(f'\nEpoch {epoch}/{params["max_epochs"]}: augmented update -> validation', flush=True)
        train_data.batch_sampler.set_pass(epoch, True)
        augmented, _ = run_pass(model, train_data, cfg, optimizer, 'augmented_train')
        plain = None
        val, val_predictions = run_pass(model, val_data, cfg, name='validation')
        improved = val['loss'] < best_loss
        if improved:
            best_loss, best_epoch = val['loss'], epoch
        if val['loss'] < stop_reference - params['early_stop_min_delta']:
            stop_reference, bad_epochs = val['loss'], 0
        else:
            bad_epochs += 1

        scheduler.step(val['loss'])
        snapshot = cpu_state(model)  # An independent snapshot of ALL model parameters and buffers.
        state = dict(metadata, state_dict=snapshot, config=cfg, epoch=epoch, validation=val,
                     validation_predictions=val_predictions, optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), rng=rng_state(), best_loss=best_loss, best_epoch=best_epoch,
                     stop_reference=stop_reference, bad_epochs=bad_epochs, epoch_is_best=improved)
        save_checkpoint(directory / 'last.pt', state)
        if improved:
            save_checkpoint(directory / 'best.pt', best_from_last(state))
            write_json(directory / 'best_validation.json', {'epoch': epoch, 'metrics': val})
            write_csv(directory / 'best_validation_predictions.csv', val_predictions)
        del snapshot, state
        row = {'epoch': epoch, 'augmented_train': augmented, 'plain_train': plain, 'validation': val,
               'best_epoch': best_epoch, 'best_val_loss': best_loss, 'early_stop_bad_epochs': bad_epochs,
               'learning_rate': optimizer.param_groups[0]['lr'], 'seconds': time.monotonic() - started}
        if params['device'].startswith('cuda'):
            row['peak_cuda_memory_mib'] = torch.cuda.max_memory_allocated() / 1024 ** 2
        with (directory / 'epochs.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, allow_nan=False) + '\n')
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
    complete = {'last_epoch': epoch, 'best_epoch': best_epoch, 'best_val_loss': best_loss,
                'stop_reason': 'early_stop' if epoch < params['max_epochs'] else 'max_epochs'}
    write_json(directory / 'training_complete.json', complete)
    return complete


def evaluate_checkpoint(checkpoint, records, directory, current_cfg=None, prefix='internal_test', model=None):
    saved_cfg = checkpoint['config']
    cfg = dict(saved_cfg, training=dict(saved_cfg['training']))
    # Evaluation retains the checkpoint input policy, but can use the current device/batch/workers.
    if current_cfg:
        for key in ('device', 'workers', 'batch_patients', 'batch_slice_budget', 'log_every_batches'):
            cfg['training'][key] = current_cfg['training'][key]
    if model is None:
        model = ESCLMC(saved_cfg['model'], checkpoint['variant'], initialize=False)
    model.load_state_dict(checkpoint['state_dict'])
    model.to(cfg['training']['device'])
    data = make_loader(records, checkpoint['target'], cfg, checkpoint['variant'])
    metrics, predictions = run_pass(model, data, cfg, name=prefix)
    result = {'target': checkpoint['target'], 'variant': checkpoint['variant'], 'fold': checkpoint['fold'],
              'best_epoch': checkpoint['epoch'], 'metrics': metrics}
    write_json(Path(directory) / f'{prefix}_metrics.json', result)
    write_csv(Path(directory) / f'{prefix}_predictions.csv', predictions)
    print(f'{prefix.upper()}: {json.dumps(result)}', flush=True)
    return result


def clear_for_restart(directory):
    # --restart is explicit. Remove only this run's generated outputs, never data/initial weights.
    names = ('best.pt', 'last.pt', 'training_complete.json', 'epochs.jsonl', 'best_validation.json',
             'best_validation_predictions.csv', 'internal_test_metrics.json', 'internal_test_predictions.csv',
             'external_test_metrics.json', 'external_test_predictions.csv',
             'test_results.html', 'test_results.csv', 'test_results.json')
    removed = []
    for name in names:
        path = directory / name
        if path.exists():
            path.unlink()
            removed.append(name)
    if removed:
        print(f'Restart requested: replaced previous outputs in {directory}: {", ".join(removed)}', flush=True)


def evaluate_two_tests(best, internal_records, external_data, directory, cfg, force=False):
    """Two independent passes of the same best model; never concatenate the datasets."""
    directory = Path(directory)
    if external_data is not None and external_data['feature_names'][best['target']] != best['feature_names']:
        raise ValueError('External radiomics feature order must match the checkpoint target\'s 32 inputs')
    datasets = [('internal_test', internal_records)]
    if external_data is not None:
        datasets.append(('external_test', external_data['records']))
    pending = [(name, records) for name, records in datasets
               if force or not (directory / f'{name}_metrics.json').exists()]
    if pending:
        model = ESCLMC(best['config']['model'], best['variant'], initialize=False)
        for name, records in pending:
            print(f'\n=== Best epoch {best["epoch"]}: separate {name} evaluation ({len(records)} patients) ===', flush=True)
            evaluate_checkpoint(best, records, directory, cfg, prefix=name, model=model)
        del model
    write_fold_report(directory)
    print(f'Test results: {directory / "test_results.html"}', flush=True)


def train_one(cfg, data, split, target, variant, fold, directory, restart=False, test_only=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if cfg.get('data', {}).get('real_only', False):
        from experiments import real_only_split, split_counts
        original_split = split
        split = real_only_split(data, split)
        write_json(directory / 'split.json', split)
        counts = dict(original=split_counts(data, original_split), used=split_counts(data, split))
        write_json(directory / 'cohort_counts.json', counts)
        print(f'Real-only split (original membership retained): {counts["used"]}', flush=True)
    if restart and not test_only:
        clear_for_restart(directory)
    internal_done = (directory / 'internal_test_metrics.json').exists()
    external_path = cfg.get('external_test_manifest')
    external_done = not external_path or (directory / 'external_test_metrics.json').exists()
    if internal_done and external_done and not test_only:
        write_fold_report(directory)
        print(f'Already complete: {directory}. To retrain use --restart or a new --run-name.', flush=True)
        return
    external_data = read_manifest(external_path) if external_path else None
    seed_all(cfg['seed'])
    by_id = {row['id']: row for row in data['records']}
    # No Test loader or Test forward is constructed until fitting/model selection has ended.
    if not test_only and not (directory / 'training_complete.json').exists():
        last = directory / 'last.pt'
        resume_state = read_checkpoint(last) if last.exists() else None
        model = ESCLMC(
            cfg['model'],
            variant,
            project_path(cfg['pretrained_dir']),
            initialize=(
                    resume_state is None
                    and cfg.get("initialize_pretrained", False)
            ),
        )
        model.to(cfg['training']['device'])
        print(f'Model entry: {Path(__file__).with_name("model.py")}; fold={fold}, target={target}, variant={variant}', flush=True)
        report = model.report()
        print(f'Parameters: {report["trainable_parameters"]:,} trainable, {report["frozen_parameters"]:,} frozen; '
              f'embedding={cfg["model"]["embedding_dim"]}; FP32; ConvNeXt spatial MAX; ViT slice MAX', flush=True)
        write_json(directory / 'model_info.json', report)
        write_json(directory / 'config.json', cfg)
        write_json(directory / 'split.json', split)
        metadata = {'target': target, 'variant': variant, 'fold': fold, 'feature_names': data['feature_names'][target]}
        write_json(directory / 'feature_names.json', metadata['feature_names'])
        print('Reading Train/Validation PNGs into uint8 RAM cache...', flush=True)
        train_data = make_loader([by_id[sid] for sid in split['train']], target, cfg, variant, shuffle=True)
        val_data = make_loader([by_id[sid] for sid in split['validation']], target, cfg, variant)
        fit(model, train_data, val_data, cfg, directory, metadata, resume_state)
        del resume_state, train_data, val_data, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    best = read_checkpoint(directory / 'best.pt')
    evaluate_two_tests(best, [by_id[sid] for sid in split['test']], external_data, directory, cfg, force=test_only)
    if not cfg['training']['keep_last'] and (directory / 'last.pt').exists():
        (directory / 'last.pt').unlink()
        print('Completed: removed last.pt optimizer snapshot to save space; full best.pt is retained.', flush=True)
