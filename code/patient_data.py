"""Patient packing with shared Bernoulli slice selections for sampler and dataset."""
from __future__ import annotations
import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler, DataLoader
from common import derived_seed, project_path


def keep_indices(count, rng, drop_ratio):
    if not 0 <= drop_ratio < 1:
        raise ValueError('slice_drop_ratio must be in [0, 1); probability 1 keeps no slices')
    selected = rng.random_sample(count) >= drop_ratio
    while not selected.any():
        selected = rng.random_sample(count) >= drop_ratio
    return np.flatnonzero(selected).tolist()


def resample_ten(indices):
    return [indices[int(i)] for i in np.rint(np.linspace(0, len(indices) - 1, 10)).astype(int)]


def black_rectangles(images, rng, strength):
    result = np.array(images, copy=True)
    if strength == 0:
        return result
    if not 0 <= strength <= 1:
        raise ValueError('noise_strength (black rectangle size) must be in [0, 1]')
    height, width = result.shape[-2:]
    for image in result:
        h = rng.randint(max(1, round(height * .2 * strength)), max(1, round(height * .6 * strength)) + 1)
        w = rng.randint(max(1, round(width * .2 * strength)), max(1, round(width * .6 * strength)) + 1)
        top, left = rng.randint(0, height - h + 1), rng.randint(0, width - w + 1)
        image[..., top:top + h, left:left + w] = 0
    return result


def random_mask(images, rng, size=2, number=64 * 64 * 2, flip=False):
    """Legacy random-patch attenuation for a [slices, height, width] uint8 stack."""
    result = np.asarray(images, dtype=np.float32).copy()
    height, width = result.shape[-2:]
    for _ in range(number):
        top = rng.randint(0, height)
        left = rng.randint(0, width)
        factor = rng.random_sample()
        result[..., top:top + size, left:left + size] *= factor
    # Rotation is explicit, not a hidden side effect of disabling patch masking.
    if flip:
        result = result[..., ::-1, ::-1]
    return np.clip(result, 0, 255).astype(images.dtype)


def apply_image_mask(images, rng, cfg):
    if cfg['mask_method'] == 'random_mask':
        return random_mask(images, rng, cfg['random_mask_size'], cfg['random_mask_number'],
                           flip=cfg.get('random_mask_flip', False))
    return black_rectangles(images, rng, cfg['noise_strength'])


class PatientDataset(Dataset):
    def __init__(self, records, target, cfg, variant, seed=42):
        self.records, self.target, self.cfg, self.variant, self.seed = records, target, cfg, variant, seed
        self.images = []
        self.sizes = []
        for row in records:
            if variant == 'radio_only':
                self.images.append(None)
                self.sizes.append(0)
                continue
            slices = []
            for path in row['images'][:cfg['max_slices_per_patient']]:
                with Image.open(project_path(path)) as image:
                    array = np.asarray(image.convert('L'), dtype=np.uint8)
                    if array.shape != (224, 224):
                        raise ValueError(f'{path}: expected 224x224, got {array.shape}')
                    slices.append(array)
            self.images.append(np.stack(slices))
            self.sizes.append(len(slices))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, key):
        index, selected, epoch, augmented = key
        row = self.records[index]
        radio = np.asarray(row['features'][self.target], dtype=np.float32).copy()
        rng = np.random.RandomState(derived_seed(self.seed, 'appearance', epoch, row['id']))
        if self.variant == 'radio_only':
            images = torch.empty((0, 1, 224, 224), dtype=torch.uint8)
        else:
            array = self.images[index][list(selected)]
            if augmented:
                array = apply_image_mask(array, rng, self.cfg)
            images = torch.from_numpy(np.ascontiguousarray(array)).unsqueeze(1)
        if augmented:
            # Same patient/epoch augmentation regardless of DataLoader worker or resume order.
            radio *= rng.random_sample(radio.shape) < self.cfg['radio_keep_probability']
        return images, torch.from_numpy(radio), row['labels'][self.target], row['id']


class PatientBatchSampler(Sampler):
    def __init__(self, dataset, max_patients, max_slices, shuffle):
        self.dataset, self.max_patients, self.max_slices, self.shuffle = dataset, max_patients, max_slices, shuffle
        if max_patients < 1 or max_slices < 1:
            raise ValueError('Patient and slice batch budgets must be positive')
        self.set_pass(0, False)

    def set_pass(self, epoch, augmented):
        self.epoch, self.augmented = epoch, augmented
        self.selected = []
        for row, count in zip(self.dataset.records, self.dataset.sizes):
            indices = list(range(count))
            if count and augmented:
                rng = np.random.RandomState(derived_seed(self.dataset.seed, 'drop', epoch, row['id']))
                indices = keep_indices(count, rng, self.dataset.cfg['slice_drop_ratio'])
            if self.dataset.variant == 'no_ma_10':
                indices = resample_ten(indices)
            self.selected.append(tuple(indices))

    def batches(self):
        order = list(range(len(self.dataset)))
        if self.shuffle:
            random.Random(derived_seed(self.dataset.seed, 'order', self.epoch, self.augmented)).shuffle(order)
        batch, total = [], 0
        for index in order:
            size = len(self.selected[index])
            if batch and (len(batch) >= self.max_patients or total + size > self.max_slices):
                yield batch
                batch, total = [], 0
            # A patient larger than the budget remains intact in a singleton batch.
            batch.append((index, self.selected[index], self.epoch, self.augmented))
            total += size
        if batch:
            yield batch

    def __iter__(self):
        return iter(self.batches())

    def __len__(self):
        return sum(1 for _ in self.batches())


def collate_patients(rows):
    images, radio, labels, ids = zip(*rows)
    return {'images': torch.cat(images), 'sizes': [len(x) for x in images],
            'radio': torch.stack(radio), 'labels': torch.tensor(labels, dtype=torch.float32), 'ids': list(ids)}


def make_loader(records, target, cfg, variant, shuffle=False):
    dataset = PatientDataset(records, target, cfg['input'], variant, cfg['seed'])
    training = cfg['training']
    sampler = PatientBatchSampler(dataset, training['batch_patients'], training['batch_slice_budget'], shuffle)
    workers = training['workers']
    kwargs = dict(num_workers=workers, pin_memory=training['device'].startswith('cuda'),
                  persistent_workers=workers > 0, generator=torch.Generator().manual_seed(cfg['seed']))
    if workers:
        kwargs['prefetch_factor'] = 2
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_patients, **kwargs)
