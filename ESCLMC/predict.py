"""One patient: CT -> nnU-Net masks -> fixed radiomics -> ESCLMC prediction."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import SimpleITK as sitk
import torch

APP_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = APP_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / 'code'))
from model import ESCLMC
from patient_data import resample_ten


def numeric_key(path):
    return tuple((0, int(x)) if x.isdigit() else (1, x.lower())
                 for x in re.split(r'(\d+)', path.name))


def input_files(source, work):
    if source.is_file():
        extracted = work / 'extracted'
        extracted.mkdir()
        with zipfile.ZipFile(source) as archive:
            # Uploaded archives must not write outside the temporary directory.
            for member in archive.infolist():
                destination = (extracted / member.filename).resolve()
                if extracted.resolve() not in destination.parents:
                    raise ValueError('ZIP contains a path outside its extraction directory')
            archive.extractall(extracted)
        source = extracted
    files = [p for p in source.rglob('*') if p.is_file()
             and not any(part.startswith('.') or part == '__MACOSX' for part in p.relative_to(source).parts)]
    pngs = [p for p in files if p.suffix.lower() == '.png']
    files = pngs or [p for p in files if p.suffix.lower() in ('.dcm', '.dicom', '')]
    if not files:
        raise ValueError('Input must contain one patient\'s PNG slices or single-frame DICOM slices')
    if len({p.parent for p in files}) != 1:
        raise ValueError('Supply one patient and one CT series per run, without mask folders')
    return sorted(files, key=numeric_key), bool(pngs)


def prepare_images(files, png_input, destination):
    destination.mkdir()
    images = []
    for i, path in enumerate(files):
        if png_input:
            with Image.open(path) as image:
                array = np.asarray(image.convert('L'), dtype=np.uint8)
            if array.shape != (224, 224):
                raise ValueError('PNG inputs must already be preprocessed to 224 x 224')
        else:
            array = np.squeeze(sitk.GetArrayFromImage(sitk.ReadImage(str(path))))
            if array.shape != (512, 512):
                raise ValueError('DICOM input must use single-frame 512 x 512 slices')
            # Same intensity scaling and central crop as the original public script.
            array = array.astype(np.float64)
            low, high = array.min(), array.max()
            array = ((array - low) / (high - low if high > low else 1.) * 255.).astype(np.uint8)
            array = array[144:368, 144:368]
        Image.fromarray(array).save(destination / f'ES_{i:04d}_0000.png')
        images.append(array)
    return images


def segmentation(image_dir, mask_dir, work, device):
    env = os.environ.copy()
    env['nnUNet_results'] = str(PROJECT_ROOT / 'nnUNet' / 'nnUNet_results')
    env['nnUNet_raw'] = str(work / 'nnUNet_raw')
    env['nnUNet_preprocessed'] = str(work / 'nnUNet_preprocessed')
    # nnU-Net 2.5.1 restores metadata from the trusted bundled checkpoints.
    # PyTorch 2.6+ otherwise defaults its legacy torch.load calls to weights_only.
    env['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
    for key in ('nnUNet_raw', 'nnUNet_preprocessed'):
        Path(env[key]).mkdir()
    # Use this interpreter, not an nnU-Net executable from a different environment.
    entry = 'from nnunetv2.inference.predict_from_raw_data import predict_entry_point; predict_entry_point()'
    subprocess.run([sys.executable, '-c', entry, '-d', 'Dataset001_esophagus',
                    '-i', str(image_dir), '-o', str(mask_dir), '-f', '0', '1', '2', '3', '4',
                    '-tr', 'nnUNetTrainer', '-c', '2d', '-p', 'nnUNetPlans',
                    '-chk', 'checkpoint_final.pth', '-device', device], env=env, check=True)


def get_radiomics(images, mask_dir, target, feature_names):
    from radiomics import featureextractor
    config = APP_ROOT / 'radiomics_config'
    feature_file, scaler_file = {'PCR': ('pcr_feature.txt', 's1.pkl'),
                                 'OS': ('os_feature.txt', 's2.pkl'),
                                 'PFS': ('pfs_feature.txt', 's3.pkl')}[target]
    names = (config / feature_file).read_text(encoding='utf-8-sig').strip().split('\t')
    if names != feature_names:
        raise ValueError('Checkpoint feature order does not match the fixed radiomics configuration')
    masks = []
    for i in range(len(images)):
        with Image.open(mask_dir / f'ES_{i:04d}.png') as mask:
            masks.append((np.asarray(mask.convert('L')) > 0).astype(np.uint8))
    image = sitk.GetImageFromArray(np.stack(images))
    mask = sitk.GetImageFromArray(np.stack(masks))
    extractor = featureextractor.RadiomicsFeatureExtractor(
        binWidth=25, resampledPixelSpacing=None, interpolator=sitk.sitkBSpline,
        geometryTolerance=10000)
    extractor.enableAllImageTypes()
    extractor.enableImageTypeByName('LoG', customArgs={'sigma': [1., 2., 3., 4., 5.]})
    extractor.enableAllFeatures()
    values = extractor.execute(image, mask, label=1)
    # Load only the supplied, trusted standardizer; do not fit anything at inference.
    with (config / scaler_file).open('rb') as f:
        scaler = pickle.load(f)
    radio = scaler.transform(np.asarray([[values[name] for name in names]], dtype=np.float64))
    if not np.isfinite(radio).all():
        raise ValueError('Non-finite radiomics values; inspect the CT slices and segmentation')
    return torch.from_numpy(radio.astype(np.float32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='One patient: ZIP or directory of CT slices')
    parser.add_argument('--checkpoint', type=Path, default=APP_ROOT / 'best.pt')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    cfg, target = saved['config'], saved['target']
    # Segmentation runs first; the classification network is not held on the GPU yet.
    temp_root = APP_ROOT / 'temp_run'
    temp_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='patient_', dir=temp_root) as folder:
        work = Path(folder)
        files, png_input = input_files(args.input.resolve(), work)
        images = prepare_images(files, png_input, work / 'images')
        print('Segmenting CT slices...', flush=True)
        segmentation(work / 'images', work / 'masks', work, args.device)
        print('Extracting and standardizing radiomics...', flush=True)
        radio = get_radiomics(images, work / 'masks', target, saved['feature_names'])
        # Match training: filename-string order, then the first at most 16 slices.
        indices = sorted(range(len(files)), key=lambda i: files[i].name)[:cfg['input']['max_slices_per_patient']]
        if saved['variant'] == 'no_ma_10':
            indices = resample_ten(indices)
        batch = torch.from_numpy(np.stack([images[i] for i in indices])).unsqueeze(1)
        model = ESCLMC(cfg['model'], saved['variant'], initialize=False)
        model.load_state_dict(saved['state_dict'], strict=True)
        model.to(args.device).eval()
        # The shared model applies /255 and backbone normalization internally.
        with torch.inference_mode():
            probability = model(batch.to(args.device), [len(indices)], radio.to(args.device))['probability'].item()
        print(json.dumps({'target': target, 'probability': probability, 'prediction': int(probability > .5)}, indent=2))


if __name__ == '__main__':
    main()
