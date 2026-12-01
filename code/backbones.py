"""Backbone definitions/loaders only. Patient fusion and all variants live in model.py.

ConvNeXt block/key layout follows facebookresearch/ConvNeXt and the existing project.
Weights are read locally; evaluating a full checkpoint needs no initial weight files.
"""
# ConvNeXt: Copyright (c) Meta Platforms, Inc. and affiliates.
# See ConvNeXt_LICENSE.txt for the MIT license.
from __future__ import annotations
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

VISION_CONFIG = {'timm_model_name': 'vit_base_patch16_224', 'timm_model_pretrained': False,
                 'timm_pool': '', 'timm_proj': 'linear', 'image_size': 224}
VIT_MEAN = [.48145466, .4578275, .40821073]
VIT_STD = [.26862954, .26130258, .27577711]
SOURCES = {
    'biomedclip': 'microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
    'biomedclip_revision': '9f341de24bfb00180f1b847274256e9b65a3a32e',
    'convnext': 'https://dl.fbaipublicfiles.com/convnext/convnext_base_1k_224_ema.pth'}


class LayerNorm(nn.Module):
    def __init__(self, channels, channels_first=False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.channels_first = channels_first

    def forward(self, x):
        if not self.channels_first:
            return F.layer_norm(x, (len(self.weight),), self.weight, self.bias, 1e-6)
        mean = x.mean(1, keepdim=True)
        variance = (x - mean).pow(2).mean(1, keepdim=True)
        return self.weight[:, None, None] * (x - mean) / (variance + 1e-6).sqrt() + self.bias[:, None, None]


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.dwconv = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = LayerNorm(channels)
        self.pwconv1 = nn.Linear(channels, channels * 4)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(channels * 4, channels)
        self.gamma = nn.Parameter(1e-6 * torch.ones(channels))

    def forward(self, x):
        shortcut = x
        x = self.dwconv(x).permute(0, 2, 3, 1)
        x = self.gamma * self.pwconv2(self.act(self.pwconv1(self.norm(x))))
        return shortcut + x.permute(0, 3, 1, 2)


class ConvNeXtBase(nn.Module):
    def __init__(self):
        super().__init__()
        dims, depths = [128, 256, 512, 1024], [3, 3, 27, 3]
        self.downsample_layers = nn.ModuleList([
            nn.Sequential(nn.Conv2d(3, dims[0], 4, stride=4), LayerNorm(dims[0], channels_first=True))])
        for i in range(3):
            self.downsample_layers.append(nn.Sequential(LayerNorm(dims[i], channels_first=True),
                                                        nn.Conv2d(dims[i], dims[i + 1], 2, stride=2)))
        self.stages = nn.ModuleList([nn.Sequential(*[ConvNeXtBlock(dim) for _ in range(depth)])
                                    for dim, depth in zip(dims, depths)])
        self.norm = nn.LayerNorm(1024, eps=1e-6)
        # Happens BEFORE loading any pretrained state; loaded weights are never reinitialized.
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(module.weight, std=.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def load_visual(visual, path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    saved = saved.get('state_dict', saved)
    saved = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in saved.items()}
    visual.load_state_dict({k[len('visual.'):]: v for k, v in saved.items() if k.startswith('visual.')})


def load_convnext(convnext, path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    saved = saved.get('model', saved)
    # Discard only the original ImageNet 1000-class head. All backbone keys load strictly.
    convnext.load_state_dict({k: v for k, v in saved.items() if not k.startswith('head.')})


def build_backbones(use_vit, use_conv, pretrained_dir=None, initialize=True):
    visual, convnext = None, None
    if use_vit:
        from open_clip.model import _build_vision_tower
        visual = _build_vision_tower(512, dict(VISION_CONFIG)).float()
        if initialize:
            print('Loading local BioMedCLIP visual weights...', flush=True)
            load_visual(visual, Path(pretrained_dir) / 'open_clip_pytorch_model.bin')
    if use_conv:
        convnext = ConvNeXtBase().float()
        if initialize:
            print('Loading local ConvNeXt-Base ImageNet weights...', flush=True)
            load_convnext(convnext, Path(pretrained_dir) / 'convnext_base_1k_224_ema.pth')
    return visual, convnext, 512, 1024
