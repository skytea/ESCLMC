"""ESCLMC and its ablations; backbone freezing is controlled by freeze_backbones."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from backbones import build_backbones, VIT_MEAN, VIT_STD, SOURCES
from common import VARIANTS


def normalize(x):
    return F.normalize(x.float(), dim=1, eps=1e-12)


def prototype_probability(x, positive, negative, return_winners=False):
    d1 = ((x @ normalize(positive).T + 3.) / 4.).clamp(0.5, 1.)
    d0 = ((x @ normalize(negative).T + 3.) / 4.).clamp(0.5, 1.)
    positive_wins = d1 >= d0
    probability = torch.where(positive_wins, d1, 1. - d0).flatten()
    if return_winners:
        return probability, positive_wins.flatten()
    return probability


def patient_aggregates(maps, sizes):
    return torch.stack([torch.stack((part.mean(0), part.max(0).values, part.min(0).values))
                        for part in maps.split(sizes)])


def cosine_logits(x, positive, negative):
    # Label order: 0, 1. Raw cosine scores; no scale, bias, margin or winner gate.
    centers = torch.cat((negative, positive), dim=0)
    return normalize(x) @ normalize(centers).T


class MergeAttention(nn.Module):
    def __init__(self, embedding):
        super().__init__()
        self.conv1 = nn.Conv3d(3, embedding, kernel_size=7, padding=3, bias=False)
        self.relu = nn.ReLU()

    def forward(self, aggregates):
        return self.relu(self.conv1(aggregates))


class ESCLMC(nn.Module):
    def __init__(self, cfg, variant='full', pretrained_dir=None, initialize=True):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f'Unknown variant {variant}; choose {VARIANTS}')
        self.cfg, self.variant = dict(cfg), variant
        self.freeze_backbones = bool(cfg.get('freeze_backbones', False))
        self.use_conv = variant in ('full', 'conv_only', 'linear_softmax', 'cosine_softmax', 'no_ma_10')
        self.use_vit = variant in ('full', 'vit_only', 'linear_softmax', 'cosine_softmax', 'no_ma_10')
        self.use_radio = variant in ('full', 'radio_only', 'linear_softmax', 'cosine_softmax', 'no_ma_10')
        self.VisionTransformer, self.ConvNeXt, visual_dim, conv_dim = build_backbones(
            self.use_vit, self.use_conv, pretrained_dir, initialize)
        dim = cfg['embedding_dim']
        if self.use_vit:
            self.vit_projection = nn.Linear(visual_dim, dim)
            self.register_buffer('vit_mean', torch.tensor(VIT_MEAN).reshape(1, 3, 1, 1))
            self.register_buffer('vit_std', torch.tensor(VIT_STD).reshape(1, 3, 1, 1))
        if self.use_conv:
            self.register_buffer('conv_mean', torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
            self.register_buffer('conv_std', torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))
            if variant == 'no_ma_10':
                self.slice_pool = nn.Linear(10, 1)
                self.conv_projection = nn.Linear(conv_dim, dim)
            else:
                self.merge_attention = MergeAttention(dim)
                self.conv_head = nn.Linear(conv_dim, 1)
                nn.init.trunc_normal_(self.conv_head.weight, std=.02)
                nn.init.zeros_(self.conv_head.bias)
        if self.use_radio:
            self.radio_linear = nn.Sequential(nn.Linear(32, dim), nn.GELU(), nn.Dropout(cfg['dropout']),
                nn.Linear(dim, dim), nn.GELU(), nn.Dropout(cfg['dropout']), nn.Linear(dim, dim), nn.GELU())
        if variant == 'linear_softmax':
            self.classifier = nn.Linear(dim, 2)
        else:
            self.ebed_1 = nn.Parameter(torch.ones(1, dim), requires_grad=True)
            self.ebed_0 = nn.Parameter(-torch.ones(1, dim), requires_grad=True)

        if self.use_vit:
            self.VisionTransformer.requires_grad_(not self.freeze_backbones)

        if self.use_conv:
            self.ConvNeXt.requires_grad_(not self.freeze_backbones)

        self.train(True)

    def train(self, mode=True):
        super().train(mode)

        # Only explicitly frozen backbones stay in eval during head training.
        if self.freeze_backbones and self.use_vit:
            self.VisionTransformer.eval()

        if self.freeze_backbones and self.use_conv:
            self.ConvNeXt.eval()

        return self

    def run_block(self, module, x):
        if self.training and self.cfg['gradient_checkpointing']:
            return checkpoint(module, x, use_reentrant=False, preserve_rng_state=True)
        return module(x)

    def encode_slices(self, images):
        visual, conv_maps = [], []
        for chunk in images.split(self.cfg['backbone_batch_slices']):
            rgb = chunk.float().expand(-1, 3, -1, -1) / 255.
            if self.use_vit:
                # Non-reentrant checkpointing preserves parameter gradients even for uint8 input data.
                visual.append(self.run_block(self.VisionTransformer, (rgb - self.vit_mean) / self.vit_std))
            if self.use_conv:
                x = (rgb - self.conv_mean) / self.conv_std
                for down, stage in zip(self.ConvNeXt.downsample_layers, self.ConvNeXt.stages):
                    x = self.run_block(down, x)
                    for block in stage:
                        x = self.run_block(block, x)
                conv_maps.append(x)
        return (torch.cat(visual) if visual else None, torch.cat(conv_maps) if conv_maps else None)

    def merge_and_pool(self, aggregates):
        merged = self.merge_attention(aggregates)  # B, embedding, channels, H, W
        batch, embedding, channels, _, _ = merged.shape
        pooled = merged.amax(dim=(-2, -1)).reshape(batch * embedding, channels)
        return self.conv_head(self.ConvNeXt.norm(pooled)).reshape(batch, embedding)

    def forward(self, images, sizes, radio):
        branches = []
        if self.use_vit or self.use_conv:
            visual, maps = self.encode_slices(images)
            if self.use_vit:
                slices = self.vit_projection(visual)
                branches.append(torch.stack([part.max(0).values for part in slices.split(sizes)]))
            if self.use_conv:
                if self.variant == 'no_ma_10':
                    slices = maps.amax(dim=(-2, -1))  # B*10, C: spatial max pooling
                    # Dataset guarantees exactly 10 slices for this variant, including its augmented pass.
                    slices = slices.reshape(len(sizes), 10, -1)  # B, 10, C
                    pooled = self.slice_pool(slices.transpose(1, 2)).squeeze(-1)  # B, C
                    conv = self.conv_projection(self.ConvNeXt.norm(pooled))
                else:
                    conv = self.run_block(self.merge_and_pool, patient_aggregates(maps, sizes))
                branches.append(conv)
        if self.use_radio:
            branches.append(self.radio_linear(radio.float()))
        fused = normalize(torch.stack([normalize(branch) for branch in branches]).mean(0))
        if self.variant == 'linear_softmax':
            log_prob = F.log_softmax(self.classifier(fused), dim=1)
            return {'probability': log_prob[:, 1].exp(), 'log_prob': log_prob}
        if self.variant == 'cosine_softmax':
            log_prob = F.log_softmax(cosine_logits(fused, self.ebed_1, self.ebed_0), dim=1)
            # log_softmax + NLL equals cross entropy. Both centers receive gradients.
            return {'probability': log_prob[:, 1].exp(), 'log_prob': log_prob}
        probability, winners = prototype_probability(fused, self.ebed_1, self.ebed_0, return_winners=True)
        return {'probability': probability, 'positive_wins': winners}

    def report(self):
        return {'model_file': 'model.py', 'class': 'ESCLMC', 'variant': self.variant,
                'embedding_dim': self.cfg['embedding_dim'], 'conv_spatial_pool': 'max',
                'vit_patient_pool': 'coordinate-wise max', 'radiomics_features': 32,
                'freeze_backbones': self.freeze_backbones,
                'image_normalization': 'gray repeated to RGB /255; BioMedCLIP for ViT, ImageNet for ConvNeXt',
                'prediction_rule': (self.variant if self.variant in ('linear_softmax', 'cosine_softmax')
                                    else 'hard_winner_cosine_plus3_div4'),
                'trainable_parameters': sum(p.numel() for p in self.parameters() if p.requires_grad),
                'frozen_parameters': sum(p.numel() for p in self.parameters() if not p.requires_grad),
                'checkpoint': 'entire model state_dict', 'pretrained_sources': SOURCES,
                'merge_attention': self.use_conv and self.variant != 'no_ma_10'}


def classification_loss(output, labels):
    if 'log_prob' in output:
        return F.nll_loss(output['log_prob'], labels.long())
    return F.binary_cross_entropy(output['probability'], labels.float())
