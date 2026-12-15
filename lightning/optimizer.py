import math

import torch
from torch.optim.lr_scheduler import MultiStepLR, CosineAnnealingLR, ExponentialLR, LambdaLR


def is_backbone(name):
    """Parameters from DINOv3: the event ViT except its patch embedding, and the image ViT."""
    name = name.removeprefix('matcher.')
    return (name.startswith('event_backbone.vits14.') and not name.startswith('event_backbone.vits14.patch_embed.')) \
        or name.startswith('image_backbone.vits14.')


def build_optimizer(model, config):
    name = config.TRAINER.OPTIMIZER
    lr = config.TRAINER.TRUE_LR

    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=config.TRAINER.ADAM_DECAY)
    elif name == "adamw":
        # weight decay on weight matrices and conv kernels only (no biases, norms, LayerScale or tokens), as in ViT fine-tuning.
        # The DINOv3 ViTs train at TRAINER.BACKBONE_LR_MULT x the LR ('lr_mult', used by the warm-up), 0 freezes them
        mult = config.TRAINER.BACKBONE_LR_MULT
        groups = {}
        for n, p in model.named_parameters():
            backbone = is_backbone(n)
            if backbone and mult == 0:
                p.requires_grad_(False)
            if not p.requires_grad:
                continue
            exempt = p.ndim <= 1 or n.rsplit('.', 1)[-1] in ('cls_token', 'storage_tokens', 'mask_token')
            groups.setdefault((backbone, exempt), []).append(p)
        return torch.optim.AdamW(
            [{'params': ps, 'weight_decay': 0.0 if exempt else config.TRAINER.ADAMW_DECAY,
              'lr': lr * (mult if backbone else 1.0), 'lr_mult': mult if backbone else 1.0}
             for (backbone, exempt), ps in sorted(groups.items())], lr=lr)
    else:
        raise ValueError(f"TRAINER.OPTIMIZER = {name} is not a valid optimizer!")


def wsd_factor(step, total_steps, decay_frac):
    """WSD: 1 until the last decay_frac of total_steps, then a cosine from 1 down to 0 over them."""
    decay_start = round(total_steps * (1 - decay_frac))
    if step < decay_start:
        return 1.0
    return 0.5 * (1 + math.cos(math.pi * min(step - decay_start, total_steps - decay_start) / (total_steps - decay_start)))


def build_scheduler(config, optimizer, total_steps=None):
    """
    total_steps: the run's optimizer steps (trainer.estimated_stepping_batches), for 'WSD'
    Returns:
        scheduler (dict):{
            'scheduler': lr_scheduler,
            'interval': 'step',  # or 'epoch'
            'monitor': 'val_f1', (optional)
            'frequency': x, (optional)
        }
    """
    scheduler = {'interval': config.TRAINER.SCHEDULER_INTERVAL}
    name = config.TRAINER.SCHEDULER

    if name == 'MultiStepLR':
        scheduler.update(
            {'scheduler': MultiStepLR(optimizer, config.TRAINER.MSLR_MILESTONES, gamma=config.TRAINER.MSLR_GAMMA)})
    elif name == 'CosineAnnealing':
        scheduler.update(
            {'scheduler': CosineAnnealingLR(optimizer, config.TRAINER.COSA_TMAX)})
    elif name == 'ExponentialLR':
        scheduler.update(
            {'scheduler': ExponentialLR(optimizer, config.TRAINER.ELR_GAMMA)})
    elif name == 'WSD':
        # warm-up, stable, then cosine decay; stepped per optimizer step
        assert config.TRAINER.SCHEDULER_INTERVAL == 'step', 'WSD needs TRAINER.SCHEDULER_INTERVAL step'
        decay_frac = config.TRAINER.WSD_DECAY_FRAC
        scheduler.update(
            {'scheduler': LambdaLR(optimizer, lambda step: wsd_factor(step, total_steps, decay_frac))})
    else:
        raise NotImplementedError()

    return scheduler
