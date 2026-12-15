import torch
import numpy as np
from tqdm import tqdm
import argparse
import math
import time
import sys
import os
sys.path.append('./')
os.environ["TORCH_USE_CUDA_DSA"] = "1"

import pytorch_lightning as pl
from lightning.pl_data import MatchingDataModule
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_only
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.plugins import NativeMixedPrecisionPlugin

from config.default import get_cfg_defaults
from lightning.lightning_model import PL_MatchAnyEvents
from utils.profiler import build_profiler
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        '--exp', type=str, default='exp')
    parser.add_argument(
        '--root_dir', type=str, default='')
    parser.add_argument(
        '--mega_dir', type=str, default='')
    parser.add_argument(
        '--test_seq', type=str, default=None)
    parser.add_argument(
        '--train_event', type=bool, default=False)
    parser.add_argument(
        '--log_dir', type=str, default='.log')
    parser.add_argument(
        '--ckpt_path', type=str, default=None)
    parser.add_argument(
        '--resume', type=str, default=None,
        help='a Lightning .ckpt of this training (e.g. checkpoints/last.ckpt) to continue from')
    parser.add_argument(
        '--batch_size', type=int, default=2, help='batch_size per gpu')
    parser.add_argument(
        '--lr', type=float, default=None,
        help='TRAINER.CANONICAL_LR, the LR at batch 64, scaled by batch/64')
    parser.add_argument(
        '--backbone_lr_mult', type=float, default=None,
        help='TRAINER.BACKBONE_LR_MULT: LR of the pretrained ViTs relative to the rest; 0 freezes them')
    parser.add_argument(
        '--epoch', type=int, default=45, help='max number of epochs')
    parser.add_argument(
        '--val_check_interval', type=float, default=1.0,
        help='validate (and save last.ckpt) this often, as a fraction of a training epoch')
    parser.add_argument(
        '--num_workers', type=int, default=16)
    parser.add_argument(
        '--num_nodes', type=int, default=1)
    parser.add_argument(
        '--num_gpus', type=int, default=1)
    parser.add_argument(
        '--viz_iter', type=int, default=1000)
    parser.add_argument(
        '--profiler_name', type=str, default=None,
        help='options: [inference, pytorch], or leave it unset')
    parser.add_argument(
        '--train_mega', type=bool, default=False)
    parser.add_argument(
        '--finetune', action='store_true')
    parser.add_argument(
        '--disable_mp', action='store_true', help='disable mixed-precision training')
    parser.add_argument(
        '--image_event', action='store_true',
        help='image-event matching (MAE.IMAGE_EVENT): view 0 a grey frame, view 1 events')
    parser.add_argument(
        '--val_pairs', type=int, default=1500,
        help='validate on a fixed random subset of this many test pairs (0: all)')
    
    parser.add_argument(
        '--debug', action='store_true', help='debug')

    return parser.parse_args()

def print_model_parameters(model, model_name="Model"):
    print(f"Parameters for {model_name}:")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params}")
    print(f"Trainable parameters: {trainable_params}")
    print("=" * 50)

def main():
    args = parse_args()
    config = get_cfg_defaults()
    pl.seed_everything(config.TRAINER.SEED)

    # local_rank = int(os.environ["LOCAL_RANK"])
    # torch.cuda.set_device(local_rank)

    print(f"Rank: {os.environ.get('RANK')}, Local Rank: {os.environ.get('LOCAL_RANK')}, GPU: {torch.cuda.current_device()}")

    if config.TRAINER.SCHEDULER == 'CosineAnnealing':
        config.TRAINER.COSA_TMAX = args.epoch  # the cosine spans the run
    if args.lr is not None:
        config.TRAINER.CANONICAL_LR = args.lr
    if args.backbone_lr_mult is not None:
        config.TRAINER.BACKBONE_LR_MULT = args.backbone_lr_mult
    _n_gpus = args.num_gpus
    config.TRAINER.WORLD_SIZE = _n_gpus * args.num_nodes
    config.TRAINER.TRUE_BATCH_SIZE = config.TRAINER.WORLD_SIZE * args.batch_size
    _scaling = config.TRAINER.TRUE_BATCH_SIZE / config.TRAINER.CANONICAL_BS
    config.TRAINER.SCALING = _scaling
    config.TRAINER.TRUE_LR = config.TRAINER.CANONICAL_LR * _scaling
    config.TRAINER.WARMUP_STEP = math.floor(config.TRAINER.WARMUP_STEP / _scaling)
    train_data = 'default'
    if args.train_event:
        config.MAE.TRAIN_DATA = 'event'
        train_data = 'events'
    if args.image_event:
        # train_data 'default': view 0 is the grey frame, view 1 the events
        assert not args.train_event, '--image_event and --train_event are exclusive'
        config.MAE.IMAGE_EVENT = True
    
    if args.finetune:
        config.MAE.FINETUNE = True

    assert config.MAE.AMP_DTYPE in ('bf16', 'fp16'), f'MAE.AMP_DTYPE {config.MAE.AMP_DTYPE}: bf16 or fp16'
    precision = 'bf16' if config.MAE.AMP_DTYPE == 'bf16' else 16
    if args.disable_mp:
        precision = 32
        config.MAE.MP = False
        config.MAE.HALF = False
        config.MAE.EST.MP = False
        config.MAE.EST.HALF = False
    profiler = build_profiler(args.profiler_name)
    model = PL_MatchAnyEvents(config, 
                     pretrained_ckpt=args.ckpt_path, 
                     profiler=profiler)
    # model.configure_optimizers()

    # print_model_parameters(model, 'Training Model')
    def count_trainable_params(module):
        return sum(p.numel() for p in module.parameters() if p.requires_grad)

    def print_submodule_params(model):
        for name, submodule in model.named_children():  # or use named_modules() for all nested
            num_params = count_trainable_params(submodule)
            print(f"{name}: {num_params} trainable parameters")


    print_submodule_params(model.matcher)


    data_module = MatchingDataModule(args, train_data, config)

    start_time = time.strftime("%Y-%m-%d-%H-%M", time.localtime())
    log_dir = '%s/%s' % (args.log_dir, start_time)
    logger = TensorBoardLogger(save_dir=log_dir, name=args.exp, default_hp_metric=False)
    ckpt_dir = Path(logger.log_dir) / 'checkpoints'

    ckpt_callback = ModelCheckpoint(monitor='auc@10', verbose=True, save_top_k=2, mode='max',
                                    save_last=True,  # for --resume
                                    dirpath=str(ckpt_dir),
                                    filename='{epoch}-{step}-{auc@5:.3f}-{auc@10:.3f}-{auc@20:.3f}')
    lr_monitor = LearningRateMonitor(logging_interval='step')
    callbacks = [lr_monitor]
    callbacks.append(ckpt_callback)

    # def grad_stride_hook(name, param):
    #     def hook(grad):
    #         if grad is None:
    #             return
    #         if grad.stride() != param.stride():
    #             print(f"[Stride mismatch] {name}: param.stride={param.stride()}, grad.stride={grad.stride()}")
    #         return grad
    #     return hook

    # for name, p in model.named_parameters():
    #     if p.requires_grad:
    #         p.register_hook(grad_stride_hook(name, p))
    # for name, p in model.matcher.event_backbone.dpt_head.named_parameters():
    #     print(name, p.is_contiguous())
    strategy = DDPStrategy(find_unused_parameters=True) if args.debug else None

    trainer = pl.Trainer.from_argparse_args(
        args,
        accelerator="gpu",
        devices = args.num_gpus,
        strategy=strategy,
        num_nodes=args.num_nodes,
        precision=precision,
        num_sanity_val_steps=10, 
        # plugins=[NativeMixedPrecisionPlugin()],
        sync_batchnorm=config.TRAINER.WORLD_SIZE > 0,
        gradient_clip_val=config.TRAINER.GRADIENT_CLIPPING,
        callbacks=callbacks,
        logger=logger,
        max_epochs=args.epoch,
        log_every_n_steps=args.viz_iter,
        val_check_interval=args.val_check_interval,

        check_val_every_n_epoch=1,
        # detect_anomaly=True, 
        #replace_sampler_ddp=False,  # use custom sampler
        # reload_dataloaders_every_epoch=False,  # avoid repeated samples!
        profiler=profiler)
    
    trainer.fit(model, datamodule=data_module, ckpt_path=args.resume)

if __name__ == '__main__':
    main()
