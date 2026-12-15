
from collections import defaultdict
import pprint
from loguru import logger
from pathlib import Path

import torch
import numpy as np
import pytorch_lightning as pl
from matplotlib import pyplot as plt
from utils.homographies import batch_h_augumentation
from model import MatchAnyEvents
from model.utils.supervision import compute_supervision_coarse, compute_supervision_fine
from losses.loss import Loss
from .optimizer import build_optimizer, build_scheduler
from utils.metrics import (
    compute_symmetrical_epipolar_errors,
    compute_pose_errors,
    aggregate_metrics
)
from utils.comm import gather, all_gather
from utils.misc import lower_config, flattenList


from torch.profiler import profile

def reparameter(matcher):
    module = matcher.backbone.layer0
    if hasattr(module, 'switch_to_deploy'):
        module.switch_to_deploy()
    for modules in [matcher.backbone.layer1, matcher.backbone.layer2, matcher.backbone.layer3]:
        for module in modules:
            if hasattr(module, 'switch_to_deploy'):
                module.switch_to_deploy()
    for modules in [matcher.fine_preprocess.layer2_outconv2, matcher.fine_preprocess.layer1_outconv2]:
        for module in modules:
            if hasattr(module, 'switch_to_deploy'):
                module.switch_to_deploy()
    return matcher


class PL_MatchAnyEvents(pl.LightningModule):
    def __init__(self, config, pretrained_ckpt=None, profiler=None, dump_dir=None):

        super().__init__()
        # Misc
        self.config = config  # full config
        _config = lower_config(self.config)
        self.cfg = lower_config(_config['mae'])
        self.profiler = profiler #or PassThroughProfiler()
        self.n_vals_plot = max(config.TRAINER.N_VAL_PAIRS_TO_PLOT // config.TRAINER.WORLD_SIZE, 1)

        if _config['mae']['pe']['train_res'] is None:  # training resolution for the RoPE periods
            _config['mae']['pe']['train_res'] = _config['res']

        # without a checkpoint, the ViTs start from DINOv3
        self.matcher = MatchAnyEvents(config=_config['mae'], profiler=self.profiler, init_weight=not pretrained_ckpt)
        self.loss = Loss(_config)

        # Pretrained weights
        if pretrained_ckpt:
            checkpoint = torch.load(pretrained_ckpt, map_location='cpu')
            state_dict = checkpoint.get('state_dict', checkpoint)  # Lightning checkpoint or weights only
            state_dict = {k[len('matcher.'):] if k.startswith('matcher.') else k: v for k, v in state_dict.items()}

            # Print all parameter names
            # for name, param in list(state_dict.items()):
            #     print(name)

            if self.matcher.image_event and not any(k.startswith('image_backbone.') for k in state_dict):
                # image-event model from an event-event checkpoint: the image ViT starts from DINOv3
                missing, unexpected = self.matcher.load_state_dict(state_dict, strict=False)
                assert not unexpected and all(k.startswith(('image_backbone.', 'linear_image.')) for k in missing), \
                    f'{pretrained_ckpt} does not fit: missing {missing}, unexpected {unexpected}'
                self.matcher.init_image_backbone(_config['mae']['image_backbone_init'])
                logger.info(f"Load '{pretrained_ckpt}' (event-event) as pretrained checkpoint, image ViT from DINOv3")
            else:
                self.matcher.load_state_dict(state_dict, strict=True)
                logger.info(f"Load '{pretrained_ckpt}' as pretrained checkpoint")
        

        # Testing
        self.warmup = False
        self.reparameter = False
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event = torch.cuda.Event(enable_timing=True)
        self.total_ms = 0

    def configure_optimizers(self):

        optimizer = build_optimizer(self, self.config)
        total_steps = self.trainer.estimated_stepping_batches if self.config.TRAINER.SCHEDULER == 'WSD' else None
        scheduler = build_scheduler(self.config, optimizer, total_steps)
        return [optimizer], [scheduler]
    

    def optimizer_step(
            self, epoch, batch_idx, optimizer, optimizer_idx,
            optimizer_closure, **kwargs):
            
        # learning rate warm up
        warmup_step = self.config.TRAINER.WARMUP_STEP
        if self.trainer.global_step < warmup_step:
            if self.config.TRAINER.WARMUP_TYPE == 'linear':
                base_lr = self.config.TRAINER.WARMUP_RATIO * self.config.TRAINER.TRUE_LR
                lr = base_lr + \
                    (self.trainer.global_step / self.config.TRAINER.WARMUP_STEP) * \
                    abs(self.config.TRAINER.TRUE_LR - base_lr)
                for pg in optimizer.param_groups:
                    pg['lr'] = lr * pg.get('lr_mult', 1.0)  # TRAINER.BACKBONE_LR_MULT
            elif self.config.TRAINER.WARMUP_TYPE == 'constant':
                pass
            else:
                raise ValueError(f'Unknown lr warm-up strategy: {self.config.TRAINER.WARMUP_TYPE}')

        # update params
        optimizer.step(closure=optimizer_closure)
        optimizer.zero_grad()
    
    def _trainval_inference(self, batch):
        amp_dtype = torch.bfloat16 if self.config.MAE.AMP_DTYPE == 'bf16' else torch.float16

        with self.profiler.profile("Compute coarse supervision"):
            with torch.autocast(enabled=False, device_type='cuda'):
                compute_supervision_coarse(batch, self.config)
        
        with self.profiler.profile("MAE"):
            with torch.autocast(enabled=self.config.MAE.MP, dtype=amp_dtype, device_type='cuda'):
                self.matcher(batch)
        
        with self.profiler.profile("Compute fine supervision"):
            with torch.autocast(enabled=False, device_type='cuda'):
                compute_supervision_fine(batch, self.config, self.logger)
            
        with self.profiler.profile("Compute losses"):
            with torch.autocast(enabled=self.config.MAE.MP, dtype=amp_dtype, device_type='cuda'):
                self.loss(batch)
    
    def _compute_metrics(self, batch):
        compute_symmetrical_epipolar_errors(batch)  # compute epi_errs for each match
        compute_pose_errors(batch, self.config)  # compute R_errs, t_errs, pose_errs for each pair

        rel_pair_names = list(zip(*batch['pair_names']))
        bs = batch['image'].size(0)
        metrics = {
            # to filter duplicate pairs caused by DistributedSampler
            'identifiers': ['#'.join(rel_pair_names[b]) for b in range(bs)],
            'epi_errs': [(batch['epi_errs'].reshape(-1,1))[batch['m_bids'] == b].reshape(-1).cpu().numpy() for b in range(bs)],
            'R_errs': batch['R_errs'],
            't_errs': batch['t_errs'],
            'inliers': batch['inliers'],
            'num_matches': [batch['mconf'].shape[0]], # batch size = 1 only
            }
        ret_dict = {'metrics': metrics}
        return ret_dict #, rel_pair_names
    
    def training_step(self, batch, batch_idx):

        self._trainval_inference(batch)

        # training losses every 100 steps
        if self.trainer.global_rank == 0 and self.global_step % 100 == 0:
            scalars = {'loss': batch['loss'].item(), **{k: float(v) for k, v in batch['loss_scalars'].items()}}
            for k, v in scalars.items():
                self.logger.experiment.add_scalar(f'train/{k}', v, self.global_step)
            lr = self.trainer.optimizers[0].param_groups[0]['lr']
            logger.info(f'epoch {self.current_epoch} step {self.global_step} lr {lr:.3g} '
                        + ' '.join(f'{k} {v:.4f}' for k, v in scalars.items()))

        return {'loss': batch['loss']}

    def training_epoch_end(self, outputs):
        avg_loss = torch.stack([x['loss'] for x in outputs]).mean()
        if self.trainer.global_rank == 0:
            self.logger.experiment.add_scalar(
                'train/avg_loss_on_epoch', avg_loss,
                global_step=self.current_epoch)

    def on_validation_epoch_start(self):
        self.matcher.fine_matching.validate = True

    def validation_step(self, batch, batch_idx):

        

        self._trainval_inference(batch)
        
        ret_dict = self._compute_metrics(batch)
        val_plot_interval = 30
        #val_plot_interval = max(self.trainer.num_val_batches[0] // self.n_vals_plot, 50)

        # if batch_idx % val_plot_interval == 0:
        #     visualize_tb_lightning(self.logger, batch, batch_idx, train=False, scale=self.config.MAE.RESOLUTION[0])


        return {
            **ret_dict,
            'loss_scalars': batch['loss_scalars'],
        }
        
    def validation_epoch_end(self, outputs):
        self.matcher.fine_matching.validate = False
        # handle multiple validation sets
        multi_outputs = [outputs] if not isinstance(outputs[0], (list, tuple)) else outputs
        multi_val_metrics = defaultdict(list)
        
        for valset_idx, outputs in enumerate(multi_outputs):
            # since pl performs sanity_check at the very begining of the training
            cur_epoch = self.trainer.current_epoch
            if not self.trainer.resume_from_checkpoint and self.trainer.sanity_checking:
                cur_epoch = -1

            # 1. loss_scalars: dict of list, on cpu
            _loss_scalars = [o['loss_scalars'] for o in outputs]
            loss_scalars = {k: flattenList(all_gather([_ls[k] for _ls in _loss_scalars])) for k in _loss_scalars[0]}

            # 2. val metrics: dict of list, numpy
            _metrics = [o['metrics'] for o in outputs]
            metrics = {k: flattenList(all_gather(flattenList([_me[k] for _me in _metrics]))) for k in _metrics[0]}
            # NOTE: all ranks need to `aggregate_merics`, but only log at rank-0 
            val_metrics_4tb = aggregate_metrics(metrics, self.config.TRAINER.EPI_ERR_THR, config=self.config)
            for thr in [5, 10, 20]:
                multi_val_metrics[f'auc@{thr}'].append(val_metrics_4tb[f'auc@{thr}'])
            
            # 3. figures
            # _figures = [o['figures'] for o in outputs]
            # figures = {k: flattenList(gather(flattenList([_me[k] for _me in _figures]))) for k in _figures[0]}

            # # tensorboard records only on rank 0
            if self.trainer.global_rank == 0:
                for k, v in loss_scalars.items():
                    mean_v = torch.stack(v).mean()
                    self.logger.experiment.add_scalar(f'val_{valset_idx}/avg_{k}', mean_v, global_step=cur_epoch)

                for k, v in val_metrics_4tb.items():
                    self.logger.experiment.add_scalar(f"metrics_{valset_idx}/{k}", v, global_step=cur_epoch)
                
            #     for k, v in figures.items():
            #         if self.trainer.global_rank == 0:
            #             for plot_idx, fig in enumerate(v):
            #                 self.logger.experiment.add_figure(
            #                     f'val_match_{valset_idx}/{k}/pair-{plot_idx}', fig, cur_epoch, close=True)
            # plt.close('all')

        for thr in [5, 10, 20]:
            # log on all ranks for ModelCheckpoint callback to work properly
            self.log(f'auc@{thr}', torch.tensor(np.mean(multi_val_metrics[f'auc@{thr}'])), sync_dist=True)  # ckpt monitors on this
            # print(f'auc@{thr}', torch.tensor(np.mean(multi_val_metrics[f'auc@{thr}'])))
