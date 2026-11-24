import logging
import math
import sys
from typing import Iterable

import torch

import src.engine.misc as misc
from src.engine.cos_lr_scheduler import adjust_learning_rate  # TODO

from src.datasets import denormalize
from contextlib import nullcontext

logger = logging.getLogger(__name__)

CONSOLE_METERS = ["combined_loss", "lr"]  # shown in the short console progress line


def update_evaluators(evaluator_list, data_dict, output_dict, metric_logger=None):
    """Feed one batch to every evaluator.

    - pixel-level: inpainting images only (masks with both tampered and authentic pixels).
      A real image has no tampered pixel (pixel F1 always 0) and a text-to-image one is all
      tampered (trivial), so both would distort the localization score.
    - image-level: the probability, not the 0/1 prediction, so AUC can rank the scores;
      the other image metrics threshold at 0.5 themselves.
    - source-level: as before; unknown-generator images (-100) are skipped inside the evaluators.

    Per-image results (pixel metrics) are added to metric_logger as (sum, image count):
    SmoothedValue.update adds `value` to the total and `n` to the count, so global_avg is the
    per-image mean.
    """
    inpaint_index = misc.partial_mask_index(data_dict['mask'])
    inpaint_count = int(inpaint_index.sum().item())

    for evaluator in evaluator_list:
        res = None
        sample_count = 1
        if "pixel" in evaluator.name.lower():
            if 'mask' in data_dict and 'pred_mask' in output_dict and inpaint_count > 0:
                shape_mask = None
                if 'shape_mask' in data_dict:
                    shape_mask = data_dict['shape_mask'][inpaint_index]
                res = evaluator.batch_update(predict=output_dict['pred_mask'][inpaint_index],
                                             mask=data_dict['mask'][inpaint_index],
                                             shape_mask=shape_mask)
                sample_count = inpaint_count
        elif "image" in evaluator.name.lower():
            if 'label' in data_dict and 'pred_label_prob' in output_dict:
                res = evaluator.batch_update(predict_label=output_dict['pred_label_prob'],
                                             label=data_dict['label'])
        #[NEW] handle source-attribution metrics
        elif "source" in evaluator.name.lower():
            if 'source_label' in data_dict and 'pred_source' in output_dict:
                res = evaluator.batch_update(predict_label=output_dict['pred_source'],
                                             label=data_dict['source_label'])

        if res is not None and metric_logger is not None:
            if isinstance(res, torch.Tensor):
                val = res.float().sum().item()
            else:
                val = res
            metric_logger.update(_n=sample_count, **{evaluator.name: val})


def train_one_epoch(model: torch.nn.Module,
                    data_loader: Iterable,
                    optimizer: torch.optim.Optimizer,
                    device: torch.device,
                    epoch: int,
                    loss_scaler,
                    log_writer=None,
                    log_per_epoch_count=20,
                    args=None,
                    evaluator_list=None,  # <--- [NEW] 1. accept the evaluator_list argument
                    step_recorder=None):
    """Train one epoch.

    Args:
        step_recorder (callable | None): called every args.log_freq steps with a dict
            (epoch, step, lr, every loss, grad norm); script/train.py writes it to steps.csv.
    """

    model.train(True)

    # if the backbone is frozen, force eval() so BN running mean/var are not updated
    module_to_check = model.module if hasattr(model, 'module') else model
    if not any(p.requires_grad for p in module_to_check.convnext.parameters()):
        module_to_check.convnext.eval()
    if not any(p.requires_grad for p in module_to_check.segformer.parameters()):
        module_to_check.segformer.eval()

    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = args.log_freq  # full line to the log file every N steps
    last_grad_norm = None

    # <--- [NEW] 2. clear evaluator caches before each epoch
    if evaluator_list is not None:
        for evaluator in evaluator_list:
            evaluator.recovery()

    amp_placeholder = torch.cuda.amp.autocast() if args.if_not_amp else nullcontext()

    accum_iter = args.accum_iter

    optimizer.zero_grad()

    if log_writer is not None:
        logger.debug('log_dir: {}'.format(log_writer.log_dir))

    total_step = len(data_loader)
    log_period = total_step / log_per_epoch_count
    # Start training
    progress = metric_logger.log_every(data_loader, print_freq, header,
                                       console_freq=args.console_freq, console_meters=CONSOLE_METERS)
    for data_iter_step, data_dict in enumerate(progress):

        # move to device
        for key in data_dict.keys():
            if isinstance(data_dict[key], torch.Tensor):
                data_dict[key] = data_dict[key].to(device)

        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        torch.cuda.synchronize()

        with amp_placeholder:
            # with torch.autograd.profiler.profile(use_cuda=True) as prof:
            output_dict = model(**data_dict,
                                if_predcit_label=args.if_predict_label,
                                disable_source_loss = args.disable_source_loss
                                )
            # print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
            loss = output_dict['backward_loss']
            mask_pred = output_dict['pred_mask']

            # <--- [NEW] 3. feed this batch's predictions to the evaluators (no_grad is required to avoid gradient explosion)
            if evaluator_list is not None:
                with torch.no_grad():
                    update_evaluators(evaluator_list, data_dict, output_dict, metric_logger)

            visual_loss = output_dict['visual_loss']
            visual_loss_item = {}
            for k, v in visual_loss.items():
                visual_loss_item[k] = v.item()

            visual_image = output_dict['visual_image']

            predict_loss = loss / accum_iter
        grad_norm = loss_scaler(predict_loss, optimizer, parameters=model.parameters(),
                                update_grad=(data_iter_step + 1) % accum_iter == 0)
        # The norm only exists on optimizer steps; keep the latest one for the step log
        if grad_norm is not None:
            last_grad_norm = float(grad_norm)

        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()

        lr = optimizer.param_groups[0]["lr"]
        # save to log.txt
        metric_logger.update(lr=lr)

        metric_logger.update(**visual_loss_item)
        # metric_logger.update(predict_loss= predict_loss_value)
        # metric_logger.update(edge_loss= edge_loss_value)

        visual_loss_reduced = {}
        for k, v in visual_loss_item.items():
            visual_loss_reduced[k] = misc.all_reduce_mean(v)

        # Raw (unsmoothed) values of this step, for steps.csv and the loss curves
        if step_recorder is not None and (data_iter_step % print_freq == 0 or data_iter_step == total_step - 1):
            step_row = {
                "epoch": epoch,
                "step": data_iter_step,
                "epoch_float": round(epoch + data_iter_step / total_step, 5),
                "lr": lr,
                "grad_norm": last_grad_norm,
            }
            step_row.update(visual_loss_reduced)
            step_recorder(step_row)

        if log_writer is not None and (data_iter_step + 1) % max(int(log_period), 1) == 0:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            # Tensorboard logging
            log_writer.add_scalar('lr', lr, epoch_1000x)

            for k, v in visual_loss_reduced.items():
                log_writer.add_scalar(f"train_loss/{k}", v, epoch_1000x)
            # log_writer.add_scalar('train_loss/predict_loss', loss_predict_reduce, epoch_1000x)
            # log_writer.add_scalar('train_loss/edge_loss', edge_loss_reduce, epoch_1000x)

    samples = data_dict['image']
    mask = data_dict['mask']

    if log_writer is not None:
        log_writer.add_images('train/image', denormalize(samples), epoch)
        log_writer.add_images('train/predict', mask_pred, epoch)
        log_writer.add_images('train/predict_thresh_0.5', (mask_pred > 0.5) * 1.0, epoch)
        log_writer.add_images('train/gt_mask', mask, epoch)

        for k, v in visual_image.items():
            log_writer.add_images(f'train/{k}', v, epoch)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    logger.debug(f"Averaged stats: {metric_logger}")

    # collect basic stats
    res_dict = {k: meter.global_avg for k, meter in metric_logger.meters.items()}

    # <--- [NEW] 4. at epoch end: compute final metrics, print, write to TensorBoard and merge into the returned dict
    if evaluator_list is not None:
        metrics_to_print = {}
        
        # Collect metrics from metric_logger (for pixel-level metrics)
        for evaluator in evaluator_list:
            if evaluator.name in metric_logger.meters:
                metrics_to_print[evaluator.name] = metric_logger.meters[evaluator.name].global_avg
        
        # Collect metrics from epoch_update (for image-level metrics)
        for evaluator in evaluator_list:
            metric_value = evaluator.epoch_update()
            if metric_value is not None:
                # handle both tensor and plain numeric outputs
                val = metric_value.item() if isinstance(metric_value, torch.Tensor) else metric_value
                metrics_to_print[evaluator.name] = val

                # write into the returned dict (later saved to log.txt)
                res_dict[f"{evaluator.name}"] = val

                # write to TensorBoard
                if log_writer is not None:
                    log_writer.add_scalar(f"Train_Metric/{evaluator.name}", val, epoch)
        
        misc.print_metrics_table(metrics_to_print, title=f"Train Results - Epoch {epoch}")

    return res_dict
