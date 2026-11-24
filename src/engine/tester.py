
import logging
import math
import sys
from typing import Iterable, List
import torch
from torch.utils.data import Subset, DataLoader

import src.engine.misc as misc

from src.evaluation import AbstractEvaluator
from src.datasets import denormalize

logger = logging.getLogger(__name__)


def get_evaluator_inputs(evaluator, data_dict, label_prob):
    """Pick what one evaluator sees for a batch (same rules as trainer.update_evaluators).

    Returns:
        tuple[dict | None, int]: keyword arguments for batch_update (None = skip this batch)
            and the number of images they cover.
    """
    batch_size = data_dict['image'].shape[0]
    if "pixel" in evaluator.name.lower():
        # Inpainting images only: real (all-zero mask) and text-to-image (all-one mask) excluded
        inpaint_index = misc.partial_mask_index(data_dict['mask'])
        inpaint_count = int(inpaint_index.sum().item())
        if inpaint_count == 0:
            return None, 0
        inputs = {"predict": data_dict['pred_mask'][inpaint_index], "mask": data_dict['mask'][inpaint_index]}
        if 'shape_mask' in data_dict:
            inputs["shape_mask"] = data_dict['shape_mask'][inpaint_index]
        return inputs, inpaint_count
    # Image metrics get the probability (AUC needs scores); source metrics read predict_source
    inputs = dict(data_dict)
    inputs["predict_label"] = label_prob
    return inputs, batch_size


def test_one_loader(model: torch.nn.Module,
                    data_loader: Iterable, 
                    evaluator_list: List[AbstractEvaluator],
                    device: torch.device, 
                    metric_logger=None,
                    print_freq=20,
                    header="Test:",
                    if_remain=False,
                    args=None
                   ):
    
    # import json
    # import os
    # import time
    # from datetime import datetime
    # formatted_time = datetime.now().strftime('%Y%m%d%H%M')
    # save_dir = f'/home/fmg/chenyang/IMDLBenCo/output_debug/{formatted_time}'
    # print(f"\n*********\nsaving to {save_dir}\n\n")
    # os.makedirs(save_dir)

    # for the data_dict format see IMDLBench.datasets.abstract_dataset, lines 108 and 113-117
    for data_iter_step, data_dict in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        # move to device
        for key in data_dict.keys():
            if isinstance(data_dict[key], torch.Tensor):
                data_dict[key] = data_dict[key].to(device)
        # Forwarding on model
        output_dict = model(**data_dict)
        
        # from torchvision.utils import save_image
        # print(f"len(data_dict['mask']) = {len(data_dict['mask'])}, len(output_dict['pred_mask']) = {len(output_dict['pred_mask'])}, data_dict['name'] = {data_dict['name']}")
        # for i, (image, pred_mask, mask) in enumerate(zip(data_dict['image'], output_dict['pred_mask'], data_dict['mask'])):
        #     #print(i, len(data_dict['image']), len(output_dict['pred_mask']))
        #     #print(i, data_iter_step,data_dict['name'])
        #     name = data_dict['name'][0].split(".")[0]
        #     print(f"saving {name}")

        #     save_image(image, os.path.join(save_dir, f'{name}.jpg'))
        #     save_image(pred_mask * 1.0, os.path.join(save_dir, f'{name}_pred_mask.png'))
        #     save_image((pred_mask > 0.5) * 1.0, os.path.join(save_dir, f'{name}_pred_mask_threshold_0.5.png'))
        #     save_image(mask, os.path.join(save_dir, f'{name}_mask.png'))
           

        # results
        mask_pred = output_dict['pred_mask']
        # Probability instead of output_dict['pred_label'] (0/1), so ImageAUC is meaningful
        label_prob = output_dict['pred_label_prob']

        # ---> [NEW] get source-attribution predictions
        source_pred = output_dict.get('pred_source', None)

        #---- Training evaluation ----
        # batch update in a evaluator
        BATCHSIZE, _, _, _ = mask_pred.shape
        if BATCHSIZE != args.test_batch_size:
            logger.debug(f"A batch that is not fully loaded was detected at the end of the dataset. The actual batch size for this batch is {BATCHSIZE}: The default batch size is {args.test_batch_size}" )

        # Model outputs travel with the batch, so get_evaluator_inputs can slice them together
        batch_dict = dict(data_dict)
        batch_dict['pred_mask'] = mask_pred
        batch_dict['predict_source'] = source_pred
        batch_dict['args'] = args

        for evaluator in evaluator_list:
            evaluator_inputs, sample_count = get_evaluator_inputs(evaluator, batch_dict, label_prob)
            if evaluator_inputs is None:
                continue
            results = evaluator.batch_update(**evaluator_inputs)


            if results == None: # Image-level results, do nothing
                continue
            else:               # pixel-level results, update to logger
                assert sample_count == len(results) , f"Length of output results in evaluator {evaluator.name} does not match with the bachsize."
                #print(BATCHSIZE, results.shape)
                #print(results)
                results = torch.sum(results)
                #print(results)
                #print(data_dict['name'])

                assert evaluator.name != "_n", f"name in evaluator {evaluator.name} can't set to '_n' to avoid conflicts in metric logger."

                world_size = misc.get_world_size()
                if if_remain != True:   # remain_dataset on the taile
                    kwargs_evaluator = {evaluator.name : results}
                    metric_logger.update(
                        **kwargs_evaluator,
                        _n= sample_count
                    )
                else:                   # Common batch update
                    logger.debug(f"Actual Batchsize/ world_size {sample_count / world_size}")
                    kwargs_evaluator = {evaluator.name : results / world_size}
                    logger.debug(str(kwargs_evaluator))
                    metric_logger.update(
                        **kwargs_evaluator,
                        _n= sample_count / world_size
                    )

        # print(evaluator.name, metric_logger.meters[evaluator.name].count)
        # print(evaluator.name, metric_logger.meters[evaluator.name].total)
    return data_dict, output_dict


def test_one_epoch(model: torch.nn.Module,
                    data_loader: Iterable, 
                    evaluator_list: List[AbstractEvaluator],
                    device: torch.device, 
                    epoch: int,
                    name='', 
                    log_writer=None,
                    args=None,
                    is_test=True):
      
    # print(data_loader.dataset.tp_path)
    
    with torch.no_grad():
        model.zero_grad()
        if args.no_model_eval == True:
            logger.info("model.eval() IS NOT APPLIED")
        else:
            model.eval()
        # The evaluators are shared with training; without a reset, accumulating ones
        # (e.g. ImageAUC) would mix this epoch's training predictions into the test score
        for evaluator in evaluator_list:
            evaluator.recovery()
        metric_logger = misc.MetricLogger(delimiter="  ")
        # F1 evaluation for an Epoch during training
        print_freq = 20
        # e.g. 'val: [3]' or 'test: [12]', so validation and the final test differ in train.log
        header = '{}: [{}]'.format(name, epoch)
        
        # Full test on the vanilla dataloader with drop_last==True
        data_dict, output_dict = test_one_loader(
            model=model,
            data_loader=data_loader,
            evaluator_list=evaluator_list,
            device=device,
            metric_logger=metric_logger,
            print_freq=print_freq,
            header=header,
            args=args
        )



        #with open('/home/fmg/chenyang/workspace/log/test_trufor/my_debug_test.txt', 'w') as f:
            #f.write(f"{type(output_dict)}, {output_dict.keys()}, {data_dict.keys()}")
            #json.dump(output_dict, f, indent=4)


        """
        check if needs a tail_dataset (when drop_last==True in Dataloader, use device:0 to compute the final results)
        """     
        # check if needs to do:
        if args.distributed:
            num_tasks = misc.get_world_size()
            global_rank = misc.get_rank()
            batch_size = args.test_batch_size
            dataset_from_loader = data_loader.dataset
            dataset_len = len(dataset_from_loader)
            effective_batchsize = num_tasks * batch_size
            # print("dataset_len", dataset_len, num_tasks)
            # print(num_tasks)
            if dataset_len % effective_batchsize != 0:
                tail_dataset_band = "****An extra tail dataset should exist for accracy metrics!****"
                logger.debug("*" * len(tail_dataset_band))
                logger.debug(tail_dataset_band)
                logger.debug("*" * len(tail_dataset_band))
                #the tail_dataset exists
                    # only compute on device:0
                length_tail = dataset_len % effective_batchsize
                logger.debug(f"**** Length of tail: {length_tail} ****")
                start_idx = dataset_len - length_tail
                indices = list(range(dataset_len))
                remaining_indices = indices[start_idx:]
                remaining_subset = Subset(dataset_from_loader, remaining_indices)
                remaining_loader = DataLoader(remaining_subset, batch_size=batch_size)
                # test on remaining loader
                remaining_header = 'Test <remaining>: [{}]'.format(epoch)
                test_one_loader(
                    model=model,
                    data_loader=remaining_loader,
                    evaluator_list=evaluator_list,
                    device=device,
                    metric_logger=metric_logger,
                    print_freq=1,
                    header=remaining_header,
                    if_remain=True,
                    args=args
                )        
        # Epoch level update of evaluators
        for evaluator in evaluator_list:
            results = evaluator.epoch_update()
            if results == None:
                continue
            else:
                # results = results.item()
                kwargs_evaluator = {evaluator.name : results}
                assert evaluator.name != "_n", f"name in evaluator {evaluator.name} can't set to '_n' to avoid conflicts in metric logger."
                metric_logger.update(
                    **kwargs_evaluator,
                    _n=1
                )
        metric_logger.synchronize_between_processes()    
        logger.debug("---syncronized---")
        
        # Collect metrics for table printing
        metrics_to_print = {}
        for evaluator in evaluator_list:
            if evaluator.name in metric_logger.meters:
                metrics_to_print[evaluator.name] = metric_logger.meters[evaluator.name].global_avg
        
        misc.print_metrics_table(metrics_to_print, title=f"{name} results - epoch {epoch}")

        if log_writer is not None:
            if is_test:
                for evaluator in evaluator_list:
                    log_writer.add_scalar(f'{name}/test_evaluators/{evaluator.name}', metric_logger.meters[evaluator.name].global_avg, epoch)
            log_writer.add_images(f'{name}/test/image',  denormalize(data_dict['image']), epoch)
            log_writer.add_images(f'{name}/test/predict', output_dict['pred_mask'] * 1.0, epoch)
            log_writer.add_images(f'{name}/test/predict_threshold_0.5', (output_dict['pred_mask'] > 0.5)* 1.0, epoch)
            log_writer.add_images(f'{name}/test/mask', data_dict['mask'], epoch)
            # log_writer.add_images('test/edge_mask', edge_mask, epoch)
            
        logger.debug(f"Averaged stats: {metric_logger}")
        return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
