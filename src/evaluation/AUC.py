import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
# from abstract_class import AbstractEvaluator
from .abstract_class import AbstractEvaluator
import torch.distributed as dist
import os
from sklearn.metrics import roc_auc_score

class ImageAUC(AbstractEvaluator):
    def __init__(self) -> None:
        self.name = "image-level AUC"
        self.desc = "image-level AUC"
        self.predict_label = torch.tensor([], device='cuda')
        self.label = torch.tensor([], device='cuda')
        self.cnt = torch.tensor(0, device='cuda')
    
    def compute_auc(self, y_true, y_scores):
        # sort indices
        desc_score_indices = torch.argsort(y_scores, descending=True)
        y_true_sorted = y_true[desc_score_indices]

        # count positive and negative samples
        n_pos = torch.sum(y_true_sorted).item()
        n_neg = len(y_true_sorted) - n_pos

        # cumulative counts of positives and negatives
        tps = torch.cumsum(y_true_sorted, dim=0)
        fps = torch.cumsum(1 - y_true_sorted, dim=0)

        # compute TPR and FPR
        tpr = tps / n_pos
        fpr = fps / n_neg

        # compute AUC
        auc = torch.trapz(tpr, fpr)

        return auc.item()
    
    
    def batch_update(self, predict_label, label, *args, **kwargs):

        predict = predict_label.float().cuda()
        self.predict_label = torch.cat([self.predict_label, predict], dim=0)
        self.label = torch.cat([self.label, label], dim=0)
        self.cnt += torch.tensor(len(label), device='cuda')
        return None

    def epoch_update(self):
        if dist.is_initialized():
            cnt = self.cnt.view(1).detach().cuda()
            t_gather_cnt = [torch.zeros(1, dtype=torch.int64, device='cuda') for _ in range(dist.get_world_size())]
            dist.barrier()
            dist.all_gather(t_gather_cnt, cnt)
            
            max_cnt = torch.max(torch.stack(t_gather_cnt, dim=0), dim=0)[0].cuda()
            if max_cnt > self.cnt:
                self.predict_label = torch.cat([self.predict_label, torch.zeros(max_cnt-self.cnt, device='cuda')], dim=0)
                self.label = torch.cat([self.label, torch.zeros(max_cnt-self.cnt, device='cuda')], dim=0)

            t_label = self.label.float().cuda()
            t_predict_label = self.predict_label.float().cuda()

            t_gather_predict_label = [torch.zeros(max_cnt, dtype=torch.float32, device='cuda') for _ in range(dist.get_world_size())]
            t_gather_label = [torch.zeros(max_cnt, dtype=torch.float32, device='cuda') for _ in range(dist.get_world_size())]

            dist.barrier()
            dist.all_gather(t_gather_label, t_label)
            dist.barrier()
            dist.all_gather(t_gather_predict_label, t_predict_label)

            final_predict_label = torch.cat([t_gather_predict_label[idx][:cnt.item()] for idx, cnt in enumerate(t_gather_cnt)], dim=0).cuda()
            final_label = torch.cat([t_gather_label[idx][:cnt.item()] for idx, cnt in enumerate(t_gather_cnt)], dim=0).cuda()
        else:
            final_predict_label = self.predict_label.float().cuda()
            final_label = self.label.float().cuda()

        final_predict_label = final_predict_label.view(-1)
        final_label = final_label.view(-1)
        print(len(final_label))
        AUC = self.compute_auc(final_label, final_predict_label)
        return AUC
    
    def recovery(self):
        self.predict_label = torch.tensor([], device='cuda')
        self.label = torch.tensor([], device='cuda')
        self.cnt = torch.tensor(0, device='cuda')


class PixelAUC(AbstractEvaluator):
    def __init__(self, threshold=0.5, mode="origin") -> None:
        self.name = "pixel-level AUC"
        self.desc = "pixel-level AUC"
        self.threshold = threshold
        self.mode = mode

    def Cal_AUC(self, y_true, y_scores, shape_mask=None):
        # input validation
        if not (isinstance(y_true, torch.Tensor) and isinstance(y_scores, torch.Tensor)):
            raise TypeError("y_true and y_scores must be torch.Tensor")
        if y_true.shape != y_scores.shape:
            raise ValueError("y_true and y_scores must have the same shape")
        #if not torch.all(torch.isin(y_true, torch.tensor([0, 1]))):
        #    raise ValueError("y_true must contain only 0s and 1s")
        
        if shape_mask is not None:
            if shape_mask.shape != y_true.shape:
                raise ValueError("shape_mask must match y_true/y_scores shape")
            #if shape_mask.dtype != torch.bool:
            #    raise ValueError("shape_mask must be a boolean tensor")
            # keep only the valid region
            valid_mask = shape_mask.flatten() > 0
            y_true = y_true.flatten()[valid_mask]
            y_scores = y_scores.flatten()[valid_mask]
        else:
            y_true = y_true.flatten()
            y_scores = y_scores.flatten()

        if len(y_true) == 0:
            return 0.0

        # sort and compute the metric
        desc_score_indices = torch.argsort(y_scores, descending=True)
        y_true_sorted = y_true[desc_score_indices]

        n_pos = torch.sum(y_true_sorted).item()
        n_neg = len(y_true_sorted) - n_pos

        if n_pos == 0 or n_neg == 0:
            return 0.0

        tps = torch.cumsum(y_true_sorted, dim=0)
        fps = torch.cumsum(1 - y_true_sorted, dim=0)

        tpr = tps / n_pos
        fpr = fps / n_neg
        
        # test ratio
        #ratio = n_pos / (n_pos + n_neg)
        #return ratio
        auc = torch.trapz(tpr, fpr)  # relies on fpr being monotonically increasing
        return auc.item()

    def batch_update(self, predict, mask, shape_mask=None, *args, **kwargs):
        AUC_list = []
        if self.mode == "origin":
            for idx in range(predict.shape[0]):
                single_shape_mask = None if shape_mask is None else shape_mask[idx]
                auc = self.Cal_AUC(mask[idx], predict[idx], single_shape_mask)
                AUC_list.append(auc)
        elif self.mode == "reverse":
            for idx in range(predict.shape[0]):
                single_shape_mask = None if shape_mask is None else shape_mask[idx]
                auc = self.Cal_AUC(mask[idx], 1 - predict[idx], single_shape_mask)
                AUC_list.append(auc)
        elif self.mode == "double":
            for idx in range(predict.shape[0]):
                single_shape_mask = None if shape_mask is None else shape_mask[idx]
                auc_origin = self.Cal_AUC(mask[idx], predict[idx], single_shape_mask)
                auc_reverse = self.Cal_AUC(mask[idx], 1 - predict[idx], single_shape_mask)
                AUC_list.append(max(auc_origin, auc_reverse))
        else:
            raise RuntimeError(f"Cal_AUC no mode name {self.mode}")

        return torch.tensor(AUC_list)

    def epoch_update(self):
        return None

    def recovery(self):
        return None
class PixelAUC_bug(AbstractEvaluator):
    def __init__(self, threshold=0.5, mode="origin") -> None:
        self.name = "pixel-level AUC"
        self.desc = "pixel-level AUC"
        self.threshold = threshold
        self.mode = mode

    def Cal_AUC(self, y_true, y_scores, shape_mask=None):
        #if shape_mask is not None:
        #   y_true = y_true * shape_mask
        #   y_scores = y_scores * shape_mask
        
        #y_true = y_true.flatten()
        #y_scores = y_scores.flatten()

        # exclude the area masked out by shape_mask
        #if shape_mask is not None:
        #    valid_mask = shape_mask.flatten() > 0
        #    y_true = y_true[valid_mask]
        #    y_scores = y_scores[valid_mask]

        if shape_mask is not None:
            valid_mask = shape_mask.bool().flatten()  # make sure it is boolean
            y_true = y_true.flatten()[valid_mask]
            y_scores = y_scores.flatten()[valid_mask]


        if len(y_true) == 0 or len(y_scores) == 0:
            return 0.0

        # sort indices
        desc_score_indices = torch.argsort(y_scores, descending=True)
        y_true_sorted = y_true[desc_score_indices]

        # count positive and negative samples
        n_pos = torch.sum(y_true_sorted).item()
        n_neg = len(y_true_sorted) - n_pos

        if n_pos == 0 or n_neg == 0:
            return 0.0

        # cumulative counts of positives and negatives
        tps = torch.cumsum(y_true_sorted, dim=0)
        fps = torch.cumsum(1 - y_true_sorted, dim=0)

        # compute TPR and FPR
        tpr = tps / n_pos
        fpr = fps / n_neg

        # compute AUC
        
        auc = torch.trapz(tpr, fpr)

        return auc.item()
        
    def batch_update(self, predict, mask, shape_mask=None, *args, **kwargs):
        AUC_list = []
        if self.mode == "origin":
            for idx in range(predict.shape[0]):
                single_shape_mask = None if shape_mask is None else shape_mask[idx]
                auc = self.Cal_AUC(mask[idx], predict[idx], single_shape_mask)
                AUC_list.append(auc)
        elif self.mode == "reverse":
            for idx in range(predict.shape[0]):
                single_shape_mask = None if shape_mask is None else shape_mask[idx]
                auc = self.Cal_AUC(mask[idx], 1 - predict[idx], single_shape_mask)
                AUC_list.append(auc)
        elif self.mode == "double":
            for idx in range(predict.shape[0]):
                single_shape_mask = None if shape_mask is None else shape_mask[idx]
                auc_origin = self.Cal_AUC(mask[idx], predict[idx], single_shape_mask)
                auc_reverse = self.Cal_AUC(mask[idx], 1 - predict[idx], single_shape_mask)
                AUC_list.append(max(auc_origin, auc_reverse))
        else:
            raise RuntimeError(f"Cal_AUC no mode name {self.mode}")
        
        return torch.tensor(AUC_list)

    def epoch_update(self):
        return None
    
    def recovery(self):
        return None





def test_origin_image_AUC():
    # test imageauc
    # initialize the distributed environment
    dist.init_process_group(backend='nccl', init_method='env://')
    
    num_gpus = torch.cuda.device_count()
    if dist.get_rank() == 0:
        print("number of GPUS", num_gpus)
    
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    
    DATA_LEN = 200
    float_tensor = torch.rand( DATA_LEN * num_gpus).cuda(local_rank)  # a float tensor of length 5

    # an int tensor of 0s and 1s
    int_tensor = torch.randint(0, 2, (DATA_LEN * num_gpus,)).cuda(local_rank)
    # print(float_tensor)
    # print(int_tensor)
    
    evaluator = ImageAUC()

    # if dist.is_initialized():
    dist.barrier()

    dist.broadcast(float_tensor, src=0)
    dist.broadcast(int_tensor, src=0)
    # gather all predictions and labels for later sklearn verification
    all_predicts = []
    all_labels = []
    
    
    if dist.get_rank() != num_gpus - 1:
        idx = dist.get_rank() * DATA_LEN
        predict_labels = float_tensor[idx: idx + DATA_LEN].cuda(local_rank)
        true_labels = int_tensor[idx: idx + DATA_LEN].cuda(local_rank)
    else:
        idx = dist.get_rank() * DATA_LEN
        predict_labels = float_tensor[idx: idx + DATA_LEN-50].cuda(local_rank)
        true_labels = int_tensor[idx: idx + DATA_LEN-50].cuda(local_rank)


    if dist.get_rank() == 0:  # collect data only on rank 0
        all_predicts = float_tensor.cpu().numpy()
        all_labels= int_tensor.cpu().numpy()
        # print(all_labels)
            

    # run batch_update to accumulate stats
    evaluator.batch_update(predict_labels, true_labels)
    
    # simulate epoch end; call epoch_update to compute the F1 score
    gpu_f1_score = evaluator.epoch_update()
    if(dist.get_rank() == 0):
        print(f"Ours AUC Score: {gpu_f1_score}")
        print(f"Sklearn AUC Score:{roc_auc_score(all_labels[:-50], all_predicts[:-50])}")


    # clean up the distributed environment
    dist.destroy_process_group()


            



# # example usage and comparison
if __name__ == "__main__":
    # generate some sample data
    # batch_size, channels, height, width = 1, 1, 10, 10
    # predict = torch.rand(batch_size, channels, height, width)
    # mask = torch.randint(0, 2, (batch_size, channels, height, width)).float()
    
    # # build a shape_mask
    # shape_mask = torch.randint(0, 2, (batch_size, channels, height, width)).float()

    # auc = PixelAUC()
    # reverse_auc = PixelAUC(mode="reverse")
    # double_auc = PixelAUC(mode="double")
    # # image_auc = Image_AUC()

    # auc_value_pytorch = auc.batch_update(predict, mask, shape_mask)
    # reverse_auc_value_pytorch = reverse_auc.batch_update(predict, mask, shape_mask)
    # double_auc_value_pytorch = double_auc.batch_update(predict, mask, shape_mask)
    # # image_auc_value_pytorch = image_auc(torch.tensor([[0.1],[0.3]]), torch.tensor([[1.],[0.]]))

    # # convert to numpy arrays for scikit-learn
    # predict_np = (predict * shape_mask).flatten().numpy()
    # mask_np = (mask * shape_mask).flatten().numpy()

    # # exclude the area masked out by shape_mask
    # valid_mask_np = shape_mask.flatten().numpy() > 0
    # predict_np = predict_np[valid_mask_np]
    # mask_np = mask_np[valid_mask_np]

    # auc_value_sklearn = roc_auc_score(mask_np, predict_np)
    # reverse_auc_value_sklearn = roc_auc_score(mask_np, 1 - predict_np)
    # double_auc_value_sklearn = max(auc_value_sklearn, reverse_auc_value_sklearn)
    # # image_auc_value_sklearn = roc_auc_score(torch.tensor([[1],[0]]), torch.tensor([[0.1],[0.3]]))

    # print(f"PyTorch AUC: {auc_value_pytorch}")
    # print(f"scikit-learn AUC: {auc_value_sklearn}\n")

    # print(f"PyTorch Reverse AUC: {reverse_auc_value_pytorch}")
    # print(f"scikit-learn Reverse AUC: {reverse_auc_value_sklearn}\n")

    # print(f"PyTorch Double AUC: {double_auc_value_pytorch}")
    # print(f"scikit-learn Double AUC: {double_auc_value_sklearn}\n")

    # # print(f"PyTorch Image AUC: {image_auc_value_pytorch}")
    # # print(f"scikit-learn Image AUC: {image_auc_value_sklearn}")

    # test_origin_image_AUC()
    # test case 1: 2D input
    PixelAUCINSTANCE = PixelAUC()

    y_true = torch.tensor([[1, 0], [0, 1]], device="cuda").float()
    y_score = torch.tensor([[0.8, 0.2], [0.4, 0.6]], device="cuda")
    print(PixelAUCINSTANCE.Cal_AUC(y_true, y_score, None))  # should print 1.0

    # test case 2: identical scores
    y_true = torch.tensor([1, 0, 1, 0], device="cuda")
    y_score = torch.tensor([0.5, 0.5, 0.5, 0.5], device="cuda")
    print(PixelAUCINSTANCE.Cal_AUC(y_true, y_score, None))  # should print 0.5

    # todo figure out the expected input shape
