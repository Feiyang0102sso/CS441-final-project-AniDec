import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from .abstract_class import AbstractEvaluator, drop_unknown_sources
import torch.distributed as dist
import os
from sklearn.metrics import f1_score

class ImageF1(AbstractEvaluator):
    def __init__(self, threshold = 0.5) -> None:
        super().__init__()
        self.name = "image-level F1"
        self.desc = "image-level F1"
        self.threshold = threshold
        self.TP = 0
        self.TN = 0
        self.FP = 0
        self.FN = 0
        self.cnt = 0
    def batch_update(self, predict_label, label, *args, **kwargs):
        predict = (predict_label > self.threshold).float()
        self.TP += torch.sum(predict * label).item()
        self.TN += torch.sum((1-predict) * (1-label)).item()
        self.FP += torch.sum(predict * (1-label)).item()
        self.FN += torch.sum((1-predict) * label).item()
        self.cnt += len(predict_label)
        return None
    
    def epoch_update(self):
        t = torch.tensor([self.TP, self.TN, self.FP, self.FN, self.cnt],  dtype=torch.float64, device='cuda')

        if dist.is_initialized():
            dist.barrier()
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        TP = t[0].item()
        TN = t[1].item()
        FP = t[2].item()
        FN = t[3].item()
        cnt = t[4].item()
        precision = TP / ( TP +  FP + 1e-9)
        recall =  TP / ( TP +  FN + 1e-9)
        F1 = 2 * precision * recall / (precision + recall + 1e-9)
        # F1 = torch.mean(F1) # fuse the Batch dimension
        return F1
    def recovery(self):
        self.TP = 0
        self.TN = 0
        self.FP = 0
        self.FN = 0
        self.cnt = 0

            
class PixelF1(AbstractEvaluator):
    def __init__(self, threshold = 0.5, mode = "origin") -> None:
        super().__init__()
        self.name = "pixel-level F1"
        self.desc = "pixel-level F1"
        self.threshold = threshold
        self.image_num = 0
        #  mode : "origin, reverse, double"
        self.mode = mode

    def Cal_Confusion_Matrix(self, predict, mask, shape_mask):
        """compute local confusion matrix for a batch of predict and target masks
        Args:
            predict (_type_): _description_
            mask (_type_): _description_
            region (_type_): _description_
            
        Returns:
            TP, TN, FP, FN
        """
        threshold = self.threshold
        predict = (predict > threshold).float()
        if(shape_mask != None):
            TP = torch.sum(predict * mask * shape_mask, dim=(1, 2, 3))
            TN = torch.sum((1-predict) * (1-mask) * shape_mask, dim=(1, 2, 3))
            FP = torch.sum(predict * (1-mask) * shape_mask, dim=(1, 2, 3))
            FN = torch.sum((1-predict) * mask * shape_mask, dim=(1, 2, 3))
        else:
            TP = torch.sum(predict * mask, dim=(1, 2, 3))  
            TN = torch.sum((1-predict) * (1-mask), dim=(1, 2, 3)) 
            FP = torch.sum(predict * (1-mask), dim=(1, 2, 3)) 
            FN = torch.sum((1-predict) * mask, dim=(1, 2, 3))         
        return TP, TN, FP, FN

    def Cal_Reverse_Confusion_Matrix(self, predict, mask, shape_mask):
        """compute local confusion matrix for a batch of predict and target masks
        Args:
            predict (_type_): _description_
            mask (_type_): _description_
            region (_type_): _description_
            
        Returns:
            TP, TN, FP, FN
        """
        threshold = self.threshold
        predict = (predict > threshold).float()
        if(shape_mask != None):
            TP = torch.sum((1-predict) * mask * shape_mask, dim=(1, 2, 3))
            TN = torch.sum(predict * (1-mask) * shape_mask, dim=(1, 2, 3))
            FP = torch.sum((1-predict) * (1-mask) * shape_mask, dim=(1, 2, 3))
            FN = torch.sum(predict * mask * shape_mask, dim=(1, 2, 3))
        else:
            TP = torch.sum((1-predict) * mask, dim=(1, 2, 3))
            TN = torch.sum(predict * (1-mask), dim=(1, 2, 3))
            FP = torch.sum((1-predict) * (1-mask), dim=(1, 2, 3))
            FN = torch.sum(predict * mask, dim=(1, 2, 3))
        return TP, TN, FP, FN

    def Cal_F1(self, TP, TN, FP, FN):
        """_summary_

        Args:
            TP (_type_): _description_
            TN (_type_): _description_
            FP (_type_): _description_
            FN (_type_): _description_

        Returns:
            _type_: _description_
        """
        precision = TP / (TP + FP + 1e-8)
        recall = TP / (TP + FN + 1e-8)
        F1 = 2 * precision * recall / (precision + recall + 1e-8)
        # F1 = torch.mean(F1) # fuse the Batch dimension
        return F1

    def batch_update(self, predict, mask, shape_mask=None, *args, **kwargs): # note: only pixel-level inputs are needed here
        if self.mode == "origin":
            TP, TN, FP, FN = self.Cal_Confusion_Matrix(predict, mask, shape_mask)
            F1 = self.Cal_F1(TP, TN, FP, FN)
        elif self.mode == "reverse":
            TP, TN, FP, FN = self.Cal_Reverse_Confusion_Matrix(predict, mask, shape_mask)
            F1 = self.Cal_F1(TP, TN, FP, FN)
        elif self.mode == "double":
            # todo
            TP, TN, FP, FN = self.Cal_Confusion_Matrix(predict, mask, shape_mask)
            F1 = torch.max(self.Cal_F1(TP, TN, FP, FN), self.Cal_F1(FN, FP, TN, TP))
        else:
            raise RuntimeError(f"Cal_F1 no mode name {self.mode}")
        
        return F1
    def epoch_update(self):

        return None
    def recovery(self):
        self.image_num = 0


def test_origin_image_f1():
    # test imageF1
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
    
    evaluator = ImageF1(threshold=0.5)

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
        print(f"F1 Score: {gpu_f1_score}")
        # compute the F1 score with sklearn
        # all_predicts = np.concatenate(all_predicts)
        # all_labels = np.concatenate(all_labels)
        sklearn_f1 = f1_score(all_labels[:-50], (all_predicts[:-50] > 0.5).astype(int), average='binary')
        print(f"F1 Score (sklearn): {sklearn_f1}", "cnt = ", len(all_labels[:-50]))
    

    # clean up the distributed environment
    dist.destroy_process_group()


            

class ImagePrecision(AbstractEvaluator):
    def __init__(self, threshold=0.5) -> None:
        super().__init__()
        self.name = "image-level Precision"
        self.desc = "image-level Precision"
        self.threshold = threshold
        self.TP = 0
        self.FP = 0

    def batch_update(self, predict_label, label, *args, **kwargs):
        predict = (predict_label > self.threshold).float()
        self.TP += torch.sum(predict * label).item()
        self.FP += torch.sum(predict * (1 - label)).item()
        return None

    def epoch_update(self):
        t = torch.tensor([self.TP, self.FP], dtype=torch.float64, device='cuda')
        if dist.is_initialized():
            dist.barrier()
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        TP = t[0].item()
        FP = t[1].item()
        precision = TP / (TP + FP + 1e-9)
        return precision

    def recovery(self):
        self.TP = 0
        self.FP = 0

class ImageRecall(AbstractEvaluator):
    def __init__(self, threshold=0.5) -> None:
        super().__init__()
        self.name = "image-level Recall"
        self.desc = "image-level Recall"
        self.threshold = threshold
        self.TP = 0
        self.FN = 0

    def batch_update(self, predict_label, label, *args, **kwargs):
        predict = (predict_label > self.threshold).float()
        self.TP += torch.sum(predict * label).item()
        self.FN += torch.sum((1 - predict) * label).item()
        return None

    def epoch_update(self):
        t = torch.tensor([self.TP, self.FN], dtype=torch.float64, device='cuda')
        if dist.is_initialized():
            dist.barrier()
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        TP = t[0].item()
        FN = t[1].item()
        recall = TP / (TP + FN + 1e-9)
        return recall

    def recovery(self):
        self.TP = 0
        self.FN = 0

class PixelPrecision(PixelF1): # inherit PixelF1 to reuse its confusion-matrix logic
    def __init__(self, threshold=0.5, mode="origin") -> None:
        super().__init__(threshold, mode)
        self.name = "pixel-level Precision"
        self.desc = "pixel-level Precision"
        self.total_TP = torch.tensor(0.0, dtype=torch.float64, device='cuda')
        self.total_FP = torch.tensor(0.0, dtype=torch.float64, device='cuda')

    def Cal_Precision(self, TP, TN, FP, FN):
        return TP / (TP + FP + 1e-8)

    def batch_update(self, predict, mask, shape_mask=None, *args, **kwargs):
        if self.mode == "origin":
            TP, TN, FP, FN = self.Cal_Confusion_Matrix(predict, mask, shape_mask)
            val = self.Cal_Precision(TP, TN, FP, FN)
        elif self.mode == "reverse":
            TP, TN, FP, FN = self.Cal_Reverse_Confusion_Matrix(predict, mask, shape_mask)
            val = self.Cal_Precision(TP, TN, FP, FN)
        elif self.mode == "double":
            TP, TN, FP, FN = self.Cal_Confusion_Matrix(predict, mask, shape_mask)
            val = torch.max(self.Cal_Precision(TP, TN, FP, FN), self.Cal_Precision(FN, FP, TN, TP))
        else:
            raise RuntimeError(f"Cal_Precision no mode name {self.mode}")

            # accumulate batch results
        self.total_TP += TP.sum().to(dtype=torch.float64)
        self.total_FP += FP.sum().to(dtype=torch.float64)

        return None
    #     return val to let it print the val again and again in each batch

    def epoch_update(self):
        t = torch.tensor([self.total_TP, self.total_FP], dtype=torch.float64, device='cuda')
        if dist.is_initialized():
            dist.barrier()
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        TP = t[0].item()
        FP = t[1].item()
        return TP / (TP + FP + 1e-8)

    def recovery(self):
        self.total_TP = torch.tensor(0.0, dtype=torch.float64, device='cuda')
        self.total_FP = torch.tensor(0.0, dtype=torch.float64, device='cuda')

class PixelRecall(PixelF1):
    def __init__(self, threshold=0.5, mode="origin") -> None:
        super().__init__(threshold, mode)
        self.name = "pixel-level Recall"
        self.desc = "pixel-level Recall"
        self.total_TP = torch.tensor(0.0, dtype=torch.float64, device='cuda')
        self.total_FN = torch.tensor(0.0, dtype=torch.float64, device='cuda')

    def Cal_Recall(self, TP, TN, FP, FN):
        return TP / (TP + FN + 1e-8)

    def batch_update(self, predict, mask, shape_mask=None, *args, **kwargs):
        if self.mode == "origin":
            TP, TN, FP, FN = self.Cal_Confusion_Matrix(predict, mask, shape_mask)
            val = self.Cal_Recall(TP, TN, FP, FN)
        elif self.mode == "reverse":
            TP, TN, FP, FN = self.Cal_Reverse_Confusion_Matrix(predict, mask, shape_mask)
            val = self.Cal_Recall(TP, TN, FP, FN)
        elif self.mode == "double":
            TP, TN, FP, FN = self.Cal_Confusion_Matrix(predict, mask, shape_mask)
            val = torch.max(self.Cal_Recall(TP, TN, FP, FN), self.Cal_Recall(FN, FP, TN, TP))
        else:
            raise RuntimeError(f"Cal_Recall no mode name {self.mode}")

        self.total_TP += TP.sum().to(dtype=torch.float64)
        self.total_FN += FN.sum().to(dtype=torch.float64)

        return None
#     return val to let it print the val again and again in each batch

    def epoch_update(self):
        t = torch.tensor([self.total_TP, self.total_FN], dtype=torch.float64, device='cuda')
        if dist.is_initialized():
            dist.barrier()
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        TP = t[0].item()
        FN = t[1].item()
        return TP / (TP + FN + 1e-8)

    def recovery(self):
        self.total_TP = torch.tensor(0.0, dtype=torch.float64, device='cuda')
        self.total_FN = torch.tensor(0.0, dtype=torch.float64, device='cuda')


class SourcePrecision(AbstractEvaluator):
    def __init__(self, num_classes=4) -> None:
        super().__init__()
        self.name = "source-level Precision"
        self.num_classes = num_classes
        self.conf_matrix = torch.zeros((num_classes, num_classes), dtype=torch.float64, device='cuda')

    def batch_update(self, predict_label, label, *args, **kwargs):
        pred = kwargs.get('predict_source', predict_label)
        target = kwargs.get('source_label', label)
        if pred is not None and target is not None:
            # Skip AI images of unknown generator (source label -100)
            pred, target = drop_unknown_sources(pred, target)
            for p, t in zip(pred.view(-1), target.view(-1)):
                self.conf_matrix[t.long(), p.long()] += 1
        return None  # return None: no per-iteration printing

    def epoch_update(self):
        if dist.is_initialized():
            dist.barrier()
            dist.all_reduce(self.conf_matrix, op=dist.ReduceOp.SUM)

        precisions = []
        for i in range(self.num_classes):
            tp = self.conf_matrix[i, i]
            fp = self.conf_matrix[:, i].sum() - tp
            precisions.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
        return sum(precisions) / self.num_classes

    def recovery(self):
        self.conf_matrix.zero_()


class SourceRecall(AbstractEvaluator):
    def __init__(self, num_classes=4) -> None:
        super().__init__()
        self.name = "source-level Recall"
        self.num_classes = num_classes
        self.conf_matrix = torch.zeros((num_classes, num_classes), dtype=torch.float64, device='cuda')

    def batch_update(self, predict_label, label, *args, **kwargs):
        pred = kwargs.get('predict_source', predict_label)
        target = kwargs.get('source_label', label)
        if pred is not None and target is not None:
            # Skip AI images of unknown generator (source label -100)
            pred, target = drop_unknown_sources(pred, target)
            for p, t in zip(pred.view(-1), target.view(-1)):
                self.conf_matrix[t.long(), p.long()] += 1
        return None

    def epoch_update(self):
        if dist.is_initialized():
            dist.barrier()
            dist.all_reduce(self.conf_matrix, op=dist.ReduceOp.SUM)

        recalls = []
        for i in range(self.num_classes):
            tp = self.conf_matrix[i, i]
            fn = self.conf_matrix[i, :].sum() - tp
            recalls.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        return sum(recalls) / self.num_classes

    def recovery(self):
        self.conf_matrix.zero_()


class SourceF1(AbstractEvaluator):
    def __init__(self, num_classes=4) -> None:
        super().__init__()
        self.name = "source-level F1"
        self.num_classes = num_classes
        self.conf_matrix = torch.zeros((num_classes, num_classes), dtype=torch.float64, device='cuda')

    def batch_update(self, predict_label, label, *args, **kwargs):
        pred = kwargs.get('predict_source', predict_label)
        target = kwargs.get('source_label', label)
        if pred is not None and target is not None:
            # Skip AI images of unknown generator (source label -100)
            pred, target = drop_unknown_sources(pred, target)
            for p, t in zip(pred.view(-1), target.view(-1)):
                self.conf_matrix[t.long(), p.long()] += 1
        return None

    def epoch_update(self):
        if dist.is_initialized():
            dist.barrier()
            dist.all_reduce(self.conf_matrix, op=dist.ReduceOp.SUM)

        f1_scores = []
        for i in range(self.num_classes):
            tp = self.conf_matrix[i, i]
            fp = self.conf_matrix[:, i].sum() - tp
            fn = self.conf_matrix[i, :].sum() - tp

            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0

            if prec + rec > 0:
                f1_scores.append(2 * (prec * rec) / (prec + rec))
            else:
                f1_scores.append(0.0)

        return sum(f1_scores) / self.num_classes

    def recovery(self):
        self.conf_matrix.zero_()


if __name__ == "__main__":
    test_origin_image_f1()