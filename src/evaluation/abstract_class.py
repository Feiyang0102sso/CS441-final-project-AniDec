import torch.nn as nn
"""
The class below is important: it automatically handles reducing a numeric variable across GPUs (merging data between devices).
It can serve as a reference for implementing new metrics.
"""
# from training.utils.misc import MetricLogger

"""
The interface was changed mainly because image-level and pixel-level metrics are computed differently.
"""
class AbstractEvaluator(object): # on second thought nn.Module is unnecessary and may cause other issues, e.g. gradient or Parameter tracking??? (a bit sleepy, not very sure)
    def __init__(self) -> None:
        self.name = None
        self.desc = None
        self.threshold = None
    def batch_update(self, predict, pred_label, mask, shape_mask=None, *args, **kwargs):
        """
        Called at the end of every batch to update the state.
        """
        raise NotImplementedError
    def epoch_update(self):
        """
        In theory no new data arrives at this point, so it takes no inputs.
        
        Purpose: gather the metrics accumulated over the whole epoch across GPUs, then return the final result.
        """
        raise NotImplementedError
    def recovery(self):
        raise NotImplementedError


def drop_unknown_sources(pred, target):
    """Keep only samples whose source label is known (>= 0).

    AI images of unknown generator (e.g. Pixiv AI works) carry source label -100;
    they count for detection but not for source attribution.
    """
    flat_pred = pred.view(-1)
    flat_target = target.view(-1)
    known = flat_target >= 0
    return flat_pred[known], flat_target[known]




    
