"""Numerical and data-contract checks for the independent task baselines."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'script'))
import task_baselines as baseline
import unet_baseline as stable
import report_task_baselines as report


class BaselineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_loss_is_finite_with_empty_and_full_masks(self):
        logits = torch.zeros(2,1,4,4,requires_grad=True)
        targets = torch.stack([torch.zeros(1,4,4),torch.ones(1,4,4)])
        loss = baseline.losses(logits,targets,'localization')
        self.assertTrue(torch.isfinite(loss).all())
        loss.sum().backward()
        self.assertTrue((logits.grad[0]>0).all())
        self.assertTrue((logits.grad[1]<0).all())

    def test_mask_scores_use_strict_half_threshold_and_image_average(self):
        scores = baseline.pixel_scores(torch.tensor([[.5,.9],[.1,.8]]),torch.tensor([[1.,1.],[0.,0.]]),.5,True)
        self.assertEqual(scores['px_f1'],.5)
        self.assertAlmostEqual(scores['px_iou'],1/3)
        mean = baseline.pixel_metrics([scores,{'px_f1':1.,'px_iou':1.}])
        self.assertEqual(mean['f1'],.75)

    def test_unet_preserves_spatial_shape(self):
        model = baseline.UNet().eval()
        with torch.inference_mode():
            output = model(torch.zeros(2,3,64,64))
        self.assertEqual(tuple(output.shape),(2,1,64,64))

    def test_source_metric_ignores_unknown_and_handles_pixiv_real(self):
        scores = baseline.source_metrics([{'source_label':0,'source_pred':0}, {'source_label':-100,'source_pred':1}])
        self.assertEqual(scores['images'],1)
        self.assertEqual(scores['macro_f1'],1.)

    def test_loader_uses_joint_mask_and_excludes_unknown_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for folder in ('train','train-pixiv'):
                (root/folder).mkdir()
            image = np.full((16,16,3),128,dtype=np.uint8)
            mask = np.zeros_like(image); mask[:8] = 255
            for name in ('raw','SDXL_edit','SD_edit'):
                Image.fromarray(image).save(root/'train'/f'{name}.png')
            Image.fromarray(mask).save(root/'train/mask.png')
            (root/'train.json').write_text(json.dumps([{'raw':'train/raw.png','inpaint':['train/SDXL_edit.png'],'t2i':['train/SD_edit.png'],'mask':'train/mask.png'}]))
            (root/'train-pixiv.json').write_text(json.dumps([{'raw':None,'inpaint':None,'t2i':['train-pixiv/ai.png'],'mask':None}]))
            source = baseline.task_rows(root,'train','source')
            self.assertEqual([row['source_label'] for row in source],[0,2,3])
            rows = baseline.task_rows(root,'train','localization')
            data = baseline.TaskDataset(rows,root,'localization')
            for index,area in enumerate((0.,.5,1.)):
                rgb,target,_ = data[index]
                self.assertEqual(tuple(rgb.shape),(3,512,512))
                self.assertEqual(float(target.mean()),area)
                self.assertEqual(set(target.unique().tolist()),{0.,1.} if area==.5 else {area})
            with self.assertRaises(FileNotFoundError):
                data[3]

    def test_split_escape_is_rejected(self):
        with self.assertRaises(ValueError):
            baseline.safe_path(Path.cwd(),'train/../../outside.png','train')

    def test_dense_bf16_loss_uses_float32_reductions(self):
        logits=torch.zeros(1,1,512,512,dtype=torch.bfloat16,requires_grad=True)
        target=torch.ones(1,1,512,512)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            loss=stable.stable_loss(logits,target)
        self.assertEqual(loss.dtype,torch.float32)
        self.assertTrue(torch.isfinite(loss).all())
        loss.sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue((logits.grad<0).all())

    def test_probability_output_keeps_near_zero_logit_decisions(self):
        logits=torch.tensor([-.005,0.,.005],dtype=torch.bfloat16)
        probabilities=stable.probabilities(logits)
        self.assertEqual(probabilities.dtype,torch.float32)
        self.assertEqual((probabilities>.5).tolist(),[False,False,True])

    def test_csv_optional_auc_is_missing_for_full_generation_masks(self):
        rows=report.typed([{'path':'data512/test/text2image/example.png',
                           'label':'1','source_label':'1','px_f1':'1.0','px_iou':'1.0',
                           'px_precision':'1.0','px_recall':'1.0','px_auc':''}])
        self.assertNotIn('px_auc',rows[0])
        self.assertEqual(report.independent_pixels(rows),
                         {'images':1,'f1':1.,'iou':1.,'precision':1.,'recall':1.})


if __name__=='__main__':
    unittest.main()
