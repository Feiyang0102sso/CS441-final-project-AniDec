# Pixel-level error analysis (inpainting images)

- source: `output_dir/refiner_ft_20261124-180656/eval_full/per_image.csv`

### Overall

| metric | value |
|---|---|
| images | 1527 |
| mean F1 | 0.7968 |
| median F1 | 0.8947 |
| 10th pct F1 | 0.4483 |
| 25th pct F1 | 0.7449 |
| share F1 < 0.3 | 0.0694 |
| mean precision | 0.8216 |
| mean recall | 0.8116 |
| mean pixel AUC | 0.9582 |
| mean tampered area | 0.3059 |
| mean predicted area | 0.3083 |

### Failure modes (first match wins)

- **whole_image**: predicted area >= 0.9 (treated like a text-to-image fake)
- **missed**: recall < 0.1
- **good**: F1 >= 0.8
- **over_seg**: precision < 0.5
- **under_seg**: recall < 0.5
- **partial**: everything else

`F1 pts lost` sums to 100 x (1 - mean F1): the largest value is the first thing to fix.

### By failure mode

| group | images | share | F1 | IoU | precision | recall | AUC | GT area | pred area | F1 pts lost |
|---|---|---|---|---|---|---|---|---|---|---|
| whole_image | 7 | 0.0046 | 0.3562 | 0.2411 | 0.2412 | 0.9998 | 0.7665 | 0.2398 | 0.9911 | 0.2951 |
| missed | 55 | 0.0360 | 0.0340 | 0.0179 | 0.1309 | 0.0251 | 0.7215 | 0.0879 | 0.0516 | 3.4793 |
| over_seg | 110 | 0.0720 | 0.3713 | 0.2427 | 0.2979 | 0.6220 | 0.8917 | 0.0492 | 0.1328 | 4.5286 |
| under_seg | 91 | 0.0596 | 0.4902 | 0.3316 | 0.8161 | 0.3644 | 0.8930 | 0.1563 | 0.0671 | 3.0382 |
| partial | 206 | 0.1349 | 0.7215 | 0.5678 | 0.7663 | 0.7211 | 0.9505 | 0.1697 | 0.1589 | 3.7571 |
| good | 1058 | 0.6929 | 0.9246 | 0.8641 | 0.9271 | 0.9270 | 0.9858 | 0.3837 | 0.3852 | 5.2241 |

### By tampered area

| group | images | share | F1 | IoU | precision | recall | AUC | GT area | pred area | F1 pts lost |
|---|---|---|---|---|---|---|---|---|---|---|
| 00-05% | 246 | 0.1611 | 0.4935 | 0.3820 | 0.5209 | 0.5662 | 0.9160 | 0.0256 | 0.0513 | 8.1604 |
| 05-10% | 153 | 0.1002 | 0.6791 | 0.5599 | 0.7434 | 0.6804 | 0.9452 | 0.0711 | 0.0776 | 3.2156 |
| 10-20% | 183 | 0.1198 | 0.7584 | 0.6486 | 0.8080 | 0.7673 | 0.9609 | 0.1438 | 0.1457 | 2.8950 |
| 20-40% | 372 | 0.2436 | 0.8749 | 0.7964 | 0.8849 | 0.8891 | 0.9755 | 0.3094 | 0.3187 | 3.0481 |
| 40-100% | 573 | 0.3752 | 0.9200 | 0.8658 | 0.9349 | 0.9158 | 0.9677 | 0.5383 | 0.5254 | 3.0033 |

### By generator

| group | images | share | F1 | IoU | precision | recall | AUC | GT area | pred area | F1 pts lost |
|---|---|---|---|---|---|---|---|---|---|---|
| FLUX | 509 | 0.3333 | 0.7564 | 0.6667 | 0.7862 | 0.7729 | 0.9401 | 0.3059 | 0.3046 | 8.1199 |
| SD | 509 | 0.3333 | 0.7952 | 0.7184 | 0.8208 | 0.8182 | 0.9581 | 0.3059 | 0.3172 | 6.8265 |
| SDXL | 509 | 0.3333 | 0.8387 | 0.7578 | 0.8579 | 0.8437 | 0.9764 | 0.3059 | 0.3031 | 5.3760 |

### By subset

| group | images | share | F1 | IoU | precision | recall | AUC | GT area | pred area | F1 pts lost |
|---|---|---|---|---|---|---|---|---|---|---|
| generated | 1527 | 1.0000 | 0.7968 | 0.7143 | 0.8216 | 0.8116 | 0.9582 | 0.3059 | 0.3083 | 20.3224 |

### Threshold or features?

| metric | value |
|---|---|
| images with F1 < 0.5 | 179 |
| ... of which pixel AUC >= 0.95 (threshold / calibration) | 38 |
| ... of which pixel AUC < 0.95 (ranking / features) | 141 |
| mean F1 at val-tuned threshold | 0.7979 |
| mean F1 at 0.5 | 0.7968 |
