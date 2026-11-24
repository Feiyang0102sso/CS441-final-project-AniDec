"""Localization (mask) loss: edge-weighted BCE + Dice.

Why not plain BCE: inpainted regions cover 2-60 % of an image, so a mean over all pixels is
dominated by easy background pixels, and shrinking the predicted region costs BCE little
while IoU drops a lot. Two fixes:
    - Dice on partially-tampered (inpainting) masks optimizes the overlap itself.
      Masks that are all 0 (real) or all 1 (text-to-image) are skipped: Dice says nothing there.
    - Pixels in a band around the region border (edge_mask from EdgeMaskGenerator, enabled
      with --edge_mask_width) get EDGE_WEIGHT-times more weight in BCE, for sharper borders.
"""
import torch
import torch.nn.functional as F

# ================== Constants ==================
DEFAULT_DICE_WEIGHT = 1.0
DEFAULT_EDGE_WEIGHT = 4.0  # border pixels count (1 + 4) = 5 times in BCE
DICE_EPSILON = 1.0  # smoothing, avoids 0 / 0


def edge_weighted_bce(logits, mask, edge_mask, edge_weight):
    """Mean BCE where border pixels weigh (1 + edge_weight); plain BCE if edge_mask is None."""
    bce_map = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
    if edge_mask is None:
        return bce_map.mean()
    weights = 1.0 + edge_weight * edge_mask
    return (bce_map * weights).sum() / weights.sum()


def partial_mask_dice(logits, mask):
    """Soft Dice loss averaged over masks that contain both tampered and authentic pixels.

    Returns 0 (still attached to the graph) when the batch has no such mask.
    """
    probs = torch.sigmoid(logits)
    batch_size = mask.shape[0]
    flat_mask = mask.view(batch_size, -1)
    flat_probs = probs.view(batch_size, -1)

    # Partial = at least one tampered and one authentic pixel
    has_tampered = flat_mask.max(dim=1).values > 0.5
    has_authentic = flat_mask.min(dim=1).values < 0.5
    is_partial = torch.logical_and(has_tampered, has_authentic)
    if not bool(is_partial.any()):
        return logits.sum() * 0.0

    partial_probs = flat_probs[is_partial]
    partial_mask = flat_mask[is_partial]
    intersection = (partial_probs * partial_mask).sum(dim=1)
    total = partial_probs.sum(dim=1) + partial_mask.sum(dim=1)
    dice = (2.0 * intersection + DICE_EPSILON) / (total + DICE_EPSILON)
    return (1.0 - dice).mean()


def mask_loss(logits, mask, edge_mask=None, dice_weight=DEFAULT_DICE_WEIGHT,
              edge_weight=DEFAULT_EDGE_WEIGHT):
    """Edge-weighted BCE + dice_weight * Dice, computed in float32 (safe under AMP).

    Args:
        logits (Tensor): B x 1 x H x W raw mask predictions.
        mask (Tensor): B x 1 x H x W ground truth, 1 = tampered.
        edge_mask (Tensor | None): B x 1 x H x W border band, 1 = near a region border.
    """
    logits = logits.float()
    mask = mask.float()
    if edge_mask is not None:
        edge_mask = edge_mask.float()
    bce = edge_weighted_bce(logits, mask, edge_mask, edge_weight)
    dice = partial_mask_dice(logits, mask)
    return bce + dice_weight * dice
