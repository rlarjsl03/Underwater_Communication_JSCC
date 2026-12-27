"""Segmentation loss and global confusion-matrix IoU."""

import torch
from torch.nn import functional as F


def _valid_targets(target, classes, ignore_index):
    valid = target != ignore_index
    if bool(((target < 0) | (target >= classes))[valid].any()):
        raise ValueError("target contains a class outside the declared training map")
    return valid


def segmentation_loss(logits, target, *, ignore_index=255, foreground_weight=2.0):
    if logits.ndim != 4 or logits.shape[1] != 2 or target.shape != (logits.shape[0], *logits.shape[2:]):
        raise ValueError("expected binary logits [B,2,H,W] and mask [B,H,W]")
    if foreground_weight <= 0:
        raise ValueError("foreground weight must be positive")
    valid = _valid_targets(target, logits.shape[1], ignore_index)
    if not bool(valid.any()):
        return logits.sum() * 0.
    weights = logits.new_tensor([1., foreground_weight])
    ce = F.cross_entropy(logits, target, weight=weights, ignore_index=ignore_index)
    probabilities = logits.softmax(dim=1)[:, 1] * valid
    positive = (target == 1) & valid
    dice = (2 * (probabilities * positive).sum() + 1) / (probabilities.sum() + positive.sum() + 1)
    return ce + (1 - dice)


def confusion_matrix(prediction, target, classes=2, ignore_index=255):
    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes differ")
    valid = _valid_targets(target, classes, ignore_index)
    choice = prediction[valid]
    if bool(((choice < 0) | (choice >= classes)).any()):
        raise ValueError("prediction contains an out-of-range class")
    return torch.bincount(classes * target[valid].long() + choice.long(), minlength=classes ** 2).reshape(
        classes, classes)


def iou_summary(matrix, pipeline=1):
    intersection = matrix.diag()
    union = matrix.sum(0) + matrix.sum(1) - intersection
    per_class = [float(i / u) if u else None for i, u in zip(intersection, union)]
    present = [value for value in per_class if value is not None]
    return {"background_iou": per_class[0], "pipeline_iou": per_class[pipeline],
            "miou": sum(present) / len(present) if present else None, "valid_pixels": int(matrix.sum()),
            "pipeline_gt_pixels": int(matrix[pipeline].sum()), "pipeline_union_pixels": int(union[pipeline]),
            "pipeline_pred_pixels": int(matrix[:, pipeline].sum())}
