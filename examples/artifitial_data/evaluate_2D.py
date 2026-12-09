"""Small instance-matching example for the artificial 2D reference masks."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def evaluate_instances(truth, prediction, overlap, threshold=0.5):
    """Match instance masks on the supplied evaluation pixels.

    Parameters
    ----------
    truth, prediction : numpy.ndarray
        Aligned YX integer reference and predicted labels with zero as background.
    overlap : numpy.ndarray
        YX Boolean or binary mask of pixels to omit in both images. Use an
        all-zero mask to compare complete predicted instances.
    threshold : float, optional
        Minimum pairwise intersection over union, inclusive. Default is 0.5.

    Returns
    -------
    dict
        Counts, detection precision, recall and F1, and the mean and
        population standard deviation of matched IoUs.
        A metric with an empty denominator is NaN. Split and merge candidates
        are truth and predicted objects, respectively, whose paired intersections
        each cover at least 20% of both objects for two or more counterparts.

    Notes
    -----
    Match as many eligible pairs as possible, then maximize summed IoU.
    Instances without any evaluated pixels are excluded from matching.
    The detected count includes every predicted instance in the full plane.
    """
    valid = ~overlap.astype(bool)
    true_ids, true_indices = np.unique(truth[valid], return_inverse=True)
    pred_ids, pred_indices = np.unique(prediction[valid], return_inverse=True)
    counts = np.bincount(true_indices * len(pred_ids) + pred_indices,
                         minlength=len(true_ids)*len(pred_ids)).reshape(len(true_ids), len(pred_ids))
    true_area = counts.sum(axis=1)[true_ids != 0, None]
    pred_area = counts.sum(axis=0)[None, pred_ids != 0]
    intersection = counts[true_ids != 0][:, pred_ids != 0]
    iou = intersection / (true_area + pred_area - intersection)
    eligible = iou >= threshold
    rows, columns = linear_sum_assignment(eligible * (min(iou.shape) + 1 + iou), maximize=True)
    matches = iou[rows, columns]
    matches = matches[matches >= threshold]
    tp = len(matches)
    n_true, n_pred = iou.shape
    significant = (intersection >= 0.2 * true_area) & (intersection >= 0.2 * pred_area)
    return {
        "simulated": n_true, "detected": int(np.count_nonzero(np.unique(prediction))),
        "tp": tp, "fp": n_pred - tp, "fn": n_true - tp,
        "precision": tp/n_pred if n_pred else np.nan,
        "recall": tp/n_true if n_true else np.nan,
        "f1": 2*tp/(n_true+n_pred) if n_true+n_pred else np.nan,
        "mean_iou": matches.mean() if tp else np.nan,
        "std_iou": matches.std() if tp else np.nan,
        "split_candidates": int(np.count_nonzero(significant.sum(axis=1) > 1)),
        "merge_candidates": int(np.count_nonzero(significant.sum(axis=0) > 1)),
    }
