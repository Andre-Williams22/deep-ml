import numpy as np

# O(n) time | O(n) space
def expected_calibration_error(y_true, y_prob, n_bins=10):
    """
    Calculate the Expected Calibration Error (ECE).
    
    Args:
        y_true: List or array of true binary labels (0 or 1)
        y_prob: List or array of predicted probabilities for the positive class
        n_bins: Number of bins for grouping predictions (default: 10)
    
    Returns:
        float: ECE value rounded to 3 decimal places
    """
    # Your code here
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    # assign each sample to a bin 
    bin_idx = np.ceil(y_prob * n_bins).astype(int) - 1
    # clamp probabilities of 0.0 to 1.0 
    bin_idx = np.clip(bin_idx, 0, n_bins-1)
    # accumulate weighted average
    ece = 0.0 
    for b in range(n_bins):
        # find samples in this bin 
        mask = bin_idx == b # vectorized comparison
        if not np.any(mask):
            continue 
        
        # avg predicted prob 
        conf = y_prob[mask].mean()
        # fraction of positive labels 
        acc = y_true[mask].mean()
        # prop of samples in the bin (weight)
        weights = mask.sum() / n
        ece += weights * abs(conf - acc)

    return round(ece, 3)

    