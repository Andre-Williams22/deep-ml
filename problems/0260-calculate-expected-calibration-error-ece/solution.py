import numpy as np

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
    
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)
    # expected callibration error 
    ece = 0.0  # weighted sum 

    for i in range(n_bins):
        # 1. Build the mask 
        low, hi = i / n_bins, (i+1) / n_bins
        # first bin includes both endpoints 
        if i == 0:
            # gets upper boundary 
            mask = (y_prob >= low) & (y_prob <= hi)
        else: 
            # subsequent bins exclude lower boundary
            mask = (y_prob > low) & (y_prob <= hi)
        # 2. Skip if it's empty 
        if not mask.any():
            continue 

        # 3. Compute weighted average   
        confidence = y_prob[mask].mean() # avg predicted probablities
        acc = y_true[mask].mean() # fraction of positives
        # weight gap here 
        ece += (mask.sum() / n) * abs(confidence - acc)

    return round(ece, 3)
        



