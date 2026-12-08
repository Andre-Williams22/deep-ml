import numpy as np 

def incremental_mean(Q_prev, k, R):
    """
    Q_prev: previous mean estimate (float)
    k: number of times the action has been selected (int)
    R: new observed reward (float)
    Returns: new mean estimate (float)
    """
    # Your code here
    
    # new running average: Q_new = Q_prev + (R - Q_prev) * (1/k)

    # so (1/k) step size shrinks overtime, so the estimates basically stabilize 
    return np.float64(Q_prev) + (np.float64(R) - np.float64(Q_prev)) / k 