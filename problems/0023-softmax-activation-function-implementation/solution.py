import math

# O(n) time | O(n) space
def softmax(scores: list[float]) -> list[float]:
    # empty case 
    if not scores:
        return []

    # subtract the max score from each value before exponentiating 
    m = max(scores)
    # calculate exponentials shifted scores
    exps = [math.exp(x-m) for x in scores]
    # total mass for normalization 
    total = sum(exps)
    # normalize into probablities 
    normProbs = [e/total for e in exps]
    
    return normProbs

