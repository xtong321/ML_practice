"""
https://neetcode.io/problems/batch-normalization/question

LayerNorm vs BatchNorm: LayerNorm normalizes across features within each sample (axis=1). BatchNorm normalizes across the batch for each feature (axis=0). This means BatchNorm depends on batch statistics and needs special handling for inference.

For a batch of inputs X with shape (batch_size, features):
Training mode:
μB = 1/N ∑ xi (mean across batch for each feature)
σB^2 = 1/N ∑(xi−μB)^ 2 (variance across batch)
x^ = (x − μB) / sqrt(σB^2 + ϵ)
y  = γ ⋅ x^ + β

During training, also update the running statistics (for later use in inference):
running_mean=(1−m)⋅running_mean+m⋅B
​running_var=(1−m)⋅running_var+m⋅σB^2
​
where m is the momentum (default 0.1).

Inference mode (training=False): Use the running statistics instead of batch statistics:
x^ = (x − running_mean) / sqrt(running_var + ϵ)

Key Takeaways
Batch normalization normalizes across the batch for each feature (axis=0), while layer normalization normalizes
 across features for each sample (axis=1). The axis flip changes everything about when and 
 where each technique works best.

The train/inference split is the hardest part: during training you use live batch statistics 
and update running estimates. During inference you use those accumulated running estimates because 
batch statistics from a single sample are meaningless.

Running statistics use an exponential moving average controlled by momentum. This smooths over 
the randomness of individual mini-batches while tracking the distribution as the network learns.
"""

import numpy as np
from typing import Tuple, List


class Solution:
    def batch_norm(self, x: List[List[float]], gamma: List[float], beta: List[float],
                   running_mean: List[float], running_var: List[float],
                   momentum: float, eps: float, training: bool) -> Tuple[List[List[float]], List[float], List[float]]:
        # During training: normalize using batch statistics, then update running stats
        # During inference: normalize using running stats (no batch stats needed)
        # Apply affine transform: y = gamma * x_hat + beta
        # Return (y, running_mean, running_var), all rounded to 4 decimals as lists
        #pass        
        """
        mean = np.mean(x)
        var = np.var(x)
        x_norm = (x-mean)/np.sqrt(var+eps)
        y = gamma * x_norm + beta
        """

        # array/list to np_array
        x = np.array(x)
        gamma = np.array(gamma)
        beta = np.array(beta)
        running_mean = np.array(running_mean, dtype=np.float64)
        running_var = np.array(running_var, dtype=np.float64)

        if training:
            batch_mean = np.mean(x, axis=0)
            batch_var = np.var(x, axis=0)
            x_hat = (x - batch_mean) / np.sqrt(batch_var + eps)
            running_mean = (1 - momentum) * running_mean + momentum * batch_mean
            running_var = (1 - momentum) * running_var + momentum * batch_var
        else:
            x_hat = (x - running_mean) / np.sqrt(running_var + eps)

        out = gamma * x_hat + beta
        return (np.round(out, 4).tolist(), np.round(running_mean, 4).tolist(), np.round(running_var, 4).tolist())
