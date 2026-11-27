"""
https://neetcode.io/problems/layer-normalization/question

Layer normalization normalizes the activations within a single training example across all features. Given an input vector 
x of dimension d:
x^i = (xi−μ)/sqrt(σ^2+ϵ)
 
where μ is the mean of x, σ^2 is the variance, and ϵ (typically 10^-5) prevents division by zero. 
After normalization, the output has zero mean and unit variance.

But here is the subtle part: we then apply an affine transformation with learned parameters 
γ (scale) and β (shift):
out_i = γ_i ⋅ x^i + β_i

Why learn parameters that could undo the normalization? Because the network might 
need activations with a non-zero mean or non-unit variance for certain layers. The 
γ and β parameters give it that flexibility. If normalization helps, the network keeps 
γ ≈ 1 and β ≈ 0. If not, it learns to compensate.

Layer norm differs from batch normalization in one critical way: 
batch norm normalizes across the batch dimension (each feature's statistics come from the batch), 
while layer norm normalizes across the feature dimension (each sample's statistics come from its own features). 
This makes layer norm independent of batch size and well-suited for transformers, 
where batch sizes vary and sequences have different lengths.
"""

import numpy as np
from numpy.typing import NDArray


class Solution:
    def forward(self, x: NDArray[np.float64], gamma: NDArray[np.float64], beta: NDArray[np.float64]) -> NDArray[np.float64]:
        # x: 1D feature vector
        # gamma: 1D scale parameter (same length as x)
        # beta: 1D shift parameter (same length as x)
        # eps = 1e-5
        # Normalize: x_hat = (x - mean) / sqrt(var + eps)
        # Scale and shift: out = gamma * x_hat + beta
        # return np.round(your_answer, 5)
        #pass
        eps = 1e-5
        mean = np.mean(x)
        var = np.var(x)
        x_norm = (x - mean) / np.sqrt(var + eps)
        out = gamma * x_norm + beta
        return np.round(out, 5)
