"""
https://neetcode.io/problems/rms-normalization/question

ou've implemented both LayerNorm and BatchNorm. Modern LLMs like Llama and Mistral
 use a simpler variant: RMS Normalization (Zhang & Sennrich, 2019). 
 It drops the mean subtraction entirely.

"""

import numpy as np
from typing import List


class Solution:
    def rms_norm(self, x: List[float], gamma: List[float], eps: float) -> List[float]:
        # Implement RMS Normalization (similar to LayerNorm but without mean centering or beta)
        # Normalize x, then scale by gamma
        # Return result rounded to 4 decimal places as a list
        #pass

        x = np.array(x)
        gamma = np.array(gamma)

        # RMS = sqrt(mean(x^2) + eps)
        rms = np.sqrt(np.mean(x ** 2) + eps)

        # Normalize
        x_hat = x / rms

        # Scale (no shift -- no beta!)
        y = gamma * x_hat
        return np.round(y, 4).tolist()
