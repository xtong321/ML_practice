"""
https://neetcode.io/problems/positional-encoding/question

Transformers process all tokens in parallel. Unlike RNNs, 
they don't read left-to-right. Without positional information, 
the sentence "dog bites man" would be identical to "man bites dog." 
Positional encoding solves this by injecting position information into 
the embeddings using sine and cosine waves at different frequencies.


Implement sinusoidal positional encoding from the original Attention Is All You Need paper. For each position 
pos and dimension index i:

PE(pos,2i) = sin( pos / (10000^(2i/d model)))
​PE(pos,2i+1)=cos( pos / (10000^(2i/d model)))
​
Each dimension uses a different frequency: low dimensions 
oscillate fast (capturing fine position differences), while 
high dimensions oscillate slowly (capturing broad position patterns). 
This gives the model a unique "fingerprint" for every position.

Inputs:
seq_len - number of positions (rows) where seq_len > 0
d_model - dimension of the encoding (columns, always even) where d_model > 0
Output: A 2D NumPy array of shape (seq_len, d_model). Round all values to 5 decimal places.

Example:
Input:
seq_len = 2
d_model = 4

Output: [[0.0, 1.0, 0.0, 1.0],
         [0.84147, 0.5403, 0.01, 0.99995]]
"""

import numpy as np
from numpy.typing import NDArray


class Solution:
    def get_positional_encoding(self, seq_len: int, d_model: int) -> NDArray[np.float64]:
        # PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
        # PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
        #
        # Hint: Use np.arange() to create position and dimension index vectors,
        # then compute all values at once with broadcasting (no loops needed).
        # Assign sine to even columns (PE[:, 0::2]) and cosine to odd columns (PE[:, 1::2]).
        # Round to 5 decimal places.
        PE = np.zeros((seq_len, d_model))
        position = np.arange(seq_len).reshape(-1, 1)       # (seq_len, 1)
        div_term = 10000 ** (np.arange(0, d_model, 2) / d_model)  # (d_model/2,)
        PE[:, 0::2] = np.sin(position / div_term)           # Even indices: sine
        PE[:, 1::2] = np.cos(position / div_term[:PE[:, 1::2].shape[1]])  # Odd indices: cosine
        
        return np.round(PE, 5)
