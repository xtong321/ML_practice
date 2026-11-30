"""
https://neetcode.io/problems/word-embeddings/question

An embedding table is simply a matrix of shape (vocab_size, embed_dim). 
To look up the embedding for a token ID, you index into the matrix: embedding[token_id].

Given a pre-initialized embedding matrix and a list of token IDs, 
return the corresponding embedding vectors.

Inputs:
embeddings - a 2D NumPy array of shape (vocab_size, embed_dim)
token_ids - a 1D NumPy array of integer token IDs

Output: A 2D NumPy array of shape (len(token_ids), embed_dim). Round to 5 decimal places.

Example:
Input:
embeddings = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
token_ids = [2, 0, 1]

Output: [[0.5, 0.6], [0.1, 0.2], [0.3, 0.4]]

An embedding matrix E has shape (V,d), where each row is a 
d-dimensional vector for one token. Looking up token i is just selecting row 
i from E:
embed(token_ids)=E[token_ids]

This is equivalent to multiplying a one-hot vector by E, but indexing is 
O(1) per token versus O(V) for the matrix multiply. The embedding vectors 
are learned parameters: during training, backpropagation updates only the 
rows that were looked up in each batch.

Intuition
Embedding lookup is a single line of NumPy fancy indexing. 
Given an embedding matrix and a list of token IDs, 
we return the rows at those indices.
"""

import numpy as np
from numpy.typing import NDArray


class Solution:
    def lookup(self, embeddings: NDArray[np.float64], token_ids: NDArray[np.int64]) -> NDArray[np.float64]:
        # embeddings: (vocab_size, embed_dim) matrix
        # token_ids: 1D array of integer token IDs
        # Return the embedding vectors for the given token IDs
        # return np.round(your_answer, 5)
        #pass
        return np.round(embeddings[token_ids], 5)
