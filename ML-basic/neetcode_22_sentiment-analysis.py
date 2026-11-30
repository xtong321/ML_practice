"""
https://neetcode.io/problems/sentiment-analysis/question

Can a neural network tell if a movie review is positive or negative? 
That's sentiment analysis, one of the first NLP tasks that deep learning crushed. 
This is your first complete NLP pipeline, and after this, you'll learn the 
attention mechanism that makes modern LLMs possible. You'll build a 
Bag of Words classifier with this architecture:

Embedding(V,16) → mean(dim=1) → Linear(16,1) → Sigmoid

The embedding layer maps each token ID to a learned 16-dimensional 
vector. Averaging across the sequence collapses variable-length 
input into a fixed-size representation. The linear layer + sigmoid 
outputs a probability between 0 (negative) and 1 (positive).

Your model should embed tokens into 16-dimensional vectors, average those 
vectors across the sequence dimension to collapse variable-length input into 
one fixed-size vector, then pass the result through a single linear neuron and 
a sigmoid. This "average-then-classify" approach is what NLP practitioners call a Bag of Words model.

Write the __init__ constructor (defining all layers) and the forward() method (returning a value in 
[0,1]: 0 = fully negative, 1 = fully positive). Do not include any training logic.

Inputs:
vocabulary_size - total number of unique tokens the embedding layer must support (determines the embedding table size)
x - integer token-ID tensor of shape (batch_size, sequence_length), where each element is in [0, vocabulary_size)

Example:
Input:
vocabulary_size = 170,000
x = [
  [2.0, 7.0, 14.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],    // "The movie was okay"
  [1.0, 4.0, 12.0, 3.0, 10.0, 5.0, 15.0, 11.0, 6.0, 9.0, 13.0, 7.0] // "I don't think anyone should ever waste their money on this movie"
]

Output: [
  [0.5], [0.1]
]

Concept
Sentiment analysis classifies text as positive or negative. This problem uses a simple but effective embedding bag architecture:

Embed each word using nn.Embedding, producing a matrix of shape 
(B,T,d) where B is batch size, T is sequence length, and d is embedding dimension.
Average all word embeddings in each sentence across the sequence dimension (dim=1), 
producing a single vector of shape (B,d) per sentence.
Project this averaged vector to a single score using nn.Linear.
Sigmoid converts the score to a probability.

"""

import torch
import torch.nn as nn
from torchtyping import TensorType

class Solution(nn.Module):
    def __init__(self, vocabulary_size: int):
        super().__init__()
        torch.manual_seed(0)
        # Layers: Embedding(vocabulary_size, 16) -> Linear(16, 1) -> Sigmoid
        self.embedding_layer = nn.Embedding(vocabulary_size, 16)
        self.linear_layer = nn.Linear(16, 1)
        self.sigmoid_layer = nn.Sigmoid()

    def forward(self, x: TensorType[int]) -> TensorType[float]:
        # Hint: The embedding layer outputs a B, T, embed_dim tensor
        embeddings = self.embedding_layer(x)
        
        # but you should average it into a B, embed_dim tensor before using the Linear layer
        averaged = torch.mean(embeddings, dim=1)
        projected = self.linear_layer(averaged)

        # sigmoid
        res = self.sigmoid_layer(projected)

        # Return a B, 1 tensor and round to 4 decimal places
        return torch.round(res, decimals=4)
