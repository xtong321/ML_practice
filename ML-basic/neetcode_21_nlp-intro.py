"""
https://neetcode.io/problems/nlp-intro/question

Given two equal-length lists of sentences (one positive, one negative), 
convert every word to its lexicographic rank (starting at 1) and pack the 
results into a single integer tensor of shape 2N×T, where T equals the 
word count of the longest sentence. Place all positive-sentence rows first (preserving order), then all negative-sentence rows.

Inputs:
positive - N strings expressing positive sentiment (e.g., product praise, happy tweets)
negative - N strings expressing negative sentiment (same count as positive)

Example 1:
Input:
positive = ["Dogecoin to the moon"]
negative = ["I will short Tesla today"]

Output: [
  [1.0, 7.0, 6.0, 4.0, 0.0],
  [2.0, 9.0, 5.0, 3.0, 8.0]
]

Concept
Neural networks cannot process raw text. They need numbers. 
NLP preprocessing converts strings into numerical tensors through a pipeline:

1) Tokenization: Split text into individual tokens (words in this case, 
though production systems use subword tokenizers like BPE).
2) Vocabulary construction: Collect all unique words, sort them, 
and assign each a unique integer ID starting from 1. We reserve 0 for padding.
3) Encoding: Replace each word with its integer ID.
4) Padding: Sentences have different lengths, but tensors must be rectangular. 
Shorter sequences are padded with zeros on the right so all sequences 
in a batch have the same length.

Why start IDs at 1? Because 0 is reserved as the padding token. Later, 
the model can use a mask to ignore these padding positions, 
so they do not affect attention scores or loss computation.

PyTorch provides nn.utils.rnn.pad_sequence to handle step 4. 
With batch_first=True, it returns a tensor of shape (N,T) where 
N is the number of sentences and T is the length of the longest sentence.
"""

import torch
import torch.nn as nn
from torchtyping import TensorType
from typing import List

class Solution:
    def get_dataset(self, positive: List[str], negative: List[str]) -> TensorType[float]:
        # 1. Build vocabulary: collect all unique words, sort them, assign integer IDs starting at 1
        # 2. Encode each sentence by replacing words with their IDs
        # 3. Combine positive + negative into one list of tensors
        # 4. Pad shorter sequences with 0s using nn.utils.rnn.pad_sequence(tensors, batch_first=True)
        #pass
        combined = positive + negative

        # Build vocabulary: sorted unique words -> integer IDs starting at 1
        vocabulary = sorted({word for sentence in combined for word in sentence.split()})
        word_to_id = {word: idx + 1 for idx, word in enumerate(vocabulary)}

        # Encode each sentence as a tensor of word IDs
        encoded = [torch.tensor([word_to_id[w] for w in s.split()]) for s in combined]

        # Pad shorter sequences with 0s so output is a rectangular tensor
        return nn.utils.rnn.pad_sequence(encoded, batch_first=True)
