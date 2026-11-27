"""
You've built a single neuron, taught it to learn, and backpropagated 
through multiple layers. Now stack neurons into a real network. 
A Multi-Layer Perceptron is what you get when you connect layers of 
neurons end-to-end: the output of one layer feeds into the input of the next. 
This is the architecture behind everything from spam filters to image classifiers. 
Mathematically it's just repeated matrix multiplication with activations 
in between, but stacking layers lets the network learn patterns that a single neuron never could.

Implement the forward pass of an MLP from scratch with NumPy.
"""

import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:
    def forward(self, x: NDArray[np.float64], weights: List[NDArray[np.float64]], biases: List[NDArray[np.float64]]) -> NDArray[np.float64]:
        # x: 1D input array
        # weights: list of 2D weight matrices
        # biases: list of 1D bias vectors
        # Apply ReLU after each hidden layer, no activation on output layer
        # return np.round(your_answer, 5)
        #pass
        h = x
        for i in range(len(weights)):
            h = h @ weights[i] + biases[i]  # Linear transformation
            if i < len(weights) - 1:        # skip activation on the last layer
                h = np.maximum(0, h)        # ReLU on hidden layers only
        return np.round(h, 5)
