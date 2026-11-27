"""
https://neetcode.io/problems/handwritten-digit-classifier/question
Sample handwritten digits from the MNIST dataset. From Wikipedia (CC BY-SA)

Wire up this feedforward pipeline:
Input(784)→Linear(512)→ReLU→Dropout(0.2)→Linear(10)→Sigmoid

The raw pixel values arrive as a flat 784-element vector (28×28). The hidden 
layer projects to 512 features, ReLU introduces nonlinearity, 
and dropout (20 %) regularizes. The final 10 sigmoid outputs each 
represent the confidence that the image shows that digit (0 through 9).

Input:

images - a batch of flattened grayscale digit images, shape (B, 784) where 
B≥1. Each element is a pixel intensity.
Define all layers in the constructor (__init__) and connect them in forward(). 
Do not implement training, gradient descent, or any optimizer logic.


Concept
The handwritten digit classifier is the "hello world" of deep learning. It takes a flattened 
28×28=784-dimensional MNIST image and predicts which digit (0-9) it represents.

The architecture is a two-layer MLP:

Linear (784→512): projects the high-dimensional pixel space into a learned 512-dimensional representation
ReLU: introduces non-linearity so the network can learn curved decision boundaries between digits
Dropout (p=0.2): randomly zeros 20% of activations during training. This forces the 
network to spread information across neurons rather than relying on a few. During evaluation, dropout is turned off.
Linear (512→10): projects to 10 class scores, one per digit
Sigmoid: squashes each score to (0,1)
Dropout is a form of regularization. Without it, the 400,000+ parameters 
(784×512+512×10) can easily memorize the training data. With dropout, 
the network must learn robust features that survive random neuron removal.

Despite its simplicity, this architecture achieves over 97% accuracy on MNIST.
 More complex architectures (CNNs) push this above 99%, but the MLP approach teaches the core pattern.

"""


import torch
import torch.nn as nn
from torchtyping import TensorType

class Solution(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.first_linear = nn.Linear(784, 512)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.2)
        self.projection = nn.Linear(512, 10)
        self.sigmoid = nn.Sigmoid()

    def forward(self, images: TensorType[float]) -> TensorType[float]:
        torch.manual_seed(0)
        x = self.first_linear(images)   # (batch, 784) -> (batch, 512)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.projection(x)          # (batch, 512) -> (batch, 10)
        x = self.sigmoid(x)
        return torch.round(x, decimals=4)