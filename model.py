import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 1. Convolutional layer: Looks for small patterns like edges or curves
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        # 2. Max Pool: Shrinks the image to focus on the most important features
        self.pool = nn.MaxPool2d(2, 2)
        # 3. Fully Connected layer: The "decision maker" that classifies the patterns
        # We'll assume input images are 32x32 for this example
        self.fc1 = nn.Linear(16 * 16 * 16, 10) 

    def forward(self, x):
        # Apply layers with an "activation function" (ReLU) to help it learn complex patterns
        x = self.pool(F.relu(self.conv1(x)))
        x = x.view(-1, 16 * 16 * 16) # Flatten the 3D image into a 1D line for the final layer
        x = self.fc1(x)
        return x