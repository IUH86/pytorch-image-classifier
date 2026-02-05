import torch
import torch.optim as optim
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from model import SimpleCNN

# 1. Data Preparation
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=4, shuffle=True)

# 2. Initialize Model, Loss, and Optimizer
net = SimpleCNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(net.parameters(), lr=0.001)

# 3. Training Loop
print("Starting Training...")
for epoch in range(2): # We'll just do 2 rounds for speed
    for i, data in enumerate(trainloader, 0):
        inputs, labels = data
        optimizer.zero_grad() # Reset the gradients
        outputs = net(inputs) # Forward pass
        loss = criterion(outputs, labels) # Calculate error
        loss.backward() # Backward pass (calculate updates)
        optimizer.step() # Apply updates to weights

print("Finished Training")
torch.save(net.state_dict(), 'model_weights.pth')