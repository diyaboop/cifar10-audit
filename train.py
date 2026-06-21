import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#Convert CIFAR files into a tensor of 4-dimenions (no. of images, height, width, color channels)
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010))  # CIFAR specific values
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010))  # CIFAR specific values
])

#Train Data
train_data = datasets.CIFAR10(root='cnn_data', train=True, download=True, transform=transform_train)

#Test Data
test_data = datasets.CIFAR10(root='cnn_data', train=False, download=True, transform=transform_test)

#Create a small batch size for images
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

#Define the CNN
class CIFAR10Classifier(nn.Module):
    def __init__(self):
        super(CIFAR10Classifier, self).__init__()
        self.conv1 = nn.Conv2d(3,32,kernel_size=3)
        self.conv2 = nn.Conv2d(32,64,kernel_size=3)
        self.conv3 = nn.Conv2d(64,128,kernel_size=3)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.fc1 = nn.Linear(2048,256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256,10)

    def forward(self,x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.relu(self.bn3(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x
    
#Creating instance of model
model = CIFAR10Classifier()
loss_model = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr =0.001)  #weight_decay adds L2 regularization
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', patience=5, factor=0.5
)

#Training loop
epochs = 20
loss_per_epoch = []
val_loss_epoch = []
best_val_loss = float('inf')
patience = 20
counter = 0

for epoch in range(epochs):
    loss_this_epoch = []
    correct = 0
    total = 0
    for batch_images, batch_labels in train_loader:
        model.train() #set model to training mode
        optimizer.zero_grad() #clear old gradients
        output = model(batch_images) #forward pass, get logits
        loss = loss_model(output,batch_labels) #compute loss
        loss.backward() #compute gradients
        optimizer.step() #update weights
        loss_this_epoch.append(loss.item())
    loss_per_epoch.append(sum(loss_this_epoch)/len(loss_this_epoch))

    #Evaluating model
    model.eval()
    val_losses_this_epoch = []
    with torch.no_grad():
        for batch_images, batch_labels in test_loader:
            val_output = model(batch_images)
            val_loss   = loss_model(val_output, batch_labels)
            val_losses_this_epoch.append(val_loss.item())
            predictions = val_output.argmax(dim=1)
            correct += (predictions == batch_labels).sum().item()
            total += batch_labels.size(0)
    val_loss_epoch.append(sum(val_losses_this_epoch)/len(val_losses_this_epoch))
    
    print(f"epoch:{epoch}, loss:{loss_per_epoch[-1]:.4f}, val_loss:{val_loss_epoch[-1]:.4f}")
    accuracy = correct/total        
    print(f"\nTest Accuracy: {accuracy:.2%}")

    scheduler.step(val_loss_epoch[-1])

import os
os.makedirs('outputs', exist_ok=True)
torch.save(model.state_dict(), 'outputs/cifar10_model.pth')
torch.save({
    'model_state_dict': model.state_dict(),
    'class_names': train_data.classes,
    'accuracy': accuracy
}, 'outputs/cifar10_checkpoint.pth')
print(f"Model saved — final accuracy: {accuracy:.2%}")

# Plot loss curve
plt.figure(figsize=(10, 5))
plt.plot(loss_per_epoch, label='Train Loss', color='#534AB7', linewidth=2)
plt.plot(val_loss_epoch, label='Val Loss', color='#D85A30', linewidth=2)
plt.title('CIFAR-10 Training — Loss Curves')
plt.xlabel('Epoch')
plt.ylabel('Cross-Entropy Loss')
plt.legend()
plt.tight_layout()
plt.savefig('outputs/training_curve.png', dpi=150)
plt.show()
print("Training curve saved")