import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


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

#Load test data
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010))  # CIFAR specific values
])

# Load the CIFAR-10 test dataset
testset = torchvision.datasets.CIFAR10(
    root='cnn_data', 
    train=False, 
    download=True, 
    transform=transform_test
)
test_loader = torch.utils.data.DataLoader(
    testset, 
    batch_size=64, 
    shuffle=False, 
    num_workers=0
)

# Load the saved state dictionary
model.load_state_dict(torch.load('outputs/cifar10_model.pth'))
model.eval() # Set model to evaluation mode

#Perturbation functions

def add_noise(images, std):
    noise = torch.randn_like(images) * std
    return images + noise

def reduce_brightness(images, factor):
    return images * factor

def rotate_image(images, degrees):
    return torch.stack([torchvision.transforms.functional.rotate(img,degrees) for img in images])

def evaluate_with_perturbation(model, test_loader, perturbation_fn=None):
    all_predictions = []
    all_labels = []

    model.eval()
    with torch.no_grad():
        for batch_images, batch_labels in test_loader:
            if perturbation_fn is not None:
                batch_images = perturbation_fn(batch_images)
            val_output = model(batch_images)
            all_predictions.append(val_output.argmax(dim=1))
            all_labels.append(batch_labels)
    
    all_predictions = torch.cat(all_predictions)
    all_labels = torch.cat(all_labels)
    accuracy   = (all_predictions == all_labels).float().mean().item()
    return accuracy, all_predictions, all_labels
    
# Noise results
noise_levels = [0.1, 0.2, 0.3, 0.5, 0.8]
noise_accuracies = []

for std in noise_levels:
    acc, _, _ = evaluate_with_perturbation(
        model, test_loader, 
        perturbation_fn=lambda images, s=std: add_noise(images, s)
    )
    noise_accuracies.append(acc)

# Brightness results  
brightness_levels = [0.9, 0.7, 0.5, 0.3, 0.1]
brightness_accuracies = []

for factor in brightness_levels:
    acc, _, _ = evaluate_with_perturbation(
        model, test_loader,
        perturbation_fn=lambda images, f=factor: reduce_brightness(images, f)
    )
    brightness_accuracies.append(acc)

# Rotation results
rotation_levels = [5, 15, 30, 45, 60]
rotation_accuracies = []

for degrees in rotation_levels:
    acc, _, _ = evaluate_with_perturbation(
        model, test_loader,
        perturbation_fn=lambda images, d=degrees: rotate_image(images, d)
    )
    rotation_accuracies.append(acc)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('CIFAR-10 Robustness Audit — Accuracy Under Perturbation', fontsize=13)

axes[0].plot(noise_levels, noise_accuracies, color='#D85A30', marker='o', linewidth=2)
axes[0].set_title('Gaussian Noise')
axes[0].set_xlabel('Noise Std')
axes[0].set_ylabel('Accuracy')
axes[0].set_ylim(0, 1)
axes[0].axhline(0.8117, color='gray', linestyle='--', label='Baseline')
axes[0].legend()

axes[1].plot(brightness_levels, brightness_accuracies, color='#534AB7', marker='o', linewidth=2)
axes[1].set_title('Brightness Reduction')
axes[1].set_xlabel('Brightness Factor')
axes[1].invert_xaxis()
axes[1].set_ylabel('Accuracy')
axes[1].set_ylim(0, 1)
axes[1].axhline(0.8117, color='gray', linestyle='--', label='Baseline')
axes[1].legend()

axes[2].plot(rotation_levels, rotation_accuracies, color='#1D9E75', marker='o', linewidth=2)
axes[2].set_title('Rotation')
axes[2].set_xlabel('Degrees')
axes[2].set_ylabel('Accuracy')
axes[2].set_ylim(0, 1)
axes[2].axhline(0.8117, color='gray', linestyle='--', label='Baseline')
axes[2].legend()

plt.tight_layout()
plt.savefig('outputs/robustness_chart.png', dpi=150)
plt.show()