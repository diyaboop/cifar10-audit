import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np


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

predictions = []
true_labels = []
confidences = []
for batch_images, batch_labels in test_loader:
    val_output = model(batch_images)
    predictions.append(val_output.argmax(dim=1))
    true_labels.append(batch_labels)
    confidences.append(torch.softmax(val_output, dim=1).max(dim=1).values)

all_predictions = torch.cat(predictions)
all_labels = torch.cat(true_labels)
all_confidences = torch.cat(confidences)
correct_mask = (all_predictions == all_labels) 
correct = correct_mask.sum().item()

# Define 10 confidence buckets
bucket_boundaries = np.linspace(0, 1, 11)  # [0, 0.1, 0.2, ..., 1.0]
bucket_accuracies = []
bucket_confidences = []
bucket_counts = []

all_confidences_np = all_confidences.detach().numpy()
correct_mask_np = correct_mask.numpy()

for i in range(len(bucket_boundaries) - 1):
    low  = bucket_boundaries[i]
    high = bucket_boundaries[i + 1]
    
    # find predictions whose confidence falls in this bucket
    in_bucket = (all_confidences_np >= low) & (all_confidences_np < high)
    count = in_bucket.sum()
    
    if count > 0:
        # actual accuracy of predictions in this bucket
        actual_accuracy = correct_mask_np[in_bucket].mean()
        avg_confidence  = all_confidences_np[in_bucket].mean()
    else:
        actual_accuracy = 0
        avg_confidence  = (low + high) / 2
    
    bucket_accuracies.append(actual_accuracy)
    bucket_confidences.append(avg_confidence)
    bucket_counts.append(count)
    print(f"Confidence {low:.1f}-{high:.1f}: {count} predictions, actual accuracy: {actual_accuracy:.2%}")

    plt.figure(figsize=(8, 8))

# perfect calibration diagonal
plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Perfect calibration')

# actual calibration
plt.bar(bucket_boundaries[:-1], bucket_accuracies, 
        width=0.1, align='edge', alpha=0.7, 
        color='#534AB7', label='Model accuracy')

# confidence line
plt.plot(bucket_confidences, bucket_accuracies, 
         color='#D85A30', marker='o', linewidth=2, label='Actual accuracy')

plt.xlabel('Confidence')
plt.ylabel('Actual Accuracy')
plt.title('Reliability Diagram — CIFAR-10 Calibration Audit')
plt.legend()
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig('outputs/reliability_diagram.png', dpi=150)
plt.show()