import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
from torchvision import datasets, transforms
from torchvision.utils import make_grid
from statsmodels.stats.proportion import proportions_ztest
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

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

#Calculate per-class accuracy
classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

results = []
for class_idx, class_name in enumerate(classes):
    mask = (all_labels == class_idx)
    correct = (all_predictions[mask] == all_labels[mask]).sum().item()
    total = mask.sum().item()
    accuracy = correct / total
    
    results.append({
        'class': class_name,
        'total': total,
        'correct': correct,
        'accuracy': round(accuracy, 4)
    })

df_results = pd.DataFrame(results)

# best class — automobile
best_correct = 914
best_total = 1000

# worst class — cat
worst_correct = 586
worst_total = 1000

z_stat, p_value = proportions_ztest(
    [best_correct, worst_correct],
    [best_total, worst_total]
)

cm = confusion_matrix(all_labels, all_predictions)

# Plot heatmap 
plt.figure(figsize=(12, 10))
sns.heatmap(cm, 
            annot=True, 
            fmt='d',
            cmap='Blues',
            xticklabels=classes,
            yticklabels=classes)
plt.title('CIFAR-10 Confusion Matrix — Bias Audit', fontsize=14)
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('outputs/confusion_matrix.png', dpi=150)
plt.show()

df_results_sorted = df_results.sort_values('accuracy')

colors = ['#D85A30' if acc < 0.75 else '#1D9E75' 
          for acc in df_results_sorted['accuracy']]

plt.figure(figsize=(10, 6))
plt.barh(df_results_sorted['class'], df_results_sorted['accuracy'], color=colors)
plt.axvline(x=0.75, color='black', linestyle='--', linewidth=1, label='75% threshold')
plt.axvline(x=df_results['accuracy'].mean(), color='gray', linestyle='--', 
            linewidth=1, label=f"Mean: {df_results['accuracy'].mean():.1%}")
plt.xlabel('Accuracy')
plt.title('Per-Class Accuracy — CIFAR-10 Bias Audit\nRed = below 75% threshold')
plt.legend()
plt.xlim(0, 1)
plt.tight_layout()
plt.savefig('outputs/per_class_accuracy.png', dpi=150)
plt.show()