# train_alzheimer.py
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import os

# Paths (update these)
train_dir = r"C:\Users\koran\clinets\teju\project_test\robo flow\train"
test_dir = r"C:\Users\koran\clinets\teju\project_test\robo flow\test"
save_model_path = "alzheimer_model.pth"

# Data transforms (ImageNet standard for ResNet)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Datasets
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
test_dataset = datasets.ImageFolder(test_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Model (ResNet18 fine-tuning)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)  # ✅ fixed warning
model.fc = nn.Linear(model.fc.in_features, len(train_dataset.classes))  # multi-class
model = model.to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
for epoch in range(10):  # 10 epochs
    model.train()
    running_loss, correct = 0.0, 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()

    acc = 100 * correct / len(train_dataset)
    print(f"Epoch [{epoch+1}/10] Loss: {running_loss/len(train_loader):.4f}, Train Acc: {acc:.2f}%")

# Save model
torch.save(model.state_dict(), save_model_path)
print(f"Model saved to {save_model_path}")
