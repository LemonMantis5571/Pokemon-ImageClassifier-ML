import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split
from torchvision import transforms, models
from PIL import Image
from io import BytesIO
from sklearn.preprocessing import LabelEncoder
import joblib
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split


df = pd.read_parquet(
    "hf://datasets/GabeHD/pokemon-type-captions/data/train-00000-of-00001-6c3f0ec21a499f63.parquet")


def group_pokemon_types(type_string):
    """
    Group Pokemon types by extracting the primary type
    This reduces 147+ classes to ~18 primary types
    """

    primary_types = [
        'normal', 'water', 'fire', 'grass', 'electric', 'psychic',
        'fighting', 'poison', 'ground', 'flying', 'bug', 'rock',
        'ghost', 'dragon', 'dark', 'steel', 'fairy', 'ice'
    ]

    for ptype in primary_types:
        if f'{ptype}-type' in type_string:
            return ptype

    return 'unknown'


df['primary_type'] = df['text'].apply(group_pokemon_types)

print("\n" + "="*50)
print("PRIMARY TYPE DISTRIBUTION AFTER GROUPING:")
print("="*50)
primary_counts = df['primary_type'].value_counts().sort_values(ascending=False)
print(primary_counts)

le = LabelEncoder()
labels = torch.tensor(le.fit_transform(df['primary_type']))


def dict_to_pil(img_dict):
    """Convert image dictionary to PIL Image object"""
    return Image.open(BytesIO(img_dict['bytes'])).convert("RGB")


#
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # Direct resize instead of crop
    transforms.RandomHorizontalFlip(p=0.3),  # Reduced probability
    transforms.RandomRotation(10),  # Less rotation
    transforms.ColorJitter(brightness=0.1, contrast=0.1,
                           saturation=0.1, hue=0.05),  # Gentler
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
print("Processing images...")
images = torch.stack([transform(dict_to_pil(img)) for img in df["image"]])

# Calculate class weights for handling remaining imbalance
class_counts = Counter(labels.numpy())
total_samples = len(labels)
class_weights = []

print("\nClass weights (for handling remaining imbalance):")
for i, class_name in enumerate(le.classes_):
    count = class_counts[i]
    weight = total_samples / (len(le.classes_) * count)
    class_weights.append(weight)
    print(f"{class_name}: {count} samples, weight: {weight:.2f}")

class_weights = torch.FloatTensor(class_weights)


indices = np.arange(len(df))
train_idx, val_idx = train_test_split(
    indices,
    test_size=0.2,
    stratify=df['primary_type'],
    random_state=42
)

# Create datasets
train_images = images[train_idx]
train_labels = labels[train_idx]
val_images = images[val_idx]
val_labels = labels[val_idx]

train_dataset = TensorDataset(train_images, train_labels)
val_dataset = TensorDataset(val_images, val_labels)


train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")


def create_optimized_classifier(num_classes):

    model = models.resnet50(pretrained=True)

    for param in model.parameters():
        param.requires_grad = False

    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)
    )

    # Only train the new classifier layers
    for param in model.fc.parameters():
        param.requires_grad = True

    return model


def unfreeze_layers(model, unfreeze_from_layer=6):
    ct = 0
    for child in model.children():
        ct += 1
        if ct >= unfreeze_from_layer:
            for param in child.parameters():
                param.requires_grad = True


model = create_optimized_classifier(num_classes=len(le.classes_))

unfreeze_layers(model, unfreeze_from_layer=6)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(torch.cuda.get_device_name(0)
      if torch.cuda.is_available() else "No GPU found")
model.to(device)
print(f"Using device: {device}")


criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))


optimizer = optim.Adam([
    {'params': model.fc.parameters(), 'lr': 1e-4},
    {'params': [p for n, p in model.named_parameters() if "fc" not in n],
     'lr': 1e-5}
], weight_decay=1e-4)


scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6
)


print("Starting training...")


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


early_stopping = EarlyStopping(patience=15, min_delta=0.01)
best_val_acc = 0.0
train_losses = []
val_losses = []
val_accuracies = []

for epoch in range(100):

    model.train()
    running_loss = 0.0

    for batch_idx, (imgs, lbls) in enumerate(train_loader):
        imgs, lbls = imgs.to(device), lbls.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, lbls)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        running_loss += loss.item()

    # Validation phase
    model.eval()
    correct = 0
    total = 0
    val_loss = 0.0

    with torch.no_grad():
        for imgs, lbls in val_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            outputs = model(imgs)
            val_loss += criterion(outputs, lbls).item()

            _, predicted = torch.max(outputs, 1)
            total += lbls.size(0)
            correct += (predicted == lbls).sum().item()

    avg_train_loss = running_loss / len(train_loader)
    avg_val_loss = val_loss / len(val_loader)
    val_accuracy = 100 * correct / total

    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)
    val_accuracies.append(val_accuracy)

    scheduler.step(avg_val_loss)
    current_lr = optimizer.param_groups[0]['lr']

    if val_accuracy > best_val_acc:
        best_val_acc = val_accuracy
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch,
            'val_accuracy': val_accuracy,
            'class_names': le.classes_
        }, "./models/best_pokemon_grouped_classifier.pth")
        print(f"✓ New best validation accuracy: {val_accuracy:.2f}%")

    print(f"Epoch {epoch+1:3d}/100 | "
          f"Train Loss: {avg_train_loss:.4f} | "
          f"Val Loss: {avg_val_loss:.4f} | "
          f"Val Acc: {val_accuracy:5.2f}% | "
          f"LR: {current_lr:.2e}")

    # Early stopping check
    if early_stopping(avg_val_loss):
        print(f"\nEarly stopping triggered at epoch {epoch+1}")
        print(f"Best validation accuracy achieved: {best_val_acc:.2f}%")
        break

    # Stop if validation loss diverges significantly
    if len(val_losses) > 10 and avg_val_loss > min(val_losses[-10:]) + 0.2:
        print("\nValidation loss diverging significantly, stopping training")
        break


class_counts = Counter(df['text'])
print("Class distribution:")
for class_name, count in class_counts.most_common():
    print(f"{class_name}: {count}")


fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for i in range(8):
    img = dict_to_pil(df.iloc[i]['image'])
    axes[i//4, i % 4].imshow(img)
    axes[i//4, i % 4].set_title(df.iloc[i]['text'])
    axes[i//4, i % 4].axis('off')
plt.tight_layout()
plt.show()

# Check if classes are balanced
num_classes = len(le.classes_)
print(f"Number of classes: {num_classes}")
print(f"Average samples per class: {len(df) / num_classes:.1f}")


print("Training completed! Saving model...")


torch.save(model.state_dict(), "./models/pokemon_type_classifier_resnet50.pth")


joblib.dump(le, "./models/label_encoder.pkl")

print("Model saved as 'pokemon_type_classifier_resnet50.pth'")
print("Label encoder saved as 'label_encoder.pkl'")
