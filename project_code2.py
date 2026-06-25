import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import(
    confusion_matrix, classification_report, roc_curve, auc,
    accuracy_score, precision_score, recall_score, f1_score
)

import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import random

torch.manual_seed(42)
np.random.seed(42)

df = pd.read_csv("heartdisease_prediction_dataset.csv")
print("=" * 60)
print("HEART DISEASE PREDICTION CLASSIFICATION - ANN")
print("=" * 60)

print("[1] Dataset Shape:", df.shape)
print(f"\n[2] Class Distribution:\n{df['HeartDisease'].value_counts()}")
print(f"\n[3] Column Info: \n{df.dtypes}")
print(f"\n[4] First 5 rows:\n{df.head()}")
print(f"\n[5] Summary Statistics:\n{df.describe()}")

print(f"\n[6] Missing Values:\n{df.isnull().sum()}")
print(f"\n[7] Total Missing Values:\n{df.isnull().sum().sum()}")

df_enc = pd.get_dummies(df,columns=
                        ['Sex','ChestPainType','RestingECG','ExerciseAngina','ST_Slope'],
                        drop_first=True, dtype=int)
print('Shape after OHE:', df_enc.shape)
print('Columns:', list(df_enc.columns))
print(df_enc.head(5))

X = df_enc.drop('HeartDisease', axis=1)
y = df_enc['HeartDisease']

print('Feature columns (X):', list(X.columns))
print('Feature shape X:', X.shape)
print('Target shape y:', y.shape)
print('\nFirst 5 rows of X:')
print(X.head(5))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_scaled = torch.tensor(X_train_scaled, dtype=torch.float32)
X_test_scaled = torch.tensor(X_test_scaled, dtype=torch.float32)

y_train = torch.tensor(y_train.values, dtype=torch.float32).reshape(-1,1)
y_test = torch.tensor(y_test.values, dtype=torch.float32).reshape(-1,1)

train_dataset = TensorDataset(X_train_scaled, y_train)
test_dataset = TensorDataset(X_test_scaled, y_test)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

class HeartDiseaseANN(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(15, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)
    
model = HeartDiseaseANN()

criterion = nn.BCEWithLogitsLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 50

losses = []

for epoch in range(epochs):

    model.train()

    running_loss = 0

    for X_batch, y_batch in train_loader:

        optimizer.zero_grad()

        y_pred = model(X_batch)

        loss = criterion(y_pred, y_batch)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)

    losses.append(epoch_loss)

    print(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss:.4f}")

model.eval()

with torch.no_grad():

    y_pred = model(X_test_scaled)

    y_pred = torch.sigmoid(y_pred)

    y_pred = (y_pred >= 0.5).float()

accuracy = accuracy_score(
    y_test.numpy(),
    y_pred.numpy()
)

print(f"Accuracy: {accuracy:.2f}")

precision = precision_score(
    y_test.numpy(),
    y_pred.numpy()
)
print(f"Precision: {precision:.2f}")

recall = recall_score(
    y_test.numpy(),
    y_pred.numpy()
)
print(f"Recall: {recall:.2f}")

f1 = f1_score(
    y_test.numpy(),
    y_pred.numpy()
)
print(f"f1 score: {f1:.2f}")

print(
    classification_report(
        y_test.numpy(),
        y_pred.numpy()
    )
)

cm = confusion_matrix(
    y_test.numpy(),
    y_pred.numpy()
)

print(cm)

plt.style.use('seaborn-v0_8-whitegrid')

COLORS = {
    'Y': '#E63946',
    'N': '#457B9D',
    'bg': '#1D3557',
    'accent': '#F4A261'
}

# =====================================================
# 1. Confusion Matrix
# =====================================================

plt.figure(figsize=(5,4))

cm = confusion_matrix(y_test, y_pred)

plt.imshow(cm, cmap='Blues')
plt.colorbar()

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    cbar=False
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.show()

# =====================================================
# 2. Training Loss Curve
# =====================================================

plt.figure(figsize=(8,5))

plt.plot(
    range(1, len(losses)+1),
    losses,
    marker='o',
    linewidth=2
)

plt.title('ANN Training Loss Curve', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True, alpha=0.3)

# Show labels only every 5 epochs
for i in range(0, len(losses), 5):
    plt.text(
        i+1,
        losses[i],
        f'{losses[i]:.3f}',
        ha='center',
        va='bottom',
        fontsize=8
    )

plt.tight_layout()
plt.show()

# =====================================================
# 3. Performance Metrics Bar Chart
# =====================================================

metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1
}

plt.figure(figsize=(6,4))

bars = plt.bar(
    metrics.keys(),
    metrics.values(),
    color=['royalblue','orange','green','red']
)

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        height,
        f"{height:.3f}",
        ha='center',
        va='bottom'
    )

plt.ylim(0,1.1)
plt.ylabel("Score")
plt.title("ANN Performance Metrics")

plt.tight_layout()
plt.show()

# =====================================================
# 4. ROC Curve with AUC
# =====================================================

with torch.no_grad():

    y_prob = torch.sigmoid(model(X_test_scaled)).numpy()

fpr, tpr, thresholds = roc_curve(
    y_test.numpy(),
    y_prob
)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,4))

plt.plot(
    fpr,
    tpr,
    color='darkorange',
    linewidth=2,
    label=f'AUC = {roc_auc:.3f}'
)

plt.plot(
    [0,1],
    [0,1],
    linestyle='--',
    color='navy'
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(loc='lower right')
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()