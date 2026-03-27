# Run this first
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
def generate_telemetry_data(n_samples=5000):
    time = np.arange(n_samples)

    temp = 20 + 5*np.sin(0.02*time) + np.random.normal(0, 0.5, n_samples)
    voltage = 3.3 + 0.1*np.sin(0.015*time) + np.random.normal(0, 0.02, n_samples)
    current = 1.0 + 0.2*np.sin(0.01*time) + np.random.normal(0, 0.05, n_samples)

    data = np.vstack([temp, voltage, current]).T

    # Inject anomalies
    anomalies = np.random.choice(n_samples, size=100, replace=False)
    data[anomalies] += np.random.normal(5, 2, (100, 3))

    return data

data = generate_telemetry_data()
df = pd.DataFrame(data, columns=["temperature", "voltage", "current"])

df.head()
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(df)

def create_sequences(data, seq_len=30):
    sequences = []
    for i in range(len(data) - seq_len):
        sequences.append(data[i:i+seq_len])
    return np.array(sequences)

SEQ_LEN = 30
X = create_sequences(data_scaled, SEQ_LEN)

X_train, X_test = train_test_split(X, test_size=0.2, shuffle=False)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

train_loader = DataLoader(TensorDataset(X_train), batch_size=64, shuffle=True)
class LSTMAutoencoder(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=64):
        super().__init__()

        self.encoder = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.decoder = nn.LSTM(hidden_dim, input_dim, batch_first=True)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)

        # Repeat hidden state for sequence reconstruction
        hidden_repeated = hidden.repeat(x.size(1), 1, 1).permute(1, 0, 2)

        output, _ = self.decoder(hidden_repeated)
        return output
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = LSTMAutoencoder().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

EPOCHS = 25

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for batch in train_loader:
        x = batch[0].to(device)

        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, x)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {total_loss/len(train_loader):.6f}")
    model.eval()
with torch.no_grad():
    test_data = X_test.to(device)
    reconstructed = model(test_data)

    errors = torch.mean((test_data - reconstructed) ** 2, dim=(1,2)).cpu().numpy()

# Threshold (you can tune this)
threshold = np.mean(errors) + 2*np.std(errors)

anomalies = errors > threshold

print("Total anomalies detected:", np.sum(anomalies))
plt.figure(figsize=(12,6))
plt.plot(errors, label="Reconstruction Error")
plt.axhline(threshold, color='r', linestyle='--', label="Threshold")

plt.scatter(np.where(anomalies)[0], errors[anomalies], color='red', label="Anomalies")

plt.title("Satellite Telemetry Anomaly Detection")
plt.legend()
plt.show()
torch.save(model.state_dict(), "satellite_anomaly_model.pth")
print("Model saved successfully!")