# Satellite Anomaly Detection

A deep learning-based system for detecting anomalies in satellite telemetry data using LSTM Autoencoders.

## Overview

This project implements an LSTM Autoencoder neural network to identify anomalies in satellite telemetry streams including temperature, voltage, and current measurements. The model is trained on normal operating conditions and uses reconstruction error thresholding to flag anomalous behavior.

## Features

- **LSTM Autoencoder Architecture**: Encodes telemetry sequences into a latent representation and reconstructs them
- **Synthetic Telemetry Data**: Generates realistic satellite sensor data with injected anomalies for testing
- **Anomaly Detection**: Uses reconstruction error with statistical thresholding to identify anomalies
- **GPU Support**: Automatically detects and utilizes CUDA for accelerated training

## Requirements

- Python 3.7+
- NumPy
- Pandas
- PyTorch
- Scikit-learn
- Matplotlib

## Installation

```bash
pip install numpy pandas torch scikit-learn matplotlib
```

## Usage

Run the anomaly detection pipeline:

```bash
python satelite.py
```

### Key Parameters

- `SEQ_LEN`: Sequence length for LSTM input (default: 30)
- `EPOCHS`: Number of training epochs (default: 25)
- `batch_size`: Training batch size (default: 64)
- `hidden_dim`: LSTM hidden layer dimension (default: 64)
- `threshold`: Anomaly detection threshold = mean + 2 * std of reconstruction errors

## Model Architecture

### Encoder
- Input: 3-channel telemetry sequences (temperature, voltage, current)
- LSTM layer (3 features → 64 hidden units)
- Output: Latent representation

### Decoder
- Input: Latent representation
- LSTM layer (64 hidden units → 3 features)
- Output: Reconstructed telemetry sequences

## How It Works

1. **Data Generation**: Creates synthetic satellite telemetry with sinusoidal patterns and random anomalies
2. **Preprocessing**: Scales data using MinMaxScaler to [0, 1] range
3. **Sequence Creation**: Converts time series into 30-timestep sequences
4. **Training**: Trains autoencoder to minimize reconstruction error on normal data
5. **Anomaly Detection**: Computes reconstruction errors on test data and flags values exceeding threshold

## License

MIT License

Copyright (c) 2026

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
