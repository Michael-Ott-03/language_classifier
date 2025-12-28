from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.model import LanguageClassifier


def train_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    learning_rate: float,
    epochs: int,
    dropout_rate: float,
) -> Tuple[nn.Module, torch.device, float]:
    """
    Initializes and trains the Neural Network on the provided data.

    Args:
        x_train: Training features.
        y_train: Training labels.
        x_test: Testing features.
        y_test: Testing labels.
        input_dim: Dimension of input features.
        hidden_dim: Dimension of hidden layers.
        output_dim: Number of output classes.
        learning_rate: Optimizer learning rate.
        epochs: Number of training loops.
        dropout_rate: Dropout probability.

    Returns:
        Tuple containing:
        - Trained model
        - Active device
        - Final test accuracy
    """

    # Convert Numpy arrays to PyTorch Tensors
    # Float32 for inputs (features), Long (Int64) for targets (class indices)
    x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    x_test_tensor = torch.tensor(x_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)

    # Initialize Model
    model = LanguageClassifier(input_dim, hidden_dim, output_dim, dropout_rate)

    # Check for GPU (CUDA) or Apple Silicon (MPS)
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Training on hardware: {device}")
    model.to(device)

    # Move data to device
    x_train_tensor = x_train_tensor.to(device)
    y_train_tensor = y_train_tensor.to(device)
    x_test_tensor = x_test_tensor.to(device)
    y_test_tensor = y_test_tensor.to(device)

    # Define Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training Loop
    print("\nStarting Training...")
    print(f"{'Epoch':<10} | {'Train Loss':<12} | {'Test Acc':<10}")
    print("-" * 35)

    accuracy = 0.0

    for epoch in range(epochs):
        model.train()  # Set to training mode (enables Dropout)

        # 1. Forward Pass
        outputs = model(x_train_tensor)
        loss = criterion(outputs, y_train_tensor)

        # 2. Backward Pass (Backpropagation)
        optimizer.zero_grad()  # Clear old gradients
        loss.backward()  # Calculate new gradients
        optimizer.step()  # Update weights

        # 3. Evaluation (every 5 epochs)
        if (epoch + 1) % 5 == 0:
            model.eval()  # Set to eval mode (disables Dropout)
            with torch.no_grad():
                test_outputs = model(x_test_tensor)
                _, predicted = torch.max(test_outputs.data, 1)
                accuracy = (
                    (predicted == y_test_tensor).sum().item() / y_test_tensor.size(0)
                )

            print(f"{epoch + 1:<10} | {loss.item():.4f}       | {accuracy:.2%}")

    return model, device, accuracy