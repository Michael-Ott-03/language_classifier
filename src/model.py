import torch
import torch.nn as nn


class LanguageClassifier(nn.Module):
    """
    A simple Feed-Forward Neural Network (FNN) for N-Gram based language classification.

    Architecture:
    - Input Layer:  Linear transformation (Input Dim -> Hidden Dim)
    - Hidden Layer: Linear transformation (Hidden Dim -> Hidden Dim)
    - Output Layer: Linear transformation (Hidden Dim -> Output Dim)
    - Activation:   ReLU
    - Regularization: Dropout
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        dropout_rate: float = 0.0,
    ):
        """
        Initializes the model layers.

        Args:
            input_dim: Size of the input feature vector (vocabulary size).
            hidden_dim: Number of neurons in the hidden layers.
            output_dim: Number of classes (languages) to predict.
            dropout_rate: Probability of an element to be zeroed (default: 0.0).
        """
        super(LanguageClassifier, self).__init__()

        # Layer 1: Compression (Input -> Hidden)
        self.fc1 = nn.Linear(input_dim, hidden_dim)

        # Layer 2: Internal pass (Hidden -> Hidden)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        # Layer 3: Classification (Hidden -> Output)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

        # Activation function (Non-linearity)
        self.relu = nn.ReLU()

        # Dropout for regularization
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Defines the forward pass of the network.

        Args:
            x: Input tensor of shape (batch_size, input_dim).

        Returns:
            Output tensor of shape (batch_size, output_dim) containing raw logits.
        """
        out = self.fc1(x)
        out = self.relu(out)
        out = self.dropout(out)

        out = self.fc2(out)
        out = self.relu(out)
        out = self.dropout(out)

        out = self.fc3(out)
        return out  # Returns logits (Softmax is applied later by CrossEntropyLoss)
