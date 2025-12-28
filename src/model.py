import torch.nn as nn


# === Define the Model Architecture ===
class LanguageClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout_rate: float = 0.0):
        super(LanguageClassifier, self).__init__()
        
        # Layer 1: Compression (Input -> Hidden)
        # compress input dimensions down to 'hidden_dim' to extract features
        self.fc1 = nn.Linear(input_dim, hidden_dim)

        # Layer 2: Internal pass (Hidden -> Hidden)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        # Layer 3: Classification (Hidden -> Output)
        # Maps the features to our language classes
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        
        # Activation function (The non-linearity)
        self.relu = nn.ReLU()
        
        # Dropout: Randomly zero out neurons during training.
        # This prevents the model from relying too much on single specific N-grams
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, x):
        """
        The forward pass: How the signal propagates through the network.
        """
        out = self.fc1(x)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc3(out)
        return out  # return logits (raw scores), Softmax is handled by the Loss function