import torch
import torch.nn as nn
import torch.optim as optim
import os
import joblib
import json
from data_manager import PROJECT_ROOT
from datetime import datetime


# === Define the Model Architecture ===
class LanguageClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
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
        
        # Dropout: Randomly zero out 20% of neurons during training.
        # This prevents the model from relying too much on single specific N-grams
        # (like overfitting to the specific word "the").
        self.dropout = nn.Dropout(p=0.25)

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

# === 2. Setup & Training ===
def train_model(x_train,
                y_train,
                x_test,
                y_test,
                input_dim: int,
                hidden_dim : int,
                output_dim: int,
                learning_rate: float,
                epochs: int
                ):

    # Convert Numpy arrays to PyTorch Tensors
    # Float32 for inputs (features), Long (Int64) for targets (class indices)
    x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    x_test_tensor = torch.tensor(x_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)


    # --- C. Model Initialization ---
    model = LanguageClassifier(input_dim, hidden_dim, output_dim)
    
    # Check for GPU (CUDA) or Apple Silicon (MPS)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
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

    # --- D. Training Loop ---
    print("\nStarting Training...")
    print(f"{'Epoch':<10} | {'Train Loss':<12} | {'Test Acc':<10}")
    print("-" * 35)

    for epoch in range(epochs):
        model.train() # Set to training mode (enables Dropout)
        
        # 1. Forward Pass
        outputs = model(x_train_tensor)
        loss = criterion(outputs, y_train_tensor)
        
        # 2. Backward Pass (Backpropagation)
        optimizer.zero_grad() # Clear old gradients
        loss.backward()       # Calculate new gradients (dLoss/dWeights)
        optimizer.step()      # Update weights
        
        # 3. Evaluation (every epoch)
        if (epoch + 1) % 5 == 0:
            model.eval() # Set to eval mode (disables Dropout)
            with torch.no_grad():
                test_outputs = model(x_test_tensor)
                # torch.max returns (max_values, indices). We want indices.
                _, predicted = torch.max(test_outputs.data, 1)
                accuracy = (predicted == y_test_tensor).sum().item() / y_test_tensor.size(0)
                
            print(f"{epoch+1:<10} | {loss.item():.4f}       | {accuracy:.2%}")

    return model, device, accuracy


def save_model(model, vectorizer, config, accuracy: float):
    """
    Saves the model state, configuration, and vectorizer.

    Args:
        model: The PyTorch model
        vectorizer: The Scikit-Learn vectorizer
        config: Dict containing model dimensions/hyperparams
        accuracy: The test accuracy float, used for model selection metadata
    """

    folder = os.path.join(PROJECT_ROOT, "models")

    if not os.path.exists(folder):
        os.makedirs(folder)

    # Define model_name and folder
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    model_name = f"run_{timestamp}_acc_{accuracy:.4f}"
    model_folder = os.path.join(folder, model_name)
    os.makedirs(model_folder)

    # 1. Store basic information about the model
    info_path = os.path.join(model_folder, "metadata.json")
    metadata = {
        "model_name": model_name,
        "timestamp": timestamp,
        "accuracy": accuracy,
        "config": config,
        "device_saved_on": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    }
    with open(info_path, "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"Metadata saved to: {info_path}")


    # 2. Save the Vectorizer
    vec_path = os.path.join(model_folder, "vectorizer.joblib")
    joblib.dump(vectorizer, vec_path)
    print(f"Vectorizer saved to: {vec_path}")

    # 3. Save the Model Weights + Hyperparameters
    checkpoint = {
        'state_dict': model.state_dict(),
        'config': config
    }

    # Fixed typo: 'mmodel_folder' -> 'model_folder'
    model_path = os.path.join(model_folder, "language_model.pth")
    torch.save(checkpoint, model_path)
    print(f"Model weights saved to: {model_path}")
    print(f"System saved in: {model_folder}")


def load_model(model_folder_path):
    """
    Loads the vectorizer, model weights, and configuration from a specific folder.
    """
    print(f"Loading model from: {model_folder_path}...")

    # 1. Load Vectorizer
    vec_path = os.path.join(model_folder_path, "vectorizer.joblib")
    if not os.path.exists(vec_path):
        raise FileNotFoundError(f"Vectorizer not found at {vec_path}")
    vectorizer = joblib.load(vec_path)

    # 2. Load Model Weights & Config
    weights_path = os.path.join(model_folder_path, "language_model.pth")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model weights not found at {weights_path}")

    # Load onto CPU first to avoid CUDA errors if moving between machines
    checkpoint = torch.load(weights_path, map_location=torch.device('cpu'))
    config = checkpoint['config']

    # 3. Re-initialize Model Architecture
    # We prefer importing the class inside the function or passing it to avoid circular imports
    # if this file grows. Assuming LanguageClassifier is in the same file:
    model = LanguageClassifier(
        input_dim=config['input_dim'],
        hidden_dim=config['hidden_dim'],
        output_dim=config['output_dim']
    )

    model.load_state_dict(checkpoint['state_dict'])

    # Move to GPU if available
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    model.eval()  # Important: Disable Dropout!

    return model, vectorizer, device



