import torch
from model import LanguageClassifier
import os
import json
import joblib
from datetime import datetime


def save_model(model, vectorizer, config, accuracy: float, folder):
    """
    Saves the model state, configuration, and vectorizer.

    Args:
        model: The PyTorch model
        vectorizer: The Scikit-Learn vectorizer
        config: Dict containing model dimensions/hyperparams
        accuracy: The test accuracy float, used for model selection metadata
        folder: Which directory to save the model in
    """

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
