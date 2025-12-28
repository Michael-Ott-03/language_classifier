import json
import os
from datetime import datetime
from typing import Any, Dict, Tuple

import joblib
import torch
import torch.nn as nn

from src.model import LanguageClassifier


def save_model(
    model: nn.Module,
    vectorizer: Any,
    config: Dict[str, Any],
    accuracy: float,
    folder: str,
) -> None:
    """
    Saves the model state, configuration, and vectorizer to a timestamped folder.

    Args:
        model: The trained PyTorch model.
        vectorizer: The fitted Scikit-Learn vectorizer.
        config: Dictionary containing model dimensions and hyperparameters.
        accuracy: The test accuracy (used for folder naming and metadata).
        folder: Base directory to save the model in.
    """
    if not os.path.exists(folder):
        os.makedirs(folder)

    # Generate unique folder name based on time and accuracy
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    model_name = f"run_{timestamp}_acc_{accuracy:.4f}"
    model_folder = os.path.join(folder, model_name)
    os.makedirs(model_folder)

    # 1. Save Metadata
    info_path = os.path.join(model_folder, "metadata.json")
    metadata = {
        "model_name": model_name,
        "timestamp": timestamp,
        "accuracy": accuracy,
        "config": config,
        "device_saved_on": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        ),
    }
    with open(info_path, "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"Metadata saved to: {info_path}")

    # 2. Save Vectorizer
    vec_path = os.path.join(model_folder, "vectorizer.joblib")
    joblib.dump(vectorizer, vec_path)
    print(f"Vectorizer saved to: {vec_path}")

    # 3. Save Model Weights
    checkpoint = {"state_dict": model.state_dict(), "config": config}
    weights_path = os.path.join(model_folder, "language_model.pth")
    torch.save(checkpoint, weights_path)
    print(f"Model weights saved to: {weights_path}")
    print(f"System saved in: {model_folder}")


def load_model(model_folder_path: str) -> Tuple[nn.Module, Any, torch.device]:
    """
    Loads a saved model and vectorizer from the specified directory.

    Args:
        model_folder_path: Path to the specific run folder (e.g., models/run_...).

    Returns:
        Tuple containing (model, vectorizer, active_device).

    Raises:
        FileNotFoundError: If required files (weights/vectorizer) are missing.
    """
    print(f"Loading model from: {model_folder_path}...")

    # 1. Load Vectorizer
    vec_path = os.path.join(model_folder_path, "vectorizer.joblib")
    if not os.path.exists(vec_path):
        raise FileNotFoundError(f"Vectorizer not found at {vec_path}")
    vectorizer = joblib.load(vec_path)

    # 2. Load Weights & Config
    weights_path = os.path.join(model_folder_path, "language_model.pth")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model weights not found at {weights_path}")

    # Load onto CPU first to ensure compatibility
    checkpoint = torch.load(weights_path, map_location=torch.device("cpu"))
    config = checkpoint["config"]

    # 3. Re-initialize Model
    model = LanguageClassifier(
        input_dim=config["input_dim"],
        hidden_dim=config["hidden_dim"],
        output_dim=config["output_dim"],
    )
    model.load_state_dict(checkpoint["state_dict"])

    # Move to appropriate device
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    model.to(device)
    model.eval()  # Important: Disable Dropout for inference

    return model, vectorizer, device


def user_selection(question: str) -> bool:
    """
    Asks the user a Yes/No question via CLI.

    Args:
        question: The prompt text to display.

    Returns:
        True if user answers 'y', False if 'n'.
    """
    while True:
        answer = input(f"{question} (y/n): ").strip().lower()
        if answer == "y":
            return True
        if answer == "n":
            return False
        print("Invalid input. Please type 'y' or 'n'.")