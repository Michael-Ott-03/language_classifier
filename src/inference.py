import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn


def predict_word(
    model: nn.Module, vectorizer: Any, device: torch.device, word: str
) -> np.ndarray:
    """
    Predicts language probabilities for a single word.

    Args:
        model: Trained PyTorch model.
        vectorizer: Fitted Scikit-learn vectorizer.
        device: Active torch device (CPU/GPU).
        word: The string to classify.

    Returns:
        Numpy array of probabilities for each class.
    """
    model.eval()

    # 1. Transform word into the N-gram vector space
    # Vectorizer expects a list of strings, so we wrap 'word' in a list
    vector = vectorizer.transform([word]).toarray()

    # 2. Convert to tensor
    tensor = torch.tensor(vector, dtype=torch.float32).to(device)

    # 3. Predict
    with torch.no_grad():
        logits = model(tensor)
        # Convert logits to 0-1 probabilities via Softmax
        probabilities = torch.softmax(logits, dim=1)

    return probabilities.cpu().numpy()[0]


def select_model_interactively(models_folder: str) -> Optional[str]:
    """
    Scans the models directory, parses metadata, displays a table,
    and asks the user to pick one via CLI.

    Args:
        models_folder: Path to the directory containing model subfolders.

    Returns:
        Path to the selected model folder, or None if user quits.
    """

    if not os.path.exists(models_folder):
        print(
            f"No models directory found at '{models_folder}'. Train your first model."
        )
        return None

    # 1. Gather Model Data
    candidates: List[Dict[str, Any]] = []

    # Use os.scandir for better performance than os.listdir
    for entry in os.scandir(models_folder):
        if entry.is_dir():
            meta_path = os.path.join(entry.path, "metadata.json")

            # Default values
            info = {
                "id": entry.name,
                "timestamp": "N/A",
                "accuracy": 0.0,
                "path": entry.path,
            }

            # Attempt to read metadata
            if os.path.exists(meta_path):
                try:
                    with open(meta_path, "r") as f:
                        data = json.load(f)
                        info["timestamp"] = data.get("timestamp", "N/A")
                        info["accuracy"] = data.get("accuracy", 0.0)
                except (json.JSONDecodeError, OSError):
                    pass  # Keep defaults if file is corrupt

            candidates.append(info)

    if not candidates:
        print("No models found in folder. Train your first model.")
        return None

    # 2. Sort by accuracy (descending), then date
    candidates.sort(
        key=lambda x: (x["accuracy"] if x["accuracy"] else 0.0, x["timestamp"]),
        reverse=True,
    )

    # 3. Display Table
    print("\n" + "=" * 65)
    print(f"{'Idx':<4} | {'Timestamp':<20} | {'Accuracy':<10} | {'ID/Folder Name'}")
    print("-" * 65)

    for i, c in enumerate(candidates):
        acc_str = f"{c['accuracy']:.2%}" if c["accuracy"] else "N/A"
        print(f"{i:<4} | {c['timestamp']:<20} | {acc_str:<10} | {c['id']}")
    print("=" * 65)

    # 4. Selection Loop
    while True:
        choice = (
            input(f"\nSelect model index (0-{len(candidates) - 1}) or 'q' to quit: ")
            .strip()
            .lower()
        )
        if choice == "q":
            return None

        if choice.isdigit():
            idx = int(choice)
            if 0 <= idx < len(candidates):
                print(f"Selected: {candidates[idx]['id']}")
                return candidates[idx]["path"]

        print("Invalid selection. Please enter a valid number or 'q'.")
