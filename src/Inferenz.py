import torch
import os
import json
from data_manager import PROJECT_ROOT

def predict_word(model, vectorizer, device, word):
    model.eval()
    # 1. Transform word into the N-gram vector space
    # Note: vectorizer expects a list of strings
    vector = vectorizer.transform([word]).toarray()

    # 2. Convert to tensor
    tensor = torch.tensor(vector, dtype=torch.float32).to(device)

    # 3. Predict
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1) # Convert logits to 0-1 probabilities

    return probabilities.cpu().numpy()[0]


def select_model_interactively(models_folder_name="models"):
    """
    Scans the models directory, parses metadata, displays a table,
    and asks the user to pick one.
    """
    models_folder = os.path.join(PROJECT_ROOT, models_folder_name)

    if not os:
        print(f"No models directory found at '{models_folder}'. Train your first model")
        return None

    # 1. Gather Model Data
    candidates = []
    for entry in os.scandir(models_folder):
        if entry.is_dir():
            meta_path = os.path.join(entry.path, "metadata.json")

            # Default values if metadata is missing
            info = {
                "id": entry.name,
                "timestamp": "N/A",
                "accuracy": 0.0,
                "path": entry.path
            }

            # Attempt to read metadata
            if os.path.exists(meta_path):
                try:
                    with open(meta_path, 'r') as f:
                        data = json.load(f)
                        info["timestamp"] = data.get("timestamp", "N/A")
                        info["accuracy"] = data.get("accuracy", 0.0)
                except:
                    pass  # Keep defaults on error

            candidates.append(info)

    if not candidates:
        print("No models found in folder. Train your first model")
        return None

    # 2. Sort by accuracy (descending), then date
    candidates.sort(key=lambda x: (x["accuracy"] if x["accuracy"] else 0, x["timestamp"]), reverse=True)

    # 3. Display Table
    print("\n" + "=" * 65)
    print(f"{'Idx':<4} | {'Timestamp':<20} | {'Accuracy':<10} | {'ID/Folder Name'}")
    print("-" * 65)

    for i, c in enumerate(candidates):
        acc_str = f"{c['accuracy']:.2%}" if c['accuracy'] else "N/A"
        print(f"{i:<4} | {c['timestamp']:<20} | {acc_str:<10} | {c['id']}")
    print("=" * 65)

    # 4. Selection Loop
    while True:
        choice = input(f"\nSelect model index (0-{len(candidates) - 1}) or 'q' to quit: ").strip()
        if choice.lower() == 'q':
            return None

        if choice.isdigit():
            idx = int(choice)
            if 0 <= idx < len(candidates):
                print(f"Selected: {candidates[idx]['id']}")
                return candidates[idx]['path']

        print("Invalid selection.")