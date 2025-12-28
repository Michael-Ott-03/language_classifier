from src.config import (DATA_DIR, DROPOUT_RATE, EPOCHS, HIDDEN_DIM, LANG_MAP,
                        LEARNING_RATE, MAX_GRAM, MIN_GRAM, MODELS_DIR,
                        N_GRAM_COUNT, SAMPLE_COUNT, TEST_RATIO)
from src.dataset import build_test_and_training_data
from src.inference import predict_word, select_model_interactively
from src.train import train_model
from src.utils import load_model, save_model, user_selection


def main():
    """
    Main entry point for the Language Classification CLI.
    Handles workflow: Train/Load -> Predict -> Save.
    """

    # 1. Setup Phase
    new_model = user_selection("Do you want to train a new model?")

    trained_model = None
    vectorizer = None
    active_device = None
    test_accuracy = 0.0

    # Model Parameters (initialized later)
    input_dim = 0
    output_dim = 0
    hidden_dim = HIDDEN_DIM

    if new_model:
        print("Initializing Data Pipeline...")
        x_train, y_train, x_test, y_test, vectorizer = build_test_and_training_data(
            sample_count=SAMPLE_COUNT,
            test_ratio=TEST_RATIO,
            lang_map=LANG_MAP,
            min_gram=MIN_GRAM,
            max_gram=MAX_GRAM,
            n_gram_count=N_GRAM_COUNT,
            data_dir=DATA_DIR,
        )

        input_dim = x_train.shape[1]
        output_dim = len(LANG_MAP)

        trained_model, active_device, test_accuracy = train_model(
            x_train,
            y_train,
            x_test,
            y_test,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            learning_rate=LEARNING_RATE,
            epochs=EPOCHS,
            dropout_rate=DROPOUT_RATE,
        )
    else:
        print("Scanning available models...")
        model_path = select_model_interactively(MODELS_DIR)

        if model_path is None:
            print("No model selected. Exiting.")
            return

        try:
            trained_model, vectorizer, active_device = load_model(model_path)
            # Infer dims from loaded model structure
            input_dim = trained_model.fc1.in_features
            # Note: We don't strictly need hidden/output dim for inference,
            # but we grab them if we wanted to inspect the model.
            output_dim = trained_model.fc3.out_features
        except Exception as e:
            print(f"Error loading model: {e}")
            return

    # 2. Inference Loop
    print("\n" + "=" * 30)
    print("Model ready! Type a word to classify.")
    print("Type 'q' to quit.")
    print("=" * 30)

    while True:
        user_input = input("\nEnter word: ").strip()

        if user_input.lower() == "q":
            break

        if not user_input:
            continue

        probs = predict_word(trained_model, vectorizer, active_device, user_input)
        classes = list(LANG_MAP)

        print("Prediction:")
        for p, lang in sorted(zip(probs, classes), reverse=True):
            print(f"{lang}: {p*100:.1f}%")

    # 3. Save Option (Only if new model)
    if new_model:
        save = user_selection("Do you want to save this model?")
        if save:
            model_config = {
                "input_dim": input_dim,
                "hidden_dim": hidden_dim,
                "output_dim": output_dim,
            }
            save_model(
                trained_model, vectorizer, model_config, test_accuracy, MODELS_DIR
            )


if __name__ == "__main__":
    main()
