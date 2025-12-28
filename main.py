from src.dataset import build_test_and_training_data
from src.train import train_model
from src.utils import save_model, load_model
from src.inference import predict_word, select_model_interactively
from src.config import *


def main():


    # select if you want to train a new model
    while True:
        save = input("Do you want to train a new model? y/n").strip()
        save = save.lower()
        if save == 'y':
            new_model = True
            break
        if save == 'n':
            new_model = False
            break

    if new_model:
        # ---Data Preparation ---
        print("Initializing Data Pipeline...")
        # Get the data and the vectorizer
        x_train, y_train, x_test, y_test, vectorizer = build_test_and_training_data(
            sample_count=SAMPLE_COUNT,
            test_ratio=TEST_RATIO,
            lang_map=LANG_MAP,
            min_gram=MIN_GRAM,
            max_gram=MAX_GRAM,
            n_gram_count= N_GRAM_COUNT,
            data_dir=DATA_DIR
        )

        # Get Model parameters
        input_dim = x_train.shape[1] # input matches Dimensionality of our n-grams
        output_dim = len(LANG_MAP)         # Output needs to match ammount of language classes
        hidden_dim = HIDDEN_DIM

        trained_model, active_device, test_accuracy = train_model(x_train, y_train, x_test, y_test,
                                                                  input_dim= input_dim,
                                                                  hidden_dim= hidden_dim,
                                                                  output_dim= output_dim,
                                                                  learning_rate= LEARNING_RATE,
                                                                  epochs= EPOCHS,
                                                                  dropout_rate= DROPOUT_RATE
                                                                  )
    else:
        # === MODEL SELECTION LOGIC ===
        print("Scanning available models...")
        model_path = select_model_interactively(MODELS_DIR)

        if model_path is None:
            print("No model selected. Exiting.")
            return

        # Load the system
        try:
            trained_model, vectorizer, active_device = load_model(model_path)
            # Dummy variables for saving logic later if needed
            input_dim = trained_model.fc1.in_features
            hidden_dim = trained_model.fc2.in_features
            output_dim = trained_model.fc3.out_features
            test_accuracy = None  # Unknown unless we read it from metadata, but not needed for inference
        except Exception as e:
            print(f"Error loading model: {e}")
            return

    print("\n" + "="*30)
    print("Model ready! Type a word to classify.")
    print("Type 'q' to quit.")
    print("="*30)

    while True:
        user_input = input("\nEnter word: ").strip()

        # Option to quite word prediction
        if user_input.lower() == 'q':

            # Option to save the model
            if new_model:
                while True:
                    save = input("Do you want to save the model? y/n").strip()
                    save = save.lower()
                    if save == 'y':

                        model_config = {
                                        'input_dim': input_dim,
                                        'hidden_dim': hidden_dim,
                                        'output_dim': output_dim
                                        }
                        save_model(trained_model, vectorizer, model_config, test_accuracy, MODELS_DIR)
                        break

                    if save == 'n':
                        break
            break

        # skip if no word is entered
        if not user_input:
            continue

        # get probabilities for each language
        probs = predict_word(trained_model, vectorizer, active_device, user_input)
        classes = list(LANG_MAP)

        print("Prediction:")
        # Zip combines them into (probability, label) tuples
        # sorted() sorts by the first item (probability) by default
        # reverse=True puts the highest probability first
        for p, lang in sorted(zip(probs, classes), reverse=True):
            print(f'{lang}: {p*100:.1f}%')

if __name__ == '__main__':
    main()