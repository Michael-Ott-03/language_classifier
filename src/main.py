import numpy as np

from data_manager import build_test_and_training_data
from Model import train_model, save_model, load_model
from Inferenz import predict_word, select_model_interactively


def main():
    # Mapping strings to integers for the model
    LANG_MAP = {'english': 0,
                'german': 1,
                'spanish': 2,
                'french': 3,
                'italian': 4,
                'norwegian': 5,
                'polish': 6
                }
    classes = list(LANG_MAP)

    # select if you want to train a new model
    while True:
        save = input("Do you want to train a new model? y/n").strip()
        save = save.lower()
        if save == 'y':
            NEW_MODEL = True
            break
        if save == 'n':
            NEW_MODEL = False
            break

    if NEW_MODEL:
        SAMPLE_COUNT = 20000 # seperate per language, together for training and testinf
        TEST_RATIO = 0.3 # Fraction of data which is used for testing

        # Define vectorization parameters
        MIN_GRAM = 2
        MAX_GRAM = 4
        N_GRAM_COUNT = 5000

        # --- A. Data Preparation ---
        print("Initializing Data Pipeline...")
        # Get the data and the vectorizer
        x_train, y_train, x_test, y_test, vectorizer = build_test_and_training_data(
            sample_count=SAMPLE_COUNT,
            test_ratio=TEST_RATIO,
            lang_map=LANG_MAP,
            min_gram=MIN_GRAM,
            max_gram=MAX_GRAM,
            n_gram_count= N_GRAM_COUNT
        )

        # Define Model parameters
        INPUT_DIM = x_train.shape[1] # Dimensionality of our n-grams
        HIDDEN_DIM = 128             # Size of the internal representation
        OUTPUT_DIM = len(LANG_MAP)         # Output needs to match ammount of language classes

        # Define training parameters
        LEARNING_RATE = 0.002
        EPOCHS = 300

        trained_model, active_device, test_accuracy = train_model(x_train, y_train, x_test, y_test,
                                                                  input_dim= INPUT_DIM,
                                                                  hidden_dim= HIDDEN_DIM,
                                                                  output_dim= OUTPUT_DIM,
                                                                  learning_rate= LEARNING_RATE,
                                                                  epochs= EPOCHS
                                                                  )
    else:
        # === MODEL SELECTION LOGIC ===
        print("Scanning available models...")
        model_path = select_model_interactively()

        if model_path is None:
            print("No model selected. Exiting.")
            return

        # Load the system
        try:
            trained_model, vectorizer, active_device = load_model(model_path)
            # Dummy variables for saving logic later if needed
            INPUT_DIM = trained_model.fc1.in_features
            HIDDEN_DIM = trained_model.fc2.in_features
            OUTPUT_DIM = trained_model.fc3.out_features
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
            if NEW_MODEL:
                while True:
                    save = input("Do you want to save the model? y/n").strip()
                    save = save.lower()
                    if save == 'y':

                        model_config = {
                                        'input_dim': INPUT_DIM,
                                        'hidden_dim': HIDDEN_DIM,
                                        'output_dim': OUTPUT_DIM
                                        }
                        save_model(trained_model, vectorizer, model_config, test_accuracy)
                        break

                    if save == 'n':
                        break
            break

        # skip if no word is entered
        if not user_input:
            continue

        # get probabilities for each language
        probs = predict_word(trained_model, vectorizer, active_device, user_input)

        # Get the highest probability class
        pred_idx = np.argmax(probs)
        confidence = probs[pred_idx]

        print("Prediction:")
        # Zip combines them into (probability, label) tuples
        # sorted() sorts by the first item (probability) by default
        # reverse=True puts the highest probability first
        for p, lang in sorted(zip(probs, classes), reverse=True):
            print(f'{lang}: {p*100:.1f}%')

if __name__ == '__main__':
    main()