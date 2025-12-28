import json
import os
import random
import urllib.request
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

SOURCES = {
    "german": {
        "url": "https://raw.githubusercontent.com/Jonny-exe/German-Words-Library/master/German-words-1600000-words.json",
        "type": "json",
        "filename": "words_de.txt",
    },
    "english": {
        "url": "https://raw.githubusercontent.com/dwyl/english-words/master/words_alpha.txt",
        "type": "text",
        "filename": "words_en.txt",
    },
    "spanish": {
        "url": "https://raw.githubusercontent.com/words/an-array-of-spanish-words/master/index.json",
        "type": "json",
        "filename": "words_es.txt",
    },
    "french": {
        "url": "https://raw.githubusercontent.com/words/an-array-of-french-words/master/index.json",
        "type": "json",
        "filename": "words_fr.txt",
    },
    "italian": {
        "url": "https://raw.githubusercontent.com/napolux/paroleitaliane/master/paroleitaliane/60000_parole_italiane.txt",
        "type": "text",
        "filename": "words_it.txt",
    },
    "norwegian": {
        "url": "https://raw.githubusercontent.com/kkrypt0nn/wordlists/main/wordlists/languages/norwegian.txt",
        "type": "text",
        "filename": "words_no.txt",
    },
    "polish": {
        "url": "https://raw.githubusercontent.com/kkrypt0nn/wordlists/main/wordlists/languages/polish.txt",
        "type": "text",
        "filename": "words_pl.txt",
    },
}


def _download_and_process_languages(
    lang: str, info: Dict[str, str], data_dir: str, output_path: str
) -> None:
    """
    Downloads, processes, and stores raw language files for later use.

    Args:
        lang: Name of the language (for logging).
        info: Dictionary containing 'url', 'type' (json/text), and 'filename'.
        data_dir: Directory where data is stored.
        output_path: Full path where the processed file should be saved.

    Raises:
        RuntimeError: If download fails or data parsing errors occur.
    """
    try:
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)

        print(f"[{lang}] Downloading from {info['url']}...")
        with urllib.request.urlopen(info["url"]) as response:
            raw_data = response.read().decode("utf-8")

            if info["type"] == "json":
                word_list = json.loads(raw_data)
            else:
                word_list = raw_data.splitlines()

            # Filter empty strings and whitespace
            word_list = [w.strip() for w in word_list if w.strip()]

            with open(output_path, "w", encoding="utf-8") as f:
                f.write("\n".join(word_list))

        print(f"[{lang}] Successfully saved processed file to {output_path}")

    except Exception as e:
        # Cleanup if partial file exists to prevent corrupt state
        if os.path.exists(output_path):
            os.remove(output_path)
        raise RuntimeError(f"Failed to download {lang}: {e}")


def get_file_path(data_dir: str, lang: str) -> str:
    """
    Searches filepath for a given language. Triggers download if missing.

    Args:
        data_dir: Path to the data directory.
        lang: Language string (e.g., 'english').

    Returns:
        Absolute path to the text file.
    """
    if lang not in SOURCES:
        raise ValueError(
            f"Language '{lang}' not supported. Options: {list(SOURCES.keys())}"
        )

    info = SOURCES[lang]
    output_path = os.path.join(data_dir, info["filename"])

    if not os.path.exists(output_path):
        print(f"[{lang}] Data missing locally. Initiating download...")
        _download_and_process_languages(lang, info, data_dir, output_path)

    return output_path


def load_and_sample_words(
    filepath: str, label_idx: int, n_samples: int
) -> Tuple[List[str], List[int]]:
    """
    Reads file, samples randomly to avoid alphabetical bias.

    Args:
        filepath: Path to the language word file.
        label_idx: Integer label for this language.
        n_samples: Number of words to sample.

    Returns:
        Tuple containing a list of words and a list of corresponding integer labels.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        # Read all lines and strip whitespace
        all_words = [line.strip() for line in f if len(line.strip()) > 0]

    # Safety check: if file has fewer words than requested
    if len(all_words) < n_samples:
        print(
            f"Warning: Requested {n_samples} samples but file only has {len(all_words)}. Using all."
        )
        selected_words = all_words
    else:
        # Random sampling resolves the alphabetical sorting bias
        selected_words = random.sample(all_words, n_samples)

    # Create label array
    labels = [label_idx] * len(selected_words)
    return selected_words, labels


def build_test_and_training_data(
    sample_count: int,
    test_ratio: float,
    lang_map: Dict[str, int],
    min_gram: int,
    max_gram: int,
    n_gram_count: int,
    data_dir: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
    """
    Orchestrates the pipeline: Load -> Sample -> Vectorize -> Split.

    Returns:
        x_train, y_train, x_test, y_test (as numpy arrays) and the fitted vectorizer.
    """
    x_raw: List[str] = []
    y_raw: List[int] = []

    # Iterate through our defined languages
    for lang, label_idx in lang_map.items():
        # Get path (downloads if necessary)
        file_path = get_file_path(data_dir, lang)
        # Load data
        words, labels = load_and_sample_words(file_path, label_idx, sample_count)

        x_raw.extend(words)
        y_raw.extend(labels)
        print(f"[{lang}] Loaded {len(words)} words.")

    print("Vectorizing data... (This creates the N-Gram features)")
    # Analyzer='char' treats the input as a sequence of characters, not words.
    vectorizer = CountVectorizer(
        analyzer="char", ngram_range=(min_gram, max_gram), max_features=n_gram_count
    )

    # Transform raw text to feature matrix
    # Note: fit_transform returns a sparse matrix, we convert to dense array for PyTorch compatibility
    x = vectorizer.fit_transform(x_raw).toarray().astype(np.float32)
    y = np.array(y_raw)

    # Split into Train/Test
    # Stratify ensures we keep the same ratio of languages in train and test sets
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_ratio, shuffle=True, stratify=y, random_state=42
    )

    print("-" * 30)
    print(f"Training Matrix Shape: {x_train.shape}")
    print(f"Testing Matrix Shape:  {x_test.shape}")
    print("-" * 30)

    return x_train, y_train, x_test, y_test, vectorizer
