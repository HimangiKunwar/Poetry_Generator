import numpy as np
from keras.utils import to_categorical

def load_and_prepare_text(filename, seq_length=40):
    """
    Load text, preprocess it, and prepare input/output sequences for training.

    Returns:
    - X: One-hot encoded input sequences
    - y: One-hot encoded target characters
    - char_to_idx: Character to index mapping
    - idx_to_char: Index to character mapping
    - chars: List of all unique characters
    """
    with open(filename, 'r', encoding='utf-8') as file:
        text = file.read().lower()

    chars = sorted(list(set(text)))
    char_to_idx = {char: idx for idx, char in enumerate(chars)}
    idx_to_char = {idx: char for char, idx in char_to_idx.items()}

    X_data = []
    y_data = []

    for i in range(0, len(text) - seq_length):
        input_seq = text[i: i + seq_length]
        output_char = text[i + seq_length]
        X_data.append([char_to_idx[c] for c in input_seq])
        y_data.append(char_to_idx[output_char])

    X = np.zeros((len(X_data), seq_length, len(chars)), dtype=np.float32)
    y = to_categorical(y_data, num_classes=len(chars))

    for i, seq in enumerate(X_data):
        for t, idx in enumerate(seq):
            X[i, t, idx] = 1.0

    return X, y, char_to_idx, idx_to_char, chars
