import numpy as np
from keras.models import load_model
import pickle

# Load trained model
model = load_model("poetry_model.h5")

# Load saved mappings
with open("char_to_idx.pkl", "rb") as f:
    char_to_idx = pickle.load(f)

with open("idx_to_char.pkl", "rb") as f:
    idx_to_char = pickle.load(f)

chars = sorted(char_to_idx.keys())
SEQ_LENGTH = 40

def sample(preds, temperature=1.0):
    """Sample an index from the predicted probabilities with temperature."""
    preds = np.asarray(preds).astype("float64")
    preds = np.log(preds + 1e-8) / temperature  # Prevent log(0)
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    return np.random.choices(len(preds), p=preds)

def generate_text(seed_text, length=300, temperature=0.7):
    """
    Generate text using a trained LSTM model.

    Parameters:
    - seed_text (str): The starting string
    - length (int): Number of characters to generate
    - temperature (float): Sampling temperature (higher = more creative)

    Returns:
    - str: Generated text
    """
    seed_text = seed_text.lower().strip()
    seed_text = ''.join(c for c in seed_text if c in char_to_idx)

    if len(seed_text) < SEQ_LENGTH:
        seed_text = " " * (SEQ_LENGTH - len(seed_text)) + seed_text
    else:
        seed_text = seed_text[-SEQ_LENGTH:]

    generated = seed_text

    for _ in range(length):
        x_pred = np.zeros((1, SEQ_LENGTH, len(chars)), dtype=np.float32)
        for t, char in enumerate(seed_text):
            x_pred[0, t, char_to_idx[char]] = 1.0

        preds = model.predict(x_pred, verbose=0)[0]

        if np.sum(preds) == 0 or np.isnan(np.sum(preds)):
            break  # avoid invalid next char prediction

        next_index = sample(preds, temperature)
        next_char = idx_to_char[next_index]

        generated += next_char
        seed_text = seed_text[1:] + next_char

    return generated
