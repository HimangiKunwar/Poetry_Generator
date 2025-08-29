from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout, Bidirectional
from keras.callbacks import ModelCheckpoint
from data_preparation import load_and_prepare_text
import pickle


# Load data
X, y, char_to_idx, idx_to_char, chars = load_and_prepare_text("poems.txt")

# Build model
model = Sequential()
model.add(Bidirectional(LSTM(256, return_sequences=True), input_shape=(X.shape[1], X.shape[2])))
model.add(Dropout(0.2))
model.add(Bidirectional(LSTM(256)))
model.add(Dropout(0.2))
model.add(Dense(len(chars), activation='softmax'))
# model = Sequential()
# model.add(LSTM(256, input_shape=(X.shape[1], X.shape[2]), return_sequences=True))
# model.add(Dropout(0.2))
# model.add(LSTM(256, re))
# model.add(Dropout(0.2))
# model.add(Dense(len(chars), activation='softmax'))

# Compile model
model.compile(loss='categorical_crossentropy', optimizer='adam')

# Checkpoint to save the best model
checkpoint = ModelCheckpoint("poetry_model.h5", monitor='loss', verbose=1, save_best_only=True)

# Train model
model.fit(X, y, epochs=100, batch_size=128, callbacks=[checkpoint])

# Save char mappings for use in text generation
with open("char_to_idx.pkl", "wb") as f:
    pickle.dump(char_to_idx, f)

with open("idx_to_char.pkl", "wb") as f:
    pickle.dump(idx_to_char, f)
