import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense
from tensorflow.keras.utils import to_categorical

# -------------------------
# 1. Input Text
# -------------------------
text = "The beautiful girl whom I met last time is very intelligent also"
# text = "The handsome boy whom I met last time is very intelligent also"

# -------------------------
# 2. Character Mapping
# -------------------------
chars = sorted(set(text))
char_to_idx = {c: i for i, c in enumerate(chars)}
idx_to_char = {i: c for i, c in enumerate(chars)}
num_chars = len(chars)

# -------------------------
# 3. Sequence Preparation
# -------------------------
seq_len = 5

def create_sequences(text, seq_len):
    X, y = [], []
    for i in range(len(text) - seq_len):
        seq = text[i:i+seq_len]
        label = text[i+seq_len]
        X.append([char_to_idx[c] for c in seq])
        y.append(char_to_idx[label])
    return np.array(X), np.array(y)

X, y = create_sequences(text, seq_len)

# One-hot encoding
X_oh = to_categorical(X, num_classes=num_chars)
y_oh = to_categorical(y, num_classes=num_chars)

# -------------------------
# 4. Model Building
# -------------------------
rnn_units = 128
model = Sequential([
    SimpleRNN(rnn_units, input_shape=(seq_len, num_chars), activation='tanh'),
    Dense(num_chars, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# -------------------------
# 5. Model Training
# -------------------------
epochs = 200
batch_size = 8
model.fit(X_oh, y_oh, epochs=epochs, batch_size=batch_size, verbose=2)

# -------------------------
# 6. Sampling Function
# -------------------------
def sample(preds, temperature=1.0):
    preds = np.asarray(preds).astype('float64')
    preds = np.log(preds + 1e-8) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    return np.argmax(np.random.multinomial(1, preds, 1))

# -------------------------
# 7. Text Generation
# -------------------------
def generate_text(model, seed, length=100, temperature=0.8):
    generated = seed
    seed_seq = seed[-seq_len:]  # last seq_len characters

    for _ in range(length):
        x_input = np.array([[char_to_idx.get(c, 0) for c in seed_seq]])
        x_input_oh = to_categorical(x_input, num_classes=num_chars)
        preds = model.predict(x_input_oh, verbose=0)[0]
        next_idx = sample(preds, temperature)
        next_char = idx_to_char[next_idx]

        generated += next_char
        seed_seq = generated[-seq_len:]
    return generated

# -------------------------
# 8. Generate Text
# -------------------------
seed_text = "The handsome boy whom I met "
generated_text = generate_text(model, seed_text, length=100, temperature=0.8)

print("Generated Text:")
print(generated_text)
