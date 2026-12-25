import numpy as np
import tensorflow as tf
import pickle
import os

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Load processed dataset
data = np.load("DL/datasets/processed/lstm_data.npz")

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

# Load tokenizer
with open("DL/datasets/processed/tokenizer.pkl", "rb") as file:
    tokenizer = pickle.load(file)

vocab_size = len(tokenizer.word_index) + 1
max_length = X_train.shape[1]

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)
print("Vocabulary size:", vocab_size)
print("Sequence length:", max_length)

# Build LSTM model
model = Sequential([
    tf.keras.Input(shape=(max_length,)),

    Embedding(
        input_dim=vocab_size,
        output_dim=32,
        mask_zero=True
    ),

    LSTM(64),

    Dropout(0.3),

    Dense(32, activation="relu"),

    Dense(1, activation="sigmoid")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc")
    ]
)

# Display architecture
model.summary()

# Train model
history = model.fit(
    X_train,
    y_train,
    epochs=15,
    batch_size=16,
    validation_split=0.2,
    verbose=1
)

# Evaluate model
print("\nEvaluating LSTM model...")

results = model.evaluate(X_test, y_test, verbose=1)

for name, value in zip(model.metrics_names, results):
    print(name, ":", round(float(value), 4))

# Save trained model
os.makedirs("DL/models", exist_ok=True)

model.save("DL/models/pipeline_lstm.keras")

print("\nLSTM MODEL TRAINED SUCCESSFULLY!")
print("Model saved at DL/models/pipeline_lstm.keras")
