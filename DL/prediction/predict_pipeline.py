import numpy as np
import tensorflow as tf
import pickle

from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load trained LSTM model
model = tf.keras.models.load_model(
    "DL/models/pipeline_lstm.keras"
)

# Load existing tokenizer
with open("DL/datasets/processed/tokenizer.pkl", "rb") as file:
    tokenizer = pickle.load(file)

# Get expected sequence length
max_length = model.input_shape[1]


def predict_pipeline(log_messages):

    # Combine log messages
    text = " ".join(log_messages)

    # Convert text into numerical sequence
    sequence = tokenizer.texts_to_sequences([text])

    # Apply padding
    padded_sequence = pad_sequences(
        sequence,
        maxlen=max_length,
        padding="post",
        truncating="post"
    )

    # Predict failure probability
    probability = float(
        model.predict(padded_sequence, verbose=0)[0][0]
    )

    # Determine result
    if probability >= 0.5:
        result = "FAILURE"
    else:
        result = "SUCCESS"

    print("\n===== NEXTTEST AI PREDICTION =====")
    print("Prediction:", result)
    print("Failure Probability:", round(probability * 100, 2), "%")

    return result, probability


# Example pipeline logs
sample_logs = [
    "Starting pipeline execution",
    "Installing dependencies successfully",
    "Running unit tests",
    "All test cases passed",
    "Build completed successfully",
    "Pipeline execution successful"
]

predict_pipeline(sample_logs)