import pandas as pd
import numpy as np
import tensorflow as tf
import os
import pickle

from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Step 1: Load dataset
df = pd.read_csv("DL/datasets/pipeline_logs.csv")

print("Dataset loaded successfully!")

# Step 2: Group logs by pipeline
grouped = df.groupby("pipeline_id", sort=True).agg({
    "message": lambda x: " ".join(x),
    "run_failed": "first"
}).reset_index()

texts = grouped["message"].astype(str).tolist()
labels = grouped["run_failed"].to_numpy()

print("Total pipeline sequences:", len(texts))

# Step 3: Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# Step 4: Create tokenizer
tokenizer = Tokenizer(
    num_words=1000,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(X_train)

# Step 5: Convert text into numerical sequences
train_sequences = tokenizer.texts_to_sequences(X_train)
test_sequences = tokenizer.texts_to_sequences(X_test)

# Step 6: Padding
max_length = max(
    max(len(seq) for seq in train_sequences),
    max(len(seq) for seq in test_sequences)
)

X_train_pad = pad_sequences(
    train_sequences,
    maxlen=max_length,
    padding="post",
    truncating="post"
)

X_test_pad = pad_sequences(
    test_sequences,
    maxlen=max_length,
    padding="post",
    truncating="post"
)

# Step 7: Save processed data
os.makedirs("DL/datasets/processed", exist_ok=True)

np.savez(
    "DL/datasets/processed/lstm_data.npz",
    X_train=X_train_pad,
    X_test=X_test_pad,
    y_train=y_train,
    y_test=y_test
)

# Step 8: Save tokenizer
with open("DL/datasets/processed/tokenizer.pkl", "wb") as file:
    pickle.dump(tokenizer, file)

# Step 9: Display results
print("\nPREPROCESSING COMPLETED!")
print("Training samples:", len(X_train_pad))
print("Testing samples:", len(X_test_pad))
print("Vocabulary size:", len(tokenizer.word_index))
print("Maximum sequence length:", max_length)

print("\nExample original log:")
print(X_train[0])

print("\nNumerical sequence:")
print(train_sequences[0])

print("\nPadded sequence:")
print(X_train_pad[0])

print("\nProcessed dataset saved successfully!")
