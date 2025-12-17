# text_rnn_embedding_lstm.py
# Text classification using Embedding + LSTM

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


def main():
    # -----------------------------
    # Sample text data
    # -----------------------------
    texts = [
        "I love machine learning",
        "Deep learning is amazing",
        "I hate bugs in code",
        "This project is very bad",
        "AI will change the world",
        "I dislike poor performance"
    ]

    # Labels: 1 = positive, 0 = negative
    labels = [1, 1, 0, 0, 1, 0]

    # -----------------------------
    # Tokenization
    # -----------------------------
    vocab_size = 1000
    max_len = 10

    tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)

    sequences = tokenizer.texts_to_sequences(texts)
    X = pad_sequences(sequences, maxlen=max_len, padding="post")
    y = np.array(labels)

    # -----------------------------
    # Build model
    # -----------------------------
    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=64, input_length=max_len),
        LSTM(64),
        Dense(1, activation='sigmoid')
    ])

    # -----------------------------
    # Compile model
    # -----------------------------
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    # -----------------------------
    # Train model
    # -----------------------------
    model.fit(
        X,
        y,
        epochs=20,
        batch_size=2,
        verbose=1
    )

    # -----------------------------
    # Test on new text
    # -----------------------------
    test_texts = ["I love AI", "This code is terrible"]
    test_seq = tokenizer.texts_to_sequences(test_texts)
    test_pad = pad_sequences(test_seq, maxlen=max_len, padding="post")

    predictions = model.predict(test_pad)

    print("\nPredictions:")
    for text, pred in zip(test_texts, predictions):
        sentiment = "Positive" if pred > 0.5 else "Negative"
        print(f"{text} -> {sentiment} ({pred[0]:.4f})")


if __name__ == "__main__":
    main()
