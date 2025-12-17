# bidirectional_lstm.py
# Bidirectional LSTM regression example using TensorFlow/Keras

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Bidirectional


def main():
    # Reproducibility
    np.random.seed(42)

    # Generate dummy sequential data
    # Shape: (samples, timesteps, features)
    X = np.random.rand(200, 20, 1)
    y = np.random.rand(200)

    # Build the Bidirectional LSTM model
    model = Sequential([
        Bidirectional(LSTM(64), input_shape=(20, 1)),
        Dense(1)
    ])

    # Compile model
    model.compile(
        optimizer='adam',
        loss='mse'
    )

    # Show model architecture
    model.summary()

    # Train model
    model.fit(
        X,
        y,
        epochs=20,
        batch_size=32,
        verbose=1
    )

    # Test prediction
    X_test = np.random.rand(5, 20, 1)
    predictions = model.predict(X_test)

    print("\nSample Predictions:")
    print(predictions)


if __name__ == "__main__":
    main()
