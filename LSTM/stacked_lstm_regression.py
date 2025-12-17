# stacked_lstm_regression.py
# Stacked LSTM regression example using TensorFlow/Keras

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense


def main():
    # Reproducibility
    np.random.seed(42)

    # Generate dummy sequential data
    # Shape: (samples, timesteps, features)
    X = np.random.rand(300, 20, 1)
    y = np.random.rand(300)

    # Build stacked LSTM model
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(20, 1)),
        LSTM(32),
        Dense(1)
    ])

    # Compile model
    model.compile(
        optimizer="adam",
        loss="mse"
    )

    # Display model architecture
    model.summary()

    # Train model
    model.fit(
        X,
        y,
        epochs=12,
        batch_size=16,
        verbose=1
    )

    # Test prediction
    X_test = np.random.rand(5, 20, 1)
    predictions = model.predict(X_test)

    print("\nSample Predictions:")
    print(predictions)


if __name__ == "__main__":
    main()
