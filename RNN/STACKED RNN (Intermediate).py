# stacked_rnn.py
# Stacked SimpleRNN example (regression)

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense


def main():
    # Reproducibility
    np.random.seed(42)

    # Generate dummy sequential data
    # Shape: (samples, timesteps, features)
    X = np.random.rand(200, 20, 1)
    y = np.random.rand(200)

    # Build stacked RNN model
    model = Sequential([
        SimpleRNN(64, return_sequences=True, input_shape=(20, 1)),
        SimpleRNN(32),
        Dense(1)
    ])

    # Compile model
    model.compile(
        optimizer='adam',
        loss='mse'
    )

    # Model summary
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
