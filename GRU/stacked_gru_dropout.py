# stacked_gru_dropout.py
# Stacked GRU with Dropout for time-series regression

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout


def main():
    # Reproducibility
    np.random.seed(42)

    # Generate dummy sequential data
    # Shape: (samples, timesteps, features)
    X = np.random.rand(300, 20, 1)
    y = np.random.rand(300)

    # Build stacked GRU model with Dropout
    model = Sequential([
        GRU(64, return_sequences=True, input_shape=(20, 1)),
        Dropout(0.3),
        GRU(32),
        Dropout(0.3),
        Dense(1)
    ])

    # Compile model
    model.compile(
        optimizer="adam",
        loss="mse"
    )

    # Display model summary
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
