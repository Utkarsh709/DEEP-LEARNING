# deep_stacked_gru.py
# Deep stacked GRU with Dropout for time-series regression

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout


def main():
    # Reproducibility
    np.random.seed(42)

    # Generate time-series like data
    # Shape: (samples, timesteps, features)
    X = np.random.rand(400, 30, 1)
    y = np.random.rand(400)

    # Build deep stacked GRU model
    model = Sequential([
        GRU(128, return_sequences=True, input_shape=(30, 1)),
        Dropout(0.4),

        GRU(64, return_sequences=True),
        Dropout(0.3),

        GRU(32),
        Dense(1)
    ])

    # Compile model
    model.compile(
        optimizer="adam",
        loss="mse"
    )

    # Show model architecture
    model.summary()

    # Train model
    model.fit(
        X,
        y,
        epochs=25,
        batch_size=32,
        verbose=1
    )

    # Test prediction
    X_test = np.random.rand(5, 30, 1)
    predictions = model.predict(X_test)

    print("\nSample Predictions:")
    print(predictions)


if __name__ == "__main__":
    main()
