# lstm_timeseries.py
# Time-series regression using LSTM (TensorFlow/Keras)

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense


def main():
    # Reproducibility
    np.random.seed(42)

    # Generate time-series like data
    # Shape: (samples, timesteps, features)
    X = np.random.rand(250, 30, 1)
    y = np.random.rand(250)

    # Build LSTM model
    model = Sequential([
        LSTM(64, input_shape=(30, 1)),
        Dense(1)
    ])

    # Compile model
    model.compile(
        optimizer="adam",
        loss="mse"
    )

    # Show model summary
    model.summary()

    # Train model
    model.fit(
        X,
        y,
        epochs=15,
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
