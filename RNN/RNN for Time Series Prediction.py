# rnn_model.py
# Simple RNN regression example using TensorFlow/Keras

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense


def main():
    # Set random seed for reproducibility
    np.random.seed(42)

    # Generate dummy sequential data
    # Shape: (samples, timesteps, features)
    X = np.random.rand(200, 20, 1)
    y = np.random.rand(200)  # Continuous target (regression)

    # Build the RNN model
    model = Sequential([
        SimpleRNN(64, input_shape=(20, 1), activation='tanh'),
        Dense(1)
    ])

    # Compile the model
    model.compile(
        optimizer='adam',
        loss='mse'
    )

    # Display model summary
    model.summary()

    # Train the model
    model.fit(
        X,
        y,
        epochs=15,
        batch_size=32,
        verbose=1
    )

    # Test prediction on new data
    X_test = np.random.rand(5, 20, 1)
    predictions = model.predict(X_test)

    print("\nSample Predictions:")
    print(predictions)


if __name__ == "__main__":
    main()
