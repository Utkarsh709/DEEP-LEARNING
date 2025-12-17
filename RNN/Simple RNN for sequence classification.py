import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

def main():
    # Dummy sequence data
    X = np.random.rand(100, 10, 1)   # samples, timesteps, features
    y = np.random.randint(0, 2, 100)

    # Model
    model = Sequential([
        SimpleRNN(32, activation='tanh', input_shape=(10, 1)),
        Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    # Train
    model.fit(X, y, epochs=10, batch_size=16)

if __name__ == "__main__":
    main()
