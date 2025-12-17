# seq2seq_lstm.py
# Encoder–Decoder (Seq2Seq) LSTM example using TensorFlow/Keras

import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense


def main():
    # -----------------------------
    # Generate dummy sequence data
    # -----------------------------
    # Shape: (samples, timesteps, features)
    encoder_input_data = np.random.rand(200, 10, 1)
    decoder_input_data = np.random.rand(200, 10, 1)
    decoder_target_data = np.random.rand(200, 10, 1)

    latent_dim = 64

    # -----------------------------
    # Encoder
    # -----------------------------
    encoder_inputs = Input(shape=(10, 1), name="encoder_inputs")
    encoder_lstm = LSTM(latent_dim, return_state=True, name="encoder_lstm")

    _, state_h, state_c = encoder_lstm(encoder_inputs)
    encoder_states = [state_h, state_c]

    # -----------------------------
    # Decoder
    # -----------------------------
    decoder_inputs = Input(shape=(10, 1), name="decoder_inputs")
    decoder_lstm = LSTM(
        latent_dim,
        return_sequences=True,
        return_state=True,
        name="decoder_lstm"
    )

    decoder_outputs, _, _ = decoder_lstm(
        decoder_inputs,
        initial_state=encoder_states
    )

    decoder_dense = Dense(1, name="decoder_dense")
    decoder_outputs = decoder_dense(decoder_outputs)

    # -----------------------------
    # Seq2Seq Model
    # -----------------------------
    model = Model(
        [encoder_inputs, decoder_inputs],
        decoder_outputs,
        name="seq2seq_lstm"
    )

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    model.summary()

    # -----------------------------
    # Train model
    # -----------------------------
    model.fit(
        [encoder_input_data, decoder_input_data],
        decoder_target_data,
        epochs=10,
        batch_size=16,
        verbose=1
    )

    # -----------------------------
    # Test prediction
    # -----------------------------
    test_enc = np.random.rand(2, 10, 1)
    test_dec = np.random.rand(2, 10, 1)

    predictions = model.predict([test_enc, test_dec])

    print("\nSample Predictions Shape:", predictions.shape)
    print(predictions)


if __name__ == "__main__":
    main()
