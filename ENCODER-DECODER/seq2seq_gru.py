# seq2seq_gru.py
# Encoder–Decoder (Seq2Seq) GRU example using TensorFlow/Keras

import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, GRU, Dense


def main():
    # -----------------------------
    # Generate dummy sequence data
    # -----------------------------
    # Shape: (samples, timesteps, features)
    encoder_input_data = np.random.rand(250, 12, 1)
    decoder_input_data = np.random.rand(250, 12, 1)
    decoder_target_data = np.random.rand(250, 12, 1)

    latent_dim = 64

    # -----------------------------
    # Encoder
    # -----------------------------
    encoder_inputs = Input(shape=(12, 1), name="encoder_inputs")
    encoder_gru = GRU(latent_dim, return_state=True, name="encoder_gru")

    _, encoder_state = encoder_gru(encoder_inputs)

    # -----------------------------
    # Decoder
    # -----------------------------
    decoder_inputs = Input(shape=(12, 1), name="decoder_inputs")
    decoder_gru = GRU(
        latent_dim,
        return_sequences=True,
        name="decoder_gru"
    )

    decoder_outputs = decoder_gru(
        decoder_inputs,
        initial_state=encoder_state
    )

    decoder_dense = Dense(1, name="decoder_dense")
    decoder_outputs = decoder_dense(decoder_outputs)

    # -----------------------------
    # Seq2Seq Model
    # -----------------------------
    model = Model(
        [encoder_inputs, decoder_inputs],
        decoder_outputs,
        name="seq2seq_gru"
    )

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    # Model summary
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
    test_enc = np.random.rand(2, 12, 1)
    test_dec = np.random.rand(2, 12, 1)

    predictions = model.predict([test_enc, test_dec])

    print("\nPrediction shape:", predictions.shape)
    print(predictions)


if __name__ == "__main__":
    main()
