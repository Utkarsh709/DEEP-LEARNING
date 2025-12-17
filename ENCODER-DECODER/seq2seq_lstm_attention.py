# seq2seq_lstm_attention.py
# Encoder–Decoder (Seq2Seq) LSTM with Attention using TensorFlow/Keras

import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Attention


def main():
    # -----------------------------
    # Generate dummy sequence data
    # -----------------------------
    # Encoder/Decoder feature size = 64
    encoder_input_data = np.random.rand(200, 10, 64)
    decoder_input_data = np.random.rand(200, 10, 64)
    decoder_target_data = np.random.rand(200, 10, 1)

    latent_dim = 64

    # -----------------------------
    # Encoder
    # -----------------------------
    encoder_inputs = Input(shape=(10, 64), name="encoder_inputs")

    encoder_outputs, state_h, state_c = LSTM(
        latent_dim,
        return_sequences=True,
        return_state=True,
        name="encoder_lstm"
    )(encoder_inputs)

    encoder_states = [state_h, state_c]

    # -----------------------------
    # Decoder
    # -----------------------------
    decoder_inputs = Input(shape=(10, 64), name="decoder_inputs")

    decoder_lstm_outputs = LSTM(
        latent_dim,
        return_sequences=True,
        name="decoder_lstm"
    )(decoder_inputs, initial_state=encoder_states)

    # -----------------------------
    # Attention Mechanism
    # -----------------------------
    attention = Attention(name="attention_layer")

    # context shape: (batch, decoder_timesteps, latent_dim)
    context = attention([decoder_lstm_outputs, encoder_outputs])

    # -----------------------------
    # Output Layer
    # -----------------------------
    decoder_outputs = Dense(1, name="decoder_dense")(context)

    # -----------------------------
    # Seq2Seq Attention Model
    # -----------------------------
    model = Model(
        [encoder_inputs, decoder_inputs],
        decoder_outputs,
        name="seq2seq_lstm_attention"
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
        epochs=15,
        batch_size=16,
        verbose=1
    )

    # -----------------------------
    # Test prediction
    # -----------------------------
    test_enc = np.random.rand(2, 10, 64)
    test_dec = np.random.rand(2, 10, 64)

    predictions = model.predict([test_enc, test_dec])

    print("\nPrediction shape:", predictions.shape)
    print(predictions)


if __name__ == "__main__":
    main()
