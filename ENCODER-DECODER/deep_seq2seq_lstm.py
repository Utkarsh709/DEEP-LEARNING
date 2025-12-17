# deep_seq2seq_lstm.py
# Deep Encoder–Decoder (Seq2Seq) LSTM using TensorFlow/Keras

import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense


def main():
    # -----------------------------
    # Generate dummy sequence data
    # -----------------------------
    # Shape: (samples, timesteps, features)
    encoder_input_data = np.random.rand(300, 15, 1)
    decoder_input_data = np.random.rand(300, 15, 1)
    decoder_target_data = np.random.rand(300, 15, 1)

    # -----------------------------
    # Encoder (Stacked LSTM)
    # -----------------------------
    encoder_inputs = Input(shape=(15, 1), name="encoder_inputs")

    # First encoder LSTM (returns full sequence)
    encoder_lstm1 = LSTM(128, return_sequences=True, name="encoder_lstm_1")
    x = encoder_lstm1(encoder_inputs)

    # Second encoder LSTM (returns final states)
    encoder_lstm2 = LSTM(64, return_state=True, name="encoder_lstm_2")
    _, state_h, state_c = encoder_lstm2(x)

    encoder_states = [state_h, state_c]

    # -----------------------------
    # Decoder
    # -----------------------------
    decoder_inputs = Input(shape=(15, 1), name="decoder_inputs")

    decoder_lstm = LSTM(
        64,
        return_sequences=True,
        name="decoder_lstm"
    )

    decoder_outputs = decoder_lstm(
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
        name="deep_seq2seq_lstm"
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
        epochs=12,
        batch_size=16,
        verbose=1
    )

    # -----------------------------
    # Test prediction
    # -----------------------------
    test_enc = np.random.rand(2, 15, 1)
    test_dec = np.random.rand(2, 15, 1)

    predictions = model.predict([test_enc, test_dec])

    print("\nPrediction shape:", predictions.shape)
    print(predictions)


if __name__ == "__main__":
    main()
