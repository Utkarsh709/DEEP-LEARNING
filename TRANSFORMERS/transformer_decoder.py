# transformer_decoder.py
# Transformer Decoder block using TensorFlow/Keras

import tensorflow as tf


class TransformerDecoder(tf.keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim):
        super().__init__()

        # Self-attention (decoder)
        self.att1 = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim
        )

        # Encoder–Decoder attention
        self.att2 = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim
        )

        # Feed Forward Network
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(ff_dim, activation="relu"),
            tf.keras.layers.Dense(embed_dim),
        ])

        # Layer Normalizations
        self.ln1 = tf.keras.layers.LayerNormalization()
        self.ln2 = tf.keras.layers.LayerNormalization()
        self.ln3 = tf.keras.layers.LayerNormalization()

    def call(self, x, enc_output):
        # 1️⃣ Self-attention
        att1 = self.att1(x, x)
        out1 = self.ln1(x + att1)

        # 2️⃣ Encoder–Decoder attention
        att2 = self.att2(out1, enc_output)
        out2 = self.ln2(out1 + att2)

        # 3️⃣ Feed-forward network
        ffn = self.ffn(out2)
        return self.ln3(out2 + ffn)


def main():
    # Dummy inputs
    x = tf.random.normal((32, 10, 64))        # Decoder input
    enc = tf.random.normal((32, 10, 64))      # Encoder output

    # Create decoder
    decoder = TransformerDecoder(
        embed_dim=64,
        num_heads=8,
        ff_dim=128
    )

    # Forward pass
    y = decoder(x, enc)

    print("Decoder output shape:", y.shape)


if __name__ == "__main__":
    main()
