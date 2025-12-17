# transformer_encoder.py
# Transformer Encoder block using TensorFlow/Keras

import tensorflow as tf


class TransformerEncoder(tf.keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim):
        super().__init__()

        # Multi-Head Self-Attention
        self.att = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim
        )

        # Feed Forward Network
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(ff_dim, activation="relu"),
            tf.keras.layers.Dense(embed_dim),
        ])

        # Layer Normalization
        self.layernorm1 = tf.keras.layers.LayerNormalization()
        self.layernorm2 = tf.keras.layers.LayerNormalization()

    def call(self, inputs):
        # Self-attention
        attn_output = self.att(inputs, inputs)

        # Residual connection + normalization
        out1 = self.layernorm1(inputs + attn_output)

        # Feed-forward network
        ffn_output = self.ffn(out1)

        # Residual connection + normalization
        return self.layernorm2(out1 + ffn_output)


def main():
    # Dummy input: (batch_size, sequence_length, embedding_dim)
    x = tf.random.normal((32, 10, 64))

    # Create Transformer Encoder
    encoder = TransformerEncoder(
        embed_dim=64,
        num_heads=8,
        ff_dim=128
    )

    # Forward pass
    y = encoder(x)

    print("Input shape:", x.shape)
    print("Output shape:", y.shape)


if __name__ == "__main__":
    main()
