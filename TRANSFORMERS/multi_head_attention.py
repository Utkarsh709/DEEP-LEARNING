# multi_head_attention.py
# Multi-Head Attention example using TensorFlow/Keras

import tensorflow as tf


def main():
    # Create Multi-Head Attention layer
    mha = tf.keras.layers.MultiHeadAttention(
        num_heads=8,
        key_dim=64
    )

    # Dummy input: (batch_size, sequence_length, embedding_dim)
    x = tf.random.normal((32, 10, 64))

    # Self-attention: query = key = value = x
    output = mha(x, x)

    print("Input shape:", x.shape)
    print("Multi-Head Attention output shape:", output.shape)


if __name__ == "__main__":
    main()
