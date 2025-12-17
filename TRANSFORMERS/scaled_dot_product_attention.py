# scaled_dot_product_attention.py
# Implementation of Scaled Dot-Product Attention (core of Transformers)

import tensorflow as tf
import numpy as np


def scaled_dot_product_attention(Q, K, V):
    """
    Compute scaled dot-product attention.

    Args:
        Q: Query tensor (..., seq_len_q, depth)
        K: Key tensor (..., seq_len_k, depth)
        V: Value tensor (..., seq_len_v, depth)

    Returns:
        output: Attention output
        weights: Attention weights
    """
    # Q · K^T
    matmul_qk = tf.matmul(Q, K, transpose_b=True)

    # Scale by sqrt(dk)
    dk = tf.cast(tf.shape(K)[-1], tf.float32)
    scaled_logits = matmul_qk / tf.math.sqrt(dk)

    # Softmax to get attention weights
    weights = tf.nn.softmax(scaled_logits, axis=-1)

    # Multiply weights with V
    output = tf.matmul(weights, V)

    return output, weights


def main():
    # Create dummy Q, K, V tensors
    # Shape: (batch_size, sequence_length, embedding_dim)
    Q = tf.random.normal((1, 5, 64))
    K = tf.random.normal((1, 5, 64))
    V = tf.random.normal((1, 5, 64))

    # Apply attention
    output, attention_weights = scaled_dot_product_attention(Q, K, V)

    print("Output shape:", output.shape)
    print("Attention weights shape:", attention_weights.shape)
    print("\nAttention weights:")
    print(attention_weights.numpy())


if __name__ == "__main__":
    main()
