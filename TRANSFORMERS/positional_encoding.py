# positional_encoding.py
# Positional Encoding used in Transformer models

import numpy as np
import tensorflow as tf


def positional_encoding(seq_len, d_model):
    """
    Compute positional encoding.

    Args:
        seq_len: length of the sequence
        d_model: embedding dimension

    Returns:
        Positional encoding tensor of shape (1, seq_len, d_model)
    """
    # Position indices (seq_len, 1)
    pos = np.arange(seq_len)[:, np.newaxis]

    # Dimension indices (1, d_model)
    i = np.arange(d_model)[np.newaxis, :]

    # Compute angle rates
    angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(d_model))
    angle_rads = pos * angle_rates

    # Apply sin to even indices
    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])

    # Apply cos to odd indices
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])

    # Add batch dimension
    pos_encoding = angle_rads[np.newaxis, ...]

    return tf.cast(pos_encoding, tf.float32)


def main():
    seq_len = 10
    d_model = 64

    pe = positional_encoding(seq_len, d_model)

    print("Positional Encoding shape:", pe.shape)
    print(pe)


if __name__ == "__main__":
    main()
