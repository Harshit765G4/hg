import tensorflow as tf


def run_tensorflow_normalization_demo():
    # 1. 20 explicit over run totals -> shape (4 batches, 5 items per batch)
    # Reshape each batch of 5 to (5, 1) so axis=0 is batch size 5 and axis=-1 is 1 feature
    batches = tf.constant(
        [
            [4.0, 6.0, 8.0, 10.0, 12.0],
            [6.0, 9.0, 12.0, 15.0, 18.0],
            [3.0, 5.0, 7.0, 9.0, 11.0],
            [10.0, 12.0, 14.0, 16.0, 18.0],
        ],
        dtype=tf.float32,
    )

    bn = tf.keras.layers.BatchNormalization(
        axis=-1,
        momentum=0.8,
        epsilon=1e-5,
        center=True,
        scale=True,
    )
    # Build with a dummy (5, 1) input so gamma (1.5) and beta (0.5) can be set explicitly
    _ = bn(tf.zeros((5, 1), dtype=tf.float32), training=False)
    bn.gamma.assign(tf.constant([1.5], dtype=tf.float32))
    bn.beta.assign(tf.constant([0.5], dtype=tf.float32))

    print("1. TensorFlow BatchNormalization with training=True (4 batches of 5):")
    for idx in range(batches.shape[0]):
        batch_col = tf.reshape(batches[idx], (5, 1))
        out = bn(batch_col, training=True)
        out_vals = [round(float(v), 3) for v in tf.reshape(out, (-1,)).numpy()]
        mov_mean = float(bn.moving_mean.numpy()[0])
        mov_var = float(bn.moving_variance.numpy()[0])
        print(
            f"   Batch {idx + 1}: out={out_vals} | "
            f"moving_mean={mov_mean:5.2f}, moving_var={mov_var:6.2f}"
        )

    # 2. Single-item [50.0] during inference using training=False (uses moving_mean & moving_variance)
    single_item = tf.constant([[50.0]], dtype=tf.float32)
    infer_out = bn(single_item, training=False)
    print(
        "\n2. Single-Item [50.0] with training=False:",
        [round(float(v), 4) for v in tf.reshape(infer_out, (-1,)).numpy()],
    )

    # 3. LayerNormalization across 3 subjects [Maths, Science, English] for Mike, Joe, and Jeffrey
    students = tf.constant(
        [
            [90.0, 85.0, 70.0],  # Mike
            [60.0, 65.0, 80.0],  # Joe
            [75.0, 80.0, 90.0],  # Jeffrey
        ],
        dtype=tf.float32,
    )
    ln = tf.keras.layers.LayerNormalization(
        axis=-1,
        epsilon=1e-5,
        center=True,
        scale=True,
    )
    ln_out = ln(students)

    names = ["Mike", "Joe", "Jeffrey"]
    print("\n3. TensorFlow LayerNormalization(axis=-1) per Student:")
    for name, row in zip(names, ln_out.numpy().tolist()):
        print(f"   {name:7s}: norm={[round(v, 4) for v in row]}")


if __name__ == "__main__":
    run_tensorflow_normalization_demo()