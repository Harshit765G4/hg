import math
'''
Here is a clean, self-contained Python program using 20 explicit over run totals (4 batches of 5) plus a single-item [50.0] batch and student subject scores for LayerNorm.
'''

def standardize_features(values, mean, std, eps=1e-8):
    """Standardize values using explicit mean and standard deviation."""
    return [(v - mean) / (std + eps) for v in values]


def batch_norm_train(batch, gamma=1.0, beta=0.0, eps=1e-5):
    """Compute mini-batch mean/variance, normalize, and apply scale (gamma) and shift (beta)."""
    m = len(batch)
    mean_b = sum(batch) / m
    var_b = sum((x - mean_b) ** 2 for x in batch) / m
    std_b = math.sqrt(var_b + eps)

    normalized = [(x - mean_b) / std_b for x in batch]
    output = [gamma * x_hat + beta for x_hat in normalized]
    return output, mean_b, var_b


def batch_norm_infer(values, pop_mean, pop_var, gamma=1.0, beta=0.0, eps=1e-5):
    """Apply BatchNorm during inference using stored running population statistics."""
    std_pop = math.sqrt(pop_var + eps)
    return [gamma * ((x - pop_mean) / std_pop) + beta for x in values]


def layer_norm_sample(features, gamma=1.0, beta=0.0, eps=1e-5):
    """Normalize across features within a single sample (row)."""
    k = len(features)
    mean_s = sum(features) / k
    var_s = sum((x - mean_s) ** 2 for x in features) / k
    std_s = math.sqrt(var_s + eps)
    return [gamma * ((x - mean_s) / std_s) + beta for x in features]


def update_running_stats(pop_mean, pop_var, batch_mean, batch_var, momentum=0.8):
    """Update running population mean and variance via exponential moving average."""
    new_pop_mean = momentum * pop_mean + (1.0 - momentum) * batch_mean
    new_pop_var = momentum * pop_var + (1.0 - momentum) * batch_var
    return new_pop_mean, new_pop_var


def run_normalization_demo():
    # 20 explicit over run totals split into 4 mini-batches of 5
    batches = [
        [4.0, 6.0, 8.0, 10.0, 12.0],    # Batch 1 (mean = 8.0)
        [6.0, 9.0, 12.0, 15.0, 18.0],   # Batch 2 (mean = 12.0)
        [3.0, 5.0, 7.0, 9.0, 11.0],     # Batch 3 (mean = 7.0)
        [10.0, 12.0, 14.0, 16.0, 18.0], # Batch 4 (mean = 14.0)
    ]

    all_values = [val for batch in batches for val in batch]
    dataset_mean = sum(all_values) / len(all_values)
    dataset_std = math.sqrt(
        sum((x - dataset_mean) ** 2 for x in all_values) / len(all_values)
    )

    # 1. Input standardization across all 20 values
    scaled_all = standardize_features(all_values, dataset_mean, dataset_std)
    print(f"1. Dataset Mean={dataset_mean:.2f}, Std={dataset_std:.2f}")
    print("   Input Standardized (first 5):", [round(v, 4) for v in scaled_all[:5]])

    # 2. BatchNorm across 4 mini-batches of 5 with running population stats
    gamma = 1.5
    beta = 0.5
    pop_mean = dataset_mean
    pop_var = dataset_std ** 2

    print("\n2. Mini-Batch Normalization (batch_size = 5):")
    for idx, batch in enumerate(batches, start=1):
        bn_out, b_mean, b_var = batch_norm_train(batch, gamma=gamma, beta=beta)
        pop_mean, pop_var = update_running_stats(
            pop_mean, pop_var, b_mean, b_var, momentum=0.8
        )
        print(
            f"   Batch {idx}: batch_mean={b_mean:5.2f}, batch_var={b_var:6.2f} | "
            f"out={[round(v, 3) for v in bn_out]} | "
            f"running_mean={pop_mean:5.2f}, running_var={pop_var:6.2f}"
        )

    # 3. Inference on a single-item batch [50.0] using running population stats
    single_item = [50.0]
    _, single_b_mean, single_b_var = batch_norm_train(single_item)
    bn_infer_out = batch_norm_infer(single_item, pop_mean, pop_var, gamma=gamma, beta=beta)
    print(f"\n3. Single-Item Batch {single_item}: batch_var={single_b_var:.4f}")
    print("   BatchNorm Infer Output (using running stats):", [round(v, 4) for v in bn_infer_out])

    # 4. LayerNorm across features of single student rows (independent of batch size)
    students = {
        "Mike": [90.0, 85.0, 70.0],
        "Joe": [60.0, 65.0, 80.0],
        "Jeffrey": [75.0, 80.0, 90.0],
    }
    print("\n4. LayerNorm per Student [Maths, Science, English]:")
    for name, scores in students.items():
        ln_out = layer_norm_sample(scores, gamma=1.0, beta=0.0)
        print(f"   {name:7s}: raw={scores} -> norm={[round(v, 4) for v in ln_out]}")


if __name__ == "__main__":
    run_normalization_demo()