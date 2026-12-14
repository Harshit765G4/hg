import math

def standardize_features(values, mean, std, eps=1e-8):
    """Fit/apply input standardization using explicit mean and standard deviation."""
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
    """Apply BatchNorm at inference time using stored running population statistics."""
    std_pop = math.sqrt(pop_var + eps)
    return [gamma * ((x - pop_mean) / std_pop) + beta for x in values]

def layer_norm_sample(features, gamma=1.0, beta=0.0, eps=1e-5):
    """Normalize across features within a single sample (row)."""
    k = len(features)
    mean_s = sum(features) / k
    var_s = sum((x - mean_s) ** 2 for x in features) / k
    std_s = math.sqrt(var_s + eps)
    return [gamma * ((x - mean_s) / std_s) + beta for x in features]

def update_running_stats(pop_mean, pop_var, batch_mean, batch_var, momentum=0.9):
    """Update running population estimates via exponential moving average."""
    new_pop_mean = momentum * pop_mean + (1.0 - momentum) * batch_mean
    new_pop_var = momentum * pop_var + (1.0 - momentum) * batch_var
    return new_pop_mean, new_pop_var


def run_normalization_demo(): 
    # 1. Input standardization example (explicit numbers)
    raw_scores = [4.0, 10.0, 16.0]
    raw_mean = sum(raw_scores) / len(raw_scores)
    raw_std = math.sqrt(sum((x - raw_mean) ** 2 for x in raw_scores) / len(raw_scores))
    scaled = standardize_features(raw_scores, raw_mean, raw_std)
    print("1. Input Standardization:", [round(v, 4) for v in scaled])

    # 2. BatchNorm training pass + running population stats
    over_runs = [4.0, 10.0, 16.0]
    bn_train_out, b_mean, b_var = batch_norm_train(over_runs, gamma=2.0, beta=1.0)
    pop_mean, pop_var = update_running_stats(
        pop_mean=10.0, pop_var=24.0, batch_mean=b_mean, batch_var=b_var, momentum=0.9
    )
    print("2. BatchNorm Train Output:", [round(v, 4) for v in bn_train_out])
    print(f"   Batch Mean={b_mean:.2f}, Batch Var={b_var:.2f} -> Pop Mean={pop_mean:.4f}, Pop Var={pop_var:.4f}")

    # 3. Inference on a single-item batch [50.0] using running stats vs. batch stats
    single_item = [50.0]
    _, single_b_mean, single_b_var = batch_norm_train(single_item)
    bn_infer_out = batch_norm_infer(single_item, pop_mean, pop_var, gamma=2.0, beta=1.0)
    print(f"3. Single-Item Batch {single_item}: batch_var={single_b_var:.4f} (zero spread)")
    print("   BatchNorm Infer Output (uses running stats):", [round(v, 4) for v in bn_infer_out])

    # 4. LayerNorm across features of one sample (e.g., Mike's 3 subjects: Maths, Science, English)
    mike_subjects = [90.0, 85.0, 70.0]
    ln_out = layer_norm_sample(mike_subjects, gamma=1.0, beta=0.0)
    print("4. LayerNorm on Mike [Maths, Science, English]:", [round(v, 4) for v in ln_out])


if __name__ == "__main__":
    run_normalization_demo()