import torch
import torch.nn as nn


def run_pytorch_normalization_demo():
    # 1. 20 explicit over run totals -> shape (4 batches, 5 items per batch)
    # Treated as 1 feature channel across 5 items per batch using BatchNorm1d(num_features=1)
    batches = torch.tensor(
        [
            [4.0, 6.0, 8.0, 10.0, 12.0],
            [6.0, 9.0, 12.0, 15.0, 18.0],
            [3.0, 5.0, 7.0, 9.0, 11.0],
            [10.0, 12.0, 14.0, 16.0, 18.0],
        ],
        dtype=torch.float32,
    )

    bn = nn.BatchNorm1d(num_features=1, eps=1e-5, momentum=0.2, affine=True, track_running_stats=True)
    with torch.no_grad():
        bn.weight.fill_(1.5)  # gamma = 1.5
        bn.bias.fill_(0.5)    # beta = 0.5

    bn.train()
    print("1. PyTorch BatchNorm1d in train() mode (4 batches of 5):")
    for idx in range(batches.size(0)):
        # Reshape (5,) -> (5, 1) so dim 0 is batch items and dim 1 is num_features=1
        batch_col = batches[idx].unsqueeze(1)
        out = bn(batch_col).squeeze(1)
        print(
            f"   Batch {idx + 1}: out={[round(v, 3) for v in out.tolist()]} | "
            f"running_mean={bn.running_mean.item():5.2f}, running_var={bn.running_var.item():6.2f}"
        )

    # 2. Single-item [50.0] at inference time using model.eval() + torch.no_grad()
    # Note: in PyTorch, BatchNorm1d during train() requires batch size > 1 when track_running_stats=True;
    # in eval() mode, batch size = 1 works cleanly because it uses running_mean and running_var.
    bn.eval()
    single_item = torch.tensor([[50.0]], dtype=torch.float32)
    with torch.no_grad():
        infer_out = bn(single_item).squeeze(1)
    print("\n2. Single-Item [50.0] in eval() mode:", [round(v, 4) for v in infer_out.tolist()])

    # 3. LayerNorm across 3 subjects [Maths, Science, English] for Mike, Joe, and Jeffrey
    students = torch.tensor(
        [
            [90.0, 85.0, 70.0],  # Mike
            [60.0, 65.0, 80.0],  # Joe
            [75.0, 80.0, 90.0],  # Jeffrey
        ],
        dtype=torch.float32,
    )
    ln = nn.LayerNorm(normalized_shape=3, eps=1e-5, elementwise_affine=True)
    with torch.no_grad():
        ln_out = ln(students)

    names = ["Mike", "Joe", "Jeffrey"]
    print("\n3. PyTorch LayerNorm(3) per Student:")
    for name, row in zip(names, ln_out.tolist()):
        print(f"   {name:7s}: norm={[round(v, 4) for v in row]}")


if __name__ == "__main__":
    run_pytorch_normalization_demo()