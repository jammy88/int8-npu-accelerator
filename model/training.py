"""
TinyCNN binary classifier for PathMNIST: Tumor (1) vs Non-Tumor (0).

Architecture (minimal FPGA cost):
  Conv2d(3 -> 4, k=3, no pad) -> ReLU -> MaxPool(4,4) -> FC(144 -> 1)

Hardware decision rule:
  fc_logit > 0   ==> Tumor
  fc_logit <= 0  ==> No tumor
(no sigmoid needed in hardware -- just check the sign bit.)

Outputs:
  hardware_weights.pth  (float32, for validation)
  hardware_model.h      (INT8 + scales, for Verilog/C)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from medmnist import PathMNIST


TUMOR_CLASS = 8  # 'Tumor' in the 9-class label list


# ---------------------------------------------------------------------------
# 1. 模型
# ---------------------------------------------------------------------------
class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 4, kernel_size=3)        # 28 -> 26
        self.pool  = nn.MaxPool2d(kernel_size=4, stride=4) # 26 -> 6
        self.fc    = nn.Linear(4 * 6 * 6, 1)               # 144 -> 1 logit

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)         # raw logit, no sigmoid
        return x.squeeze(1)    # shape (N,)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def to_binary(labels: torch.Tensor) -> torch.Tensor:
    """Map 9-class labels to {0,1}: 1 = Tumor, 0 = anything else."""
    return (labels.squeeze().long() == TUMOR_CLASS).float()


# ---------------------------------------------------------------------------
# 2. INT8 量化（per-tensor symmetric）
# ---------------------------------------------------------------------------
def quantize_int8(t: torch.Tensor):
    qmax = 127
    max_abs = t.detach().abs().max().item()
    if max_abs == 0.0:
        return torch.zeros_like(t, dtype=torch.int8), 1.0
    scale = max_abs / qmax
    q = torch.round(t / scale).clamp(-128, 127).to(torch.int8)
    return q, scale


# ---------------------------------------------------------------------------
# 3. 訓練
# ---------------------------------------------------------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用裝置: {device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[.5], std=[.5]),
    ])

    train_set = PathMNIST(split='train', transform=transform, download=False)
    test_set  = PathMNIST(split='test',  transform=transform, download=False)
    train_loader = DataLoader(train_set, batch_size=128, shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_set,  batch_size=256, shuffle=False, num_workers=0)

    # 計算 pos_weight 處理類別不平衡
    train_labels = torch.tensor(train_set.labels).squeeze().long()
    n_pos = int((train_labels == TUMOR_CLASS).sum().item())
    n_neg = int(train_labels.numel() - n_pos)
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)
    print(f"訓練集: 腫瘤 {n_pos} / 非腫瘤 {n_neg}, pos_weight = {pos_weight.item():.3f}")

    model = TinyCNN().to(device)
    print(f"模型參數總數: {count_params(model)}")

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))

    EPOCHS = 8
    print(f"\n開始訓練 ({EPOCHS} epochs)...")
    for epoch in range(EPOCHS):
        model.train()
        for images, labels in train_loader:
            images = images.to(device)
            y = to_binary(labels).to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        # 每個 epoch 量 acc / recall / precision
        model.eval()
        tp = fp = tn = fn = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                y = to_binary(labels).to(device)
                pred = (model(images) > 0).float()
                tp += int(((pred == 1) & (y == 1)).sum())
                fp += int(((pred == 1) & (y == 0)).sum())
                tn += int(((pred == 0) & (y == 0)).sum())
                fn += int(((pred == 0) & (y == 1)).sum())
        acc  = (tp + tn) / max(tp + fp + tn + fn, 1)
        rec  = tp / max(tp + fn, 1)
        prec = tp / max(tp + fp, 1)
        f1   = 2 * prec * rec / max(prec + rec, 1e-9)
        print(f"  Epoch {epoch+1}: acc={acc*100:.2f}%  "
              f"recall={rec*100:.2f}%  prec={prec*100:.2f}%  F1={f1*100:.2f}%")

    # 存 float 權重
    model_cpu = model.cpu()
    torch.save(model_cpu.state_dict(), 'hardware_weights.pth')

    # ------------------------------------------------------------------
    # 4. 量化並驗證
    # ------------------------------------------------------------------
    c1w_q, c1w_s = quantize_int8(model_cpu.conv1.weight.data)
    c1b_q, c1b_s = quantize_int8(model_cpu.conv1.bias.data)
    fcw_q, fcw_s = quantize_int8(model_cpu.fc.weight.data)
    fcb_q, fcb_s = quantize_int8(model_cpu.fc.bias.data)

    class QuantSim(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1w = c1w_q.float() * c1w_s
            self.c1b = c1b_q.float() * c1b_s
            self.fcw = fcw_q.float() * fcw_s
            self.fcb = fcb_q.float() * fcb_s

        def forward(self, x):
            x = F.conv2d(x, self.c1w, self.c1b)
            x = F.relu(x)
            x = F.max_pool2d(x, 4, 4)
            x = x.view(x.size(0), -1)
            x = F.linear(x, self.fcw, self.fcb)
            return x.squeeze(1)

    qmodel = QuantSim().eval()
    tp = fp = tn = fn = 0
    with torch.no_grad():
        for images, labels in test_loader:
            y = to_binary(labels)
            pred = (qmodel(images) > 0).float()
            tp += int(((pred == 1) & (y == 1)).sum())
            fp += int(((pred == 1) & (y == 0)).sum())
            tn += int(((pred == 0) & (y == 0)).sum())
            fn += int(((pred == 0) & (y == 1)).sum())
    q_acc  = (tp + tn) / max(tp + fp + tn + fn, 1)
    q_rec  = tp / max(tp + fn, 1)
    q_prec = tp / max(tp + fp, 1)
    q_f1   = 2 * q_prec * q_rec / max(q_prec + q_rec, 1e-9)
    print(f"\nINT8 量化模擬: acc={q_acc*100:.2f}%  "
          f"recall={q_rec*100:.2f}%  prec={q_prec*100:.2f}%  F1={q_f1*100:.2f}%")

    # ------------------------------------------------------------------
    # 5. 寫出 hardware_model.h
    # ------------------------------------------------------------------
    def write_int8_array(f, name, tensor, dtype='int8_t', cols=16):
        flat = tensor.flatten().tolist()
        f.write(f"const {dtype} {name}[{len(flat)}] = {{\n  ")
        for i, v in enumerate(flat):
            f.write(f"{int(v):4d}")
            if i != len(flat) - 1:
                f.write(",")
            if (i + 1) % cols == 0 and i != len(flat) - 1:
                f.write("\n  ")
            else:
                f.write(" ")
        f.write("\n};\n\n")

    with open("hardware_model.h", "w", encoding="utf-8") as f:
        f.write("// =====================================================\n")
        f.write("// PathMNIST TinyCNN - Binary Tumor / Non-Tumor\n")
        f.write("// Architecture:\n")
        f.write("//   Conv2d(3->4, k=3, no pad) -> ReLU\n")
        f.write("//   -> MaxPool(4x4, stride=4)\n")
        f.write("//   -> FC(144 -> 1)  ==> single logit\n")
        f.write("// Hardware decision: fc_logit > 0  ==> Tumor\n")
        f.write("// Quantization: per-tensor symmetric INT8 (real = q * scale).\n")
        f.write("// =====================================================\n\n")
        f.write("#ifndef HARDWARE_MODEL_H\n#define HARDWARE_MODEL_H\n\n")
        f.write("#include <stdint.h>\n\n")

        f.write("// ---- shape constants ----\n")
        f.write("#define IN_C       3\n")
        f.write("#define IN_H       28\n")
        f.write("#define IN_W       28\n")
        f.write("#define CONV1_OUT  4\n")
        f.write("#define CONV1_K    3\n")
        f.write("#define CONV1_OH   26\n")
        f.write("#define CONV1_OW   26\n")
        f.write("#define POOL_K     4\n")
        f.write("#define POOL_OH    6\n")
        f.write("#define POOL_OW    6\n")
        f.write("#define FC_IN      144\n")
        f.write("#define FC_OUT     1\n\n")

        f.write("// ---- per-tensor scales (float) ----\n")
        f.write(f"#define CONV1_W_SCALE  {c1w_s:.10e}f\n")
        f.write(f"#define CONV1_B_SCALE  {c1b_s:.10e}f\n")
        f.write(f"#define FC_W_SCALE     {fcw_s:.10e}f\n")
        f.write(f"#define FC_B_SCALE     {fcb_s:.10e}f\n\n")

        f.write("// ---- INT8 weight tables ----\n")
        write_int8_array(f, "conv1_weights", c1w_q)
        write_int8_array(f, "conv1_bias",    c1b_q)
        write_int8_array(f, "fc_weights",    fcw_q)
        write_int8_array(f, "fc_bias",       fcb_q)

        f.write("#endif // HARDWARE_MODEL_H\n")

    print("\n已產生:")
    print("  hardware_weights.pth   (float32)")
    print("  hardware_model.h       (INT8)")


if __name__ == "__main__":
    main()
