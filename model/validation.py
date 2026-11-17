"""
驗證二元 TinyCNN：比對 float vs INT8 模擬，列出全集指標 + 前 20 張逐張預測。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from medmnist import PathMNIST


TUMOR_CLASS = 8


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 4, kernel_size=3)
        self.pool  = nn.MaxPool2d(kernel_size=4, stride=4)
        self.fc    = nn.Linear(4 * 6 * 6, 1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x.squeeze(1)


def quantize_int8(t):
    qmax = 127
    max_abs = t.detach().abs().max().item()
    if max_abs == 0.0:
        return torch.zeros_like(t, dtype=torch.int8), 1.0
    scale = max_abs / qmax
    q = torch.round(t / scale).clamp(-128, 127).to(torch.int8)
    return q, scale


class QuantSim(nn.Module):
    def __init__(self, fmodel: TinyCNN):
        super().__init__()
        c1w_q, c1w_s = quantize_int8(fmodel.conv1.weight.data)
        c1b_q, c1b_s = quantize_int8(fmodel.conv1.bias.data)
        fcw_q, fcw_s = quantize_int8(fmodel.fc.weight.data)
        fcb_q, fcb_s = quantize_int8(fmodel.fc.bias.data)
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


def to_binary(labels):
    return (labels.squeeze().long() == TUMOR_CLASS).float()


def metrics(model, loader):
    tp = fp = tn = fn = 0
    with torch.no_grad():
        for images, labels in loader:
            y = to_binary(labels)
            pred = (model(images) > 0).float()
            tp += int(((pred == 1) & (y == 1)).sum())
            fp += int(((pred == 1) & (y == 0)).sum())
            tn += int(((pred == 0) & (y == 0)).sum())
            fn += int(((pred == 0) & (y == 1)).sum())
    n = tp + fp + tn + fn
    acc  = (tp + tn) / max(n, 1)
    rec  = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    f1   = 2 * prec * rec / max(prec + rec, 1e-9)
    return dict(acc=acc, rec=rec, prec=prec, f1=f1, tp=tp, fp=fp, tn=tn, fn=fn)


def main():
    fmodel = TinyCNN()
    try:
        fmodel.load_state_dict(torch.load('hardware_weights.pth', weights_only=True))
        print("✅ 已載入 hardware_weights.pth\n")
    except FileNotFoundError:
        print("❌ 找不到 hardware_weights.pth，請先跑 training.py")
        return
    fmodel.eval()
    qmodel = QuantSim(fmodel).eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[.5], std=[.5]),
    ])
    test_set    = PathMNIST(split='test', transform=transform, download=False)
    full_loader = DataLoader(test_set, batch_size=256, shuffle=False)
    one_loader  = DataLoader(test_set, batch_size=1,   shuffle=False)

    f = metrics(fmodel, full_loader)
    q = metrics(qmodel, full_loader)

    print(f"{'':<10} {'Float':>10} {'INT8':>10}")
    print(f"{'Accuracy':<10} {f['acc']*100:>9.2f}% {q['acc']*100:>9.2f}%")
    print(f"{'Recall':<10} {f['rec']*100:>9.2f}% {q['rec']*100:>9.2f}%")
    print(f"{'Precision':<10} {f['prec']*100:>9.2f}% {q['prec']*100:>9.2f}%")
    print(f"{'F1':<10} {f['f1']*100:>9.2f}% {q['f1']*100:>9.2f}%")
    print()
    print(f"Float Confusion: TP={f['tp']}  FP={f['fp']}  TN={f['tn']}  FN={f['fn']}")
    print(f"INT8  Confusion: TP={q['tp']}  FP={q['fp']}  TN={q['tn']}  FN={q['fn']}")
    print(f"INT8 對 Float 的掉準: acc {q['acc']*100 - f['acc']*100:+.2f}%, "
          f"F1 {q['f1']*100 - f['f1']*100:+.2f}%\n")

    # 前 20 張逐張比對
    print("=" * 60)
    print(f"{'#':<4} {'真實':<10} {'Float logit':>12} {'INT8 logit':>12}  Result")
    print("=" * 60)
    f_correct = q_correct = 0
    with torch.no_grad():
        for i, (img, lab) in enumerate(one_loader):
            if i >= 20:
                break
            y_true = int(to_binary(lab).item())
            f_logit = fmodel(img).item()
            q_logit = qmodel(img).item()
            f_pred = int(f_logit > 0)
            q_pred = int(q_logit > 0)
            f_correct += (f_pred == y_true)
            q_correct += (q_pred == y_true)
            f_mark = "✅" if f_pred == y_true else "❌"
            q_mark = "✅" if q_pred == y_true else "❌"
            true_name = "Tumor" if y_true == 1 else "NoTumor"
            print(f"{i+1:<4} {true_name:<10} {f_logit:>+12.4f} {q_logit:>+12.4f}  "
                  f"f={f_mark} q={q_mark}")
    print("=" * 60)
    print(f"前 20 張: float={f_correct}/20, INT8={q_correct}/20")


if __name__ == "__main__":
    main()
