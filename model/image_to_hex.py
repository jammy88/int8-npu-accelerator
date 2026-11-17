"""image_to_hex.py
Convert one PathMNIST test image into image_test.hex (294 x 64-bit words) for
the Verilog testbench.  Also runs a bit-accurate INT8 hardware simulation
so you have a "golden" tumor / no-tumor expected answer to compare with.

Usage:
    python image_to_hex.py --idx 7

Quantization for the input image:
    img_int8 = uint8 - 128       (range -128..127, signed)

Byte packing convention (matches Convertible_FIFO_Mem / TensorUnit):
    word[7:0]    = byte 0
    word[63:56]  = byte 7
The 28x28x3 image is flattened in HWC (row-major, channel innermost) so
that bytes 0..2 are pixel(0,0,RGB), bytes 3..5 are pixel(0,1,RGB), ...
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from medmnist import PathMNIST


TUMOR_CLASS = 8


# Same architecture as training.py / validation.py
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


CONV_SHIFT = 7
X_SCALE_INT_TO_FLOAT = 1.0 / 127.5    # img_int8 = uint8 - 128


def fused_int_biases(model):
    """Return TFLite-style INT32 biases that match the HW accumulator scale.
    Returns (c1b_int32 list[4], fcb_int32 int)."""
    _, c1w_s = quantize_int8(model.conv1.weight.data)
    _, fcw_s = quantize_int8(model.fc.weight.data)
    acc_scale_conv = c1w_s * X_SCALE_INT_TO_FLOAT
    pool_scale     = acc_scale_conv * (2 ** CONV_SHIFT)
    c1b_i32 = torch.round(model.conv1.bias.data / acc_scale_conv).long().tolist()
    fcb_i32 = round(model.fc.bias.data.item() / (pool_scale * fcw_s))
    return c1b_i32, fcb_i32


def hw_simulate(img_int8: np.ndarray, c1w: np.ndarray, c1b_i32: list,
                fcw: np.ndarray, fcb_i32: int, conv_shift: int = CONV_SHIFT):
    """Bit-accurate Python mirror of TensorUnit (with TFLite-style INT32 biases).

       img_int8  shape (28,28,3) int8 (HWC), centered at uint8 - 128
       c1w       shape (4,3,3,3) int8 (per-tensor symmetric quant)
       c1b_i32   list[4]         INT32, fused bias scale
       fcw       shape (1,144) or (144,) int8
       fcb_i32   int              INT32, fused bias scale
    """
    img   = img_int8.astype(np.int32)
    c1w_i = c1w.astype(np.int32)
    fcw_i = np.asarray(fcw, dtype=np.int32).reshape(-1)

    pool_out = np.zeros((4, 6, 6), dtype=np.int8)
    for oc in range(4):
        for py in range(6):
            for px in range(6):
                best = 0
                for j in range(4):
                    for i in range(4):
                        oy = py * 4 + j
                        ox = px * 4 + i
                        if oy >= 24 or ox >= 24:
                            continue
                        acc = int(c1b_i32[oc])     # INT32 fused bias
                        for ic in range(3):
                            for ky in range(3):
                                for kx in range(3):
                                    acc += int(img[oy + ky, ox + kx, ic]) \
                                         * int(c1w_i[oc, ic, ky, kx])
                        if acc > best:
                            best = acc
                v = best >> conv_shift
                if v > 127:  v = 127
                if v < -128: v = -128
                pool_out[oc, py, px] = v

    fc_input = pool_out.flatten().astype(np.int32)  # (oc, py, px) order
    fc_acc = int(fcb_i32)
    for i in range(144):
        fc_acc += int(fc_input[i]) * int(fcw_i[i])
    return fc_acc, fc_acc > 0, pool_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--idx', type=int, default=0, help='test image index')
    args = ap.parse_args()

    # Get the raw image (uint8) without any torchvision normalization
    test_set = PathMNIST(split='test', transform=None, download=False)
    img_pil, lbl = test_set[args.idx]
    arr = np.array(img_pil, dtype=np.uint8)        # (28,28,3) uint8
    print(f"image #{args.idx}: shape={arr.shape}, label={int(lbl[0])} "
          f"({'Tumor' if int(lbl[0]) == TUMOR_CLASS else 'NoTumor'})")

    # Quantize to INT8 by centering at 0
    img_int8 = (arr.astype(np.int16) - 128).clip(-128, 127).astype(np.int8)

    # Flatten in HWC linear order, pack 8 bytes per 64-bit word
    flat = img_int8.flatten()
    n = len(flat)
    while len(flat) % 8 != 0:
        flat = np.append(flat, np.int8(0))
    n_words = len(flat) // 8
    print(f"image bytes: {n}, padded to {len(flat)} -> {n_words} 64-bit words")

    with open('image_test.hex', 'w') as f:
        for w in range(n_words):
            chunk = flat[w * 8:(w + 1) * 8]
            val = 0
            for i, b in enumerate(chunk):
                val |= (int(b) & 0xFF) << (i * 8)
            f.write(f"{val:016x}\n")
    print(f"wrote image_test.hex ({n_words} lines)")

    # ---- Compute golden output ----
    # 1. Float reference
    fmodel = TinyCNN()
    fmodel.load_state_dict(torch.load('hardware_weights.pth', weights_only=True))
    fmodel.eval()
    img_f = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
    img_f = (img_f - 0.5) / 0.5
    with torch.no_grad():
        f_logit = fmodel(img_f.unsqueeze(0)).item()

    # 2. Bit-accurate hardware reference (with fused INT32 biases)
    c1w = quantize_int8(fmodel.conv1.weight.data)[0].numpy()  # (4,3,3,3)
    fcw = quantize_int8(fmodel.fc.weight.data)[0].numpy()     # (1,144)
    c1b_i32, fcb_i32 = fused_int_biases(fmodel)
    hw_logit, hw_tumor, _ = hw_simulate(img_int8, c1w, c1b_i32, fcw, fcb_i32)

    print()
    print(f"  float logit : {f_logit:+.4f}  -> {'TUMOR' if f_logit > 0 else 'NoTumor'}")
    print(f"  HW    logit : {hw_logit}  -> {'TUMOR' if hw_tumor else 'NoTumor'}")
    print(f"  true        : {'TUMOR' if int(lbl[0]) == TUMOR_CLASS else 'NoTumor'}")
    print()
    print("Hardware testbench should report result_tumor = "
          f"{1 if hw_tumor else 0}")


if __name__ == '__main__':
    main()
