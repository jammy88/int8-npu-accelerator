"""gen_weight_hex.py
Pack TinyCNN weights into the ROM image used by Verilog ($readmemh).

Storage scheme (per-tensor symmetric INT8 weights, INT32 biases):
    weights : INT8  -- as-is from quantize_int8(...)
    biases  : INT32 -- rescaled so the bias addend matches the
                       integer accumulator's scale, i.e.
                         bias_int = bias_float / acc_scale
                       where
                         acc_scale_conv = c1w_scale * x_scale
                         acc_scale_fc   = c1w_scale * x_scale * 2**CONV_SHIFT
                                          * fcw_scale
                       (TFLite-style fused bias quantization.)

Why INT32 biases?  With per-tensor symmetric INT8 quantization the
weight scale and the natural bias scale differ by ~64x (conv1) and
~5000x (fc).  Adding an INT8 bias to an INT32 accumulator throws the
sign of the final logit -- the asymmetric FC weight distribution then
dominates and every prediction collapses to "no tumor".  Scaling biases
into the accumulator's domain fixes this.

ROM word layout (each section padded to 64-bit word boundary):
    [conv1_weights | pad] [conv1_biases (INT32) | pad]
    [fc_weights    | pad] [fc_bias    (INT32) | pad]

Byte order within a word: LSB first (byte 0 -> word[7:0]).
"""

import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Hardware parameters (must match TensorUnit.v parameters!)
CONV_SHIFT = 7
X_SCALE_INT_TO_FLOAT = 1.0 / 127.5    # img_int8 = round(uint8 - 128)


# Same model definition as training.py / image_to_hex.py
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


def quantize_int8(t: torch.Tensor):
    qmax = 127
    max_abs = t.abs().max().item()
    if max_abs == 0:
        return torch.zeros_like(t, dtype=torch.int8), 1.0
    scale = max_abs / qmax
    q = torch.round(t / scale).clamp(-128, 127).to(torch.int8)
    return q, scale


def pack_int32_le(x: int) -> list[int]:
    """Pack a signed int32 as 4 unsigned bytes, LSB-first."""
    x = x & 0xFFFFFFFF                    # 2's complement
    return [x & 0xFF, (x >> 8) & 0xFF, (x >> 16) & 0xFF, (x >> 24) & 0xFF]


def pack_int8(b: int) -> int:
    return b & 0xFF


def main():
    m = TinyCNN()
    m.load_state_dict(torch.load('hardware_weights.pth', weights_only=True))
    m.eval()

    # ---- weights (INT8) ----
    c1w_q, c1w_s = quantize_int8(m.conv1.weight.data)
    fcw_q, fcw_s = quantize_int8(m.fc.weight.data)

    # ---- biases (INT32 in accumulator scale) ----
    acc_scale_conv = c1w_s * X_SCALE_INT_TO_FLOAT
    c1b_int32 = torch.round(m.conv1.bias.data / acc_scale_conv).long().tolist()

    pool_scale = c1w_s * X_SCALE_INT_TO_FLOAT * (2 ** CONV_SHIFT)
    fcb_int32 = round(m.fc.bias.data.item() / (pool_scale * fcw_s))

    print(f"CONV_SHIFT          = {CONV_SHIFT}")
    print(f"c1w_scale           = {c1w_s:.6e}")
    print(f"fcw_scale           = {fcw_s:.6e}")
    print(f"acc_scale (conv)    = {acc_scale_conv:.6e}")
    print(f"pool_scale          = {pool_scale:.6e}")
    print(f"conv1 bias INT32    = {c1b_int32}")
    print(f"fc bias INT32       = {fcb_int32}")

    # ---- pack into ROM byte stream ----
    flat: list[int] = []

    # 1) conv1 weights
    conv1_w_off = len(flat) // 8
    for v in c1w_q.numpy().flatten():
        flat.append(pack_int8(int(v)))
    while len(flat) % 8 != 0:
        flat.append(0)

    # 2) conv1 biases (INT32, 4 values, 16 bytes -> 2 words)
    conv1_b_off = len(flat) // 8
    for b in c1b_int32:
        flat.extend(pack_int32_le(b))
    while len(flat) % 8 != 0:
        flat.append(0)

    # 3) fc weights
    fc_w_off = len(flat) // 8
    for v in fcw_q.numpy().flatten():
        flat.append(pack_int8(int(v)))
    while len(flat) % 8 != 0:
        flat.append(0)

    # 4) fc bias (1 INT32, 4 bytes -> 1 word)
    fc_b_off = len(flat) // 8
    flat.extend(pack_int32_le(fcb_int32))
    while len(flat) % 8 != 0:
        flat.append(0)

    used_words = len(flat) // 8
    print(f"\nROM offsets: conv1_w=0x{conv1_w_off:02x}  conv1_b=0x{conv1_b_off:02x}  "
          f"fc_w=0x{fc_w_off:02x}  fc_b=0x{fc_b_off:02x}")
    print(f"ROM words used: {used_words} / 64")
    if used_words > 64:
        print("ERROR: ROM too small.", file=sys.stderr)
        sys.exit(1)

    # ---- write weights.hex (64 lines, 16 hex chars each) ----
    words = []
    for i in range(0, len(flat), 8):
        chunk = flat[i:i + 8]
        val = 0
        for j, b in enumerate(chunk):
            val |= (b & 0xFF) << (j * 8)
        words.append(val)
    while len(words) < 64:
        words.append(0)

    with open('weights.hex', 'w') as f:
        for w in words:
            f.write(f"{w:016x}\n")
    print("wrote weights.hex")

    # ---- sanity-check that the localparams hardcoded in TensorUnit.v ----
    # ---- still match what the model produces.  If you changed the    ----
    # ---- network architecture and the offsets shift, update           ----
    # ---- TensorUnit.v's `localparam` block to the values printed.    ----
    expected = {
        'CONV_SHIFT'      : 7,
        'ROM_CONV1_W_BASE': 0x00,
        'ROM_CONV1_B_BASE': 0x0e,
        'ROM_FC_W_BASE'   : 0x10,
        'ROM_FC_B_BASE'   : 0x22,
    }
    actual = {
        'CONV_SHIFT'      : CONV_SHIFT,
        'ROM_CONV1_W_BASE': conv1_w_off,
        'ROM_CONV1_B_BASE': conv1_b_off,
        'ROM_FC_W_BASE'   : fc_w_off,
        'ROM_FC_B_BASE'   : fc_b_off,
    }
    mismatches = [(k, expected[k], actual[k]) for k in expected if expected[k] != actual[k]]
    if mismatches:
        print("\n!!  WARNING: TensorUnit.v localparams disagree with this build  !!")
        for k, e, a in mismatches:
            print(f"     {k}: TensorUnit.v has 0x{e:02x}, but should be 0x{a:02x}")
        print("    -> edit the `localparam` block at the top of TensorUnit.v.")
    else:
        print("ROM offsets match TensorUnit.v localparams (no Verilog changes needed).")


if __name__ == '__main__':
    main()
