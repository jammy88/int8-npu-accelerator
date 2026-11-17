# INT8 NPU Accelerator

Verilog RTL implementation of an INT8 CNN inference accelerator, integrated
into the NetFPGA-1G data path and taken through a 45 nm synthesis and
place-and-route flow. Takes a 28×28×3 image over Ethernet and returns a
single-bit classification.

Network: `Conv2d(3→4, k=3) → ReLU → MaxPool(4×4) → FC(144→1)`, INT8 weights
with INT32 accumulators.

| Folder | Contents |
|---|---|
| `rtl/` | MAC datapath + FSM, control core, packet-ingress FIFO, top-level integration |
| `include/` | NetFPGA register descriptions |
| `sw/` | Host tools — load weights/program over PCI, send images over UDP, read result |
| `model/` | Training, INT8 quantization, weight packing, validation |
| `data/` | Weight ROM image and test vectors |
