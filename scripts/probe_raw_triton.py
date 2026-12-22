import torch
print("HAS xpu:", torch.xpu.is_available(), flush=True)
from vllm_fractional_q4.fractional_q4_kernel import fractional_q4_gemm
torch.manual_seed(0)
K, N, gs = 256, 128, 256
x = torch.randn(8, K, dtype=torch.bfloat16, device="xpu")
wp = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="xpu")
sc = torch.randn(N, K // gs, dtype=torch.float16, device="xpu").abs() + 0.5
off = torch.randn(N, K // gs, dtype=torch.float16, device="xpu")
out = fractional_q4_gemm(x, wp, sc, off, gs, None)
torch.xpu.synchronize()
print("RAW TRITON KERNEL OK, out", tuple(out.shape), out.dtype, flush=True)
