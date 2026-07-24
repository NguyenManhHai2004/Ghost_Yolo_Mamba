# mamba.py — Fig.4 faithful
from typing import Tuple, Optional
import torch
import torch.nn as nn

__all__ = ["MAMBA"]

def _to_seq(x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
    b, c, h, w = x.shape
    return x.view(b, c, h * w), h, w

def _from_seq(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    b, c, l = x.shape
    return x.view(b, c, h, w)

class DWConv1d(nn.Conv1d):
    def __init__(self, c: int, k: int = 3, dilation: int = 1):
        p = (k - 1) // 2 * dilation
        super().__init__(c, c, k, 1, p, dilation, groups=c, bias=True)

class MAMBA(nn.Module):
    """
    Fig.4 MAMBA:
      Linear
        ├─ Left:  SSM → σ → Conv1D → Linear
        └─ Right:      σ → Conv1D → Linear
      (Left + Right) + residual
    YAML:
      - [-1, 1, MAMBA, []]        # keep channels
      - [-1, 1, MAMBA, [512]]     # force output channels
    """
    def __init__(self,
                 c1: int,                      # bắt buộc
                 c2: Optional[int] = None,
                 k1: int = 3,
                 k2: int = 5,
                 ssm_dilation: int = 1,
                 expand: float = 1.0,
                 ln_eps: float = 1e-5):
        super().__init__()
        self.c2 = None if c2 is None else int(c2)
        self.k1 = int(k1); self.k2 = int(k2)
        self.ssm_dilation = int(ssm_dilation)
        self.expand = float(expand); self.ln_eps = float(ln_eps)
        self._build(int(c1)) 

    def _build(self, c1: int):
        c_out = c1 if self.c2 is None else self.c2
        hidden = max(1, int(round(c_out * self.expand)))

        # Linear (1x1) in/out
        self.proj_in  = nn.Conv2d(c1, hidden, 1, bias=True)
        self.proj_out = nn.Conv2d(hidden, c_out, 1, bias=True)

        # Shared norm before branching
        self.ln = nn.LayerNorm(hidden, eps=self.ln_eps)

        # Left branch: SSM -> gate -> Conv1D
        self.ssm   = DWConv1d(hidden, k=self.k2, dilation=self.ssm_dilation)
        self.g_left = nn.Conv1d(hidden, hidden, 1, bias=True)
        self.conv_left = DWConv1d(hidden, k=self.k1, dilation=1)

        # Right branch: gate -> Conv1D (uses the copied stream “c”)
        self.g_right = nn.Conv1d(hidden, hidden, 1, bias=True)
        self.conv_right = DWConv1d(hidden, k=self.k1, dilation=1)

        # Residual alignment if needed
        self.use_skip = (c1 != c_out)
        if self.use_skip:
            self.skip = nn.Conv2d(c1, c_out, 1, bias=True)

        # Near-identity init on output projection
        nn.init.zeros_(self.proj_out.weight)
        if self.proj_out.bias is not None:
            nn.init.zeros_(self.proj_out.bias)

        self._built = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._built:
            self._build(x.shape[1])

        idt = x
        x = self.proj_in(x)                # Linear in
        xs, h, w = _to_seq(x)              # B,C,L
        xl = self.ln(xs.transpose(1, 2)).transpose(1, 2)  # LN over channels

        # Left branch: SSM → σ → Conv1D
        yL = self.ssm(xl)
        yL = yL * torch.sigmoid(self.g_left(xl))
        yL = self.conv_left(yL)

        # Right branch: σ → Conv1D (copy path)
        yR = xl * torch.sigmoid(self.g_right(xl))
        yR = self.conv_right(yR)

        # Merge branches (sum), back to 2D, Linear out
        y = yL + yR
        y = _from_seq(y, h, w)
        y = self.proj_out(y)

        # Residual add
        if self.use_skip:
            idt = self.skip(idt)
        return y + idt
