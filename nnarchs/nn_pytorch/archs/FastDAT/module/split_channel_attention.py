from torch import nn
from torch.nn import functional
from torch import Tensor
from .fdat import FastChannelAttention

SPLITS = 64

class SplitChannelAttention(nn.Module):
    """FastChannelAttention's maths for TensorRT's FP16: q and k normalized over the
    tokens in FP32 (back in FP16), q @ k^T as SPLITS FP16 products of a share of the
    tokens each, summed in FP32, and the temperature and softmax in FP32."""

    def __init__(self, attention: FastChannelAttention) -> None:
        super().__init__()
        self.nh = attention.nh
        self.stable_norm = attention.stable_norm
        self.temp = attention.temp
        self.qkv, self.proj = attention.qkv, attention.proj

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        # The frame's size is FastChannelAttention's argument too, which reads the tokens.
        del height, width
        batch, tokens, channels = x.shape
        d = channels // self.nh
        qkv = self.qkv(x).view(batch, tokens, 3, self.nh, d).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q: Tensor
        k: Tensor
        if self.stable_norm:
            inv_n = tokens**-0.5
            q = functional.normalize(
                q.transpose(-2, -1).float() * inv_n, dim=-1, eps=1e-4
            )
            k = functional.normalize(
                k.transpose(-2, -1).float() * inv_n, dim=-1, eps=1e-4
            )
        else:
            q = functional.normalize(q.transpose(-2, -1).float(), dim=-1)
            k = functional.normalize(k.transpose(-2, -1).float(), dim=-1)
        # Zero tokens up to a multiple of SPLITS: they add nothing to q @ k^T. Padded
        # even when pad is 0, so that tracing does not freeze the example's size.
        pad = (SPLITS - tokens % SPLITS) % SPLITS
        shape = (batch, self.nh, d, SPLITS, (tokens + pad) // SPLITS)
        q = functional.pad(q.to(x.dtype), (0, pad)).reshape(shape).transpose(2, 3)
        k = functional.pad(k.to(x.dtype), (0, pad)).reshape(shape).transpose(2, 3)
        dots = (q @ k.transpose(-2, -1)).float().sum(2)
        attn = functional.softmax(dots * self.temp.float(), dim=-1).to(x.dtype)
        return self.proj(
            (attn @ v.transpose(-2, -1))
            .permute(0, 3, 1, 2)
            .reshape(batch, tokens, channels)
        )
