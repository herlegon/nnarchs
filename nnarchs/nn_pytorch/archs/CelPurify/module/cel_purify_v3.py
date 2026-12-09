"""CelEngine V8 Native HR Cleaner: Portable Algebraically-Fused CelPurify-T V3-Prod (with V2 compat) + GPU Tile-Only Temporal Burst Extractor.

Hardware-agnostic pure-PyTorch implementation (zero card-specific hypertuning, zero custom Triton dependencies):
  - V3-Prod (default, `weights/celpurify_v3_prod.safetensors`, 3.87M, 14.8 MB):
      Native variable-T (`T = 1, 3, 5, 7, 9`) Zero-Harm 2-Level IRLS Pyramid Pixel-LK Alignment + `3x3` Pixel-Space
      Occlusion Gate + 4-level RMS-Split35 Haar UNet + BT.709 CfL + Feature-Connected Full-Resolution `1x` Stage (`2x _FastNAFBlock(32)`).
  - V2-Prod (legacy backup, `weights/celpurify_v2_prod.safetensors`, 3.83M, 14.6 MB) — auto-detected on load.
  - Tile-Only Temporal Burst Alignment (`extract_aligned_tile_bursts_gpu`):
      Warps ONLY the selected 576x576 tile patches (`+32 px` halo) from up to 9 surrounding raw Blu-ray frames
      (`chosen_hr +- 4`) using GPU 2D FFT + Gauss-Newton subpixel 35mm gate-weave lock composed directly into
      `maps.grid_norm` (ONE single GPU bicubic sample — zero full-frame compute, zero double-resampling blur!).
"""
from __future__ import annotations
from typing import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (
    _FastNAFBlock,
    haar_iwt_2d,
    pad_bottom_right,
)


class _PixelLKTemporalHead(nn.Module):
    """V3 Temporal Head: Zero-Harm 2-Level IRLS Pyramid Pixel-LK Alignment + Post-Warp 3x3 Pixel Occlusion Gate."""

    def __init__(self, hidden: int = 24, max_shift_px: float = 2.5) -> None:
        super().__init__()
        self.max_shift_px = float(max_shift_px)
        self.pair_c1 = nn.Conv2d(37, hidden, 3, padding=1, bias=True)
        self.pair_dw = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=True)
        self.pair_pw = nn.Conv2d(hidden, hidden, 1, bias=True)
        self.logit_head = nn.Conv2d(hidden, 4, 1, bias=True)
        self.register_buffer("center_bias_4d", torch.full((1, 4, 1, 1), 0.25))
        self.register_buffer("kappa_eff_buf", torch.tensor([0.3, 1.0, 1.0, 1.2]).view(1, 4, 1, 1))
        self._grid_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}

    def _base_grid_f32(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        key = (H, W, device)
        g = self._grid_cache.get(key)
        if g is None:
            gy = torch.linspace(-1.0 + 1.0 / H, 1.0 - 1.0 / H, H, device=device, dtype=torch.float32)
            gx = torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, device=device, dtype=torch.float32)
            yy, xx = torch.meshgrid(gy, gx, indexing="ij")
            g = torch.stack([xx, yy], dim=-1).unsqueeze(0)
            self._grid_cache[key] = g
        return g

    @staticmethod
    def _lk_level(
        yc: torch.Tensor,
        yn: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        bg: torch.Tensor,
        n_it: int,
        w_sz: int,
        tau: float,
        max_s: float,
        lam: float = 1.5e-4,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, h, w = yc.shape
        ix = 0.5 * (
            F.pad(yc, (0, 1, 0, 0), mode="replicate")[:, :, :, 1:]
            - F.pad(yc, (1, 0, 0, 0), mode="replicate")[:, :, :, :-1]
        )
        iy = 0.5 * (
            F.pad(yc, (0, 0, 0, 1), mode="replicate")[:, :, 1:, :]
            - F.pad(yc, (0, 0, 1, 0), mode="replicate")[:, :, :-1, :]
        )
        pad = w_sz // 2
        inv_w = 2.0 / float(w)
        inv_h = 2.0 / float(h)
        for it_i in range(n_it):
            g = bg + torch.cat([u * inv_w, v * inv_h], dim=1).permute(0, 2, 3, 1)
            yn_w = F.grid_sample(yn, g, mode="bilinear", padding_mode="border", align_corners=False)
            it = yn_w - yc
            if it_i > 0:
                rw = 1.0 / (1.0 + (it * (1.0 / tau)).pow(2))
                sxx = F.avg_pool2d(rw * ix * ix, w_sz, 1, pad) + lam
                syy = F.avg_pool2d(rw * iy * iy, w_sz, 1, pad) + lam
                sxy = F.avg_pool2d(rw * ix * iy, w_sz, 1, pad)
                sxt = F.avg_pool2d(rw * ix * it, w_sz, 1, pad)
                syt = F.avg_pool2d(rw * iy * it, w_sz, 1, pad)
            else:
                sxx = F.avg_pool2d(ix * ix, w_sz, 1, pad) + lam
                syy = F.avg_pool2d(iy * iy, w_sz, 1, pad) + lam
                sxy = F.avg_pool2d(ix * iy, w_sz, 1, pad)
                sxt = F.avg_pool2d(ix * it, w_sz, 1, pad)
                syt = F.avg_pool2d(iy * it, w_sz, 1, pad)
            det = (sxx * syy - sxy * sxy).clamp(min=1e-8)
            u = (u - (syy * sxt - sxy * syt) / det).clamp(-max_s, max_s)
            v = (v - (sxx * syt - sxy * sxt) / det).clamp(-max_s, max_s)
        return u, v

    @torch.no_grad()
    def _align_neighbors_pixel_lk(self, nbr_rgb: torch.Tensor, center_rgb_exp: torch.Tensor) -> torch.Tensor:
        N, _, H, W = nbr_rgb.shape
        H2, W2 = H // 2, W // 2
        H4, W4 = H // 4, W // 4
        dev = nbr_rgb.device

        nr_f = nbr_rgb.float()
        cr_f = center_rgb_exp.float()
        yc2 = F.avg_pool2d(0.2126 * cr_f[:, 0:1] + 0.7152 * cr_f[:, 1:2] + 0.0722 * cr_f[:, 2:3], 2, 2)
        yn2 = F.avg_pool2d(0.2126 * nr_f[:, 0:1] + 0.7152 * nr_f[:, 1:2] + 0.0722 * nr_f[:, 2:3], 2, 2)
        yc4 = F.avg_pool2d(yc2, 2, 2)
        yn4 = F.avg_pool2d(yn2, 2, 2)

        bg4 = self._base_grid_f32(H4, W4, dev)
        bg2 = self._base_grid_f32(H2, W2, dev)
        bg1 = self._base_grid_f32(H, W, dev)

        z4 = torch.zeros((N, 1, H4, W4), device=dev, dtype=torch.float32)
        u4, v4 = self._lk_level(yc4, yn4, z4, z4, bg4, n_it=2, w_sz=9, tau=0.15, max_s=self.max_shift_px * 0.25)

        u2 = F.interpolate(u4 * 2.0, size=(H2, W2), mode="bilinear", align_corners=False)
        v2 = F.interpolate(v4 * 2.0, size=(H2, W2), mode="bilinear", align_corners=False)
        u2, v2 = self._lk_level(yc2, yn2, u2, v2, bg2, n_it=2, w_sz=15, tau=0.10, max_s=self.max_shift_px * 0.5)

        flow_h2 = F.avg_pool2d(torch.cat([u2 * 2.0, v2 * 2.0], dim=1), 5, 1, 2)
        g2_chk = bg2 + torch.cat(
            [flow_h2[:, 0:1] * (1.0 / float(W2)), flow_h2[:, 1:2] * (1.0 / float(H2))], dim=1
        ).permute(0, 2, 3, 1)
        yn2_w = F.grid_sample(yn2, g2_chk, mode="bilinear", padding_mode="border", align_corners=False)
        e0 = F.avg_pool2d((yn2 - yc2).abs(), 9, 1, 4)
        e1 = F.avg_pool2d((yn2_w - yc2).abs(), 9, 1, 4)
        gain = (e0 - e1) / (e0 + 0.015)
        gate = ((gain - 0.04) / 0.10).clamp(0.0, 1.0)
        flow_h2 = flow_h2 * gate

        flow_full = F.interpolate(flow_h2, scale_factor=2.0, mode="bilinear", align_corners=False)
        grid = bg1 + torch.cat(
            [flow_full[:, 0:1] * (2.0 / float(W)), flow_full[:, 1:2] * (2.0 / float(H))], dim=1
        ).permute(0, 2, 3, 1)
        warped = F.grid_sample(nr_f, grid, mode="bicubic", padding_mode="border", align_corners=False).clamp(0.0, 1.0)
        gate_full = F.interpolate(gate, scale_factor=2.0, mode="bilinear", align_corners=False)
        return nr_f + gate_full * (warped - nr_f)

    def forward(
        self,
        x_burst: torch.Tensor,
        haar_conv: nn.Conv2d,
        single_frame: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, C, H, W = x_burst.shape
        H2, W2 = H // 2, W // 2
        mid = T // 2
        center_rgb = x_burst[:, mid]
        use_cl = self.pair_c1.weight.is_contiguous(memory_format=torch.channels_last)

        cf_in = center_rgb.contiguous(memory_format=torch.channels_last) if use_cl else center_rgb
        cw0 = haar_conv(cf_in)
        if single_frame or T == 1:
            z12 = torch.zeros_like(cw0)
            z4 = torch.zeros((B, 4, H2, W2), device=cw0.device, dtype=cw0.dtype)
            return cw0, cw0, cw0, z12, z4, z4

        n_nbr = T - 1
        nbr_rgb = torch.cat([x_burst[:, :mid], x_burst[:, mid + 1 :]], dim=1).reshape(B * n_nbr, 3, H, W)
        c_rgb_exp = center_rgb.unsqueeze(1).expand(B, n_nbr, 3, H, W).reshape(B * n_nbr, 3, H, W)

        nbr_aligned_f32 = self._align_neighbors_pixel_lk(nbr_rgb, c_rgb_exp)
        nbr_aligned = nbr_aligned_f32.to(x_burst.dtype)

        na_in = nbr_aligned.contiguous(memory_format=torch.channels_last) if use_cl else nbr_aligned
        nf = haar_conv(na_in)
        cf0 = cw0.unsqueeze(1).expand(B, n_nbr, 12, H2, W2).reshape(B * n_nbr, 12, H2, W2)

        pix_diff_signed = F.avg_pool2d(nbr_aligned_f32 - c_rgb_exp.float(), 3, stride=1, padding=1).abs().mean(dim=1, keepdim=True)
        pix_diff_h2 = F.max_pool2d(pix_diff_signed, kernel_size=2, stride=2).to(cw0.dtype)

        diff = nf - cf0
        adiff = diff.abs()
        ll_diff = diff[:, :3] * 0.5
        ll_b3 = F.avg_pool2d(ll_diff, 3, stride=1, padding=1).abs()
        ll_b7 = F.avg_pool2d(ll_diff, 7, stride=1, padding=3).abs()
        ll_b3_abs = F.avg_pool2d(ll_diff.abs(), 3, stride=1, padding=1)
        hf_abs = F.avg_pool2d(adiff[:, 3:].view(B * n_nbr, 3, 3, H2, W2).mean(dim=1), 3, stride=1, padding=1)
        c_hf_mag = cf0[:, 3:].abs().view(B * n_nbr, 3, 3, H2, W2).mean(dim=2)

        feat = torch.cat([diff, adiff, ll_b3, ll_b7, hf_abs, c_hf_mag, pix_diff_h2], dim=1)
        if use_cl:
            feat = feat.contiguous(memory_format=torch.channels_last)
        hp = F.gelu(self.pair_pw(self.pair_dw(F.gelu(self.pair_c1(feat)))))
        nbr_logits = self.logit_head(hp).reshape(B, n_nbr, 4, H2, W2)

        m_signed = ll_b7.mean(dim=1, keepdim=True).view(B, n_nbr, 1, H2, W2)
        m_struct = (ll_b3_abs.mean(dim=1, keepdim=True) + hf_abs.mean(dim=1, keepdim=True)).view(B, n_nbr, 1, H2, W2)
        m_pix = pix_diff_h2.view(B, n_nbr, 1, H2, W2)
        nbr_logits = (
            nbr_logits
            - 50.0 * F.relu(m_signed - 0.030)
            - 50.0 * F.relu(m_struct - 0.085)
            - 40.0 * F.relu(m_pix - 0.055)
        )

        c_logit = self.center_bias_4d.to(nbr_logits.dtype).unsqueeze(1).expand(B, 1, 4, H2, W2)
        all_logits = torch.cat([nbr_logits[:, :mid], c_logit, nbr_logits[:, mid:]], dim=1)
        weights = torch.softmax(all_logits.float(), dim=1).to(cw0.dtype)

        nf_v = nf.view(B, n_nbr, 12, H2, W2)
        burst_aligned = torch.cat([nf_v[:, :mid], cw0.unsqueeze(1), nf_v[:, mid:]], dim=1)
        w12 = weights.repeat_interleave(3, dim=2)
        base_w = (w12 * burst_aligned).sum(dim=1)
        var_w_f = (w12.float() * (burst_aligned.float() - base_w.float().unsqueeze(1)).pow(2)).sum(dim=1)
        v_w = torch.sqrt(var_w_f + 1e-6).to(cw0.dtype)
        c_w = (1.0 - weights[:, mid]).clamp(0.0, 1.0)

        n_eff = (1.0 / (weights.float().pow(2).sum(dim=1) + 1e-5)).clamp(1.0, float(T))
        noise_pow = var_w_f.view(B, 4, 3, H2, W2).mean(dim=2)
        bw_f = base_w.float()
        ll_mean_f = F.avg_pool2d(bw_f[:, :3], 3, stride=1, padding=1)
        sig_ll = F.avg_pool2d((bw_f[:, :3] - ll_mean_f).pow(2).mean(dim=1, keepdim=True), 3, stride=1, padding=1)
        sig_hf = F.avg_pool2d(bw_f[:, 3:].pow(2), 3, stride=1, padding=1).view(B, 3, 3, H2, W2).mean(dim=2)
        sig_pow = torch.cat([sig_ll, sig_hf], dim=1)
        gamma_w = (F.relu(sig_pow - self.kappa_eff_buf.float() * (noise_pow / n_eff)) / (sig_pow + 1e-5)).clamp(0.0, 1.0).to(cw0.dtype)

        ll_loc = F.avg_pool2d(base_w[:, :3], 3, stride=1, padding=1)
        w_ll = ll_loc + gamma_w[:, 0:1] * (base_w[:, :3] - ll_loc)
        w_hf = base_w[:, 3:] * gamma_w[:, 1:].repeat_interleave(3, dim=1)
        wiener_w = torch.cat([w_ll, w_hf], dim=1)
        return cw0, base_w, wiener_w, v_w, c_w, gamma_w





class CelPurifyV3(nn.Module):
    """Portable Algebraically-Fused CelPurify-T V3-Prod (Zero-Harm Pixel-LK + Feature-Connected Full-Res Stage)."""

    def __init__(
        self,
        dim: int = 48,
        enc_blocks: Sequence[int] = (2, 3),
        enc3_blocks: int = 2,
        mid_blocks: int = 3,
        dec3_blocks: int = 2,
        dec_blocks: Sequence[int] = (3, 2),
        c4: int = 256,
        temp_hidden: int = 24,
        film_dim: int = 32,
        cond_hidden: int = 64,
        fr_dim: int = 32,
        fr_blocks: int = 2,
        res_bound: float = 0.25,
        res_bound_fr: float = 0.15,
        max_shift_px: float = 2.5,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.c4 = int(c4)
        self.fr_dim = int(fr_dim)
        self.res_bound = float(res_bound)
        self.res_bound_fr = float(res_bound_fr)

        self.haar_dwt_conv = nn.Conv2d(3, 12, kernel_size=2, stride=2, bias=False)
        self.temp_head = _PixelLKTemporalHead(hidden=temp_hidden, max_shift_px=max_shift_px)

        stem_in = 56
        self.stem = nn.Conv2d(stem_in, dim, 3, padding=1, bias=True)
        self.cond_l1 = nn.Linear(stem_in * 2 + 5, cond_hidden)
        self.cond_l2 = nn.Linear(cond_hidden, film_dim)

        self.film_splits = (
            [dim] * enc_blocks[0]
            + [dim * 2] * enc_blocks[1]
            + [dim * 4] * enc3_blocks
            + [c4] * mid_blocks
            + [dim * 4] * dec3_blocks
            + [dim * 2] * dec_blocks[0]
            + [dim] * dec_blocks[1]
            + [fr_dim] * fr_blocks
        )
        self.all_film = nn.Linear(film_dim, sum(c * 2 for c in self.film_splits), bias=True)

        self.enc1 = nn.ModuleList([_FastNAFBlock(dim) for _ in range(enc_blocks[0])])
        self.down1 = nn.Conv2d(dim, dim * 2, kernel_size=2, stride=2, bias=True)
        self.enc2 = nn.ModuleList([_FastNAFBlock(dim * 2) for _ in range(enc_blocks[1])])
        self.down2 = nn.Conv2d(dim * 2, dim * 4, kernel_size=2, stride=2, bias=True)
        self.enc3 = nn.ModuleList([_FastNAFBlock(dim * 4) for _ in range(enc3_blocks)])
        self.down3 = nn.Conv2d(dim * 4, c4, kernel_size=2, stride=2, bias=True)
        self.mid = nn.ModuleList([_FastNAFBlock(c4) for _ in range(mid_blocks)])

        self.up3_proj = nn.Conv2d(c4, dim * 16, 1, bias=True)
        self.skip3_proj = nn.Conv2d(dim * 4, dim * 4, 1, bias=True)
        self.dec3 = nn.ModuleList([_FastNAFBlock(dim * 4) for _ in range(dec3_blocks)])

        self.up2_proj = nn.Conv2d(dim * 4, dim * 8, 1, bias=True)
        self.skip2_proj = nn.Conv2d(dim * 2, dim * 2, 1, bias=True)
        self.dec2 = nn.ModuleList([_FastNAFBlock(dim * 2) for _ in range(dec_blocks[0])])

        self.up1_proj = nn.Conv2d(dim * 2, dim * 4, 1, bias=True)
        self.skip1_proj = nn.Conv2d(dim, dim, 1, bias=True)
        self.dec1 = nn.ModuleList([_FastNAFBlock(dim) for _ in range(dec_blocks[1])])

        self.tail_eps = 1e-6
        self.tail_w = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.tail_b = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.y_head = nn.Conv2d(dim, 8, 3, padding=1, bias=True)

        self.cfl_c1 = nn.Conv2d(dim + 12, dim, 3, padding=1, bias=True)
        self.cfl_dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=True)
        self.cfl_pw = nn.Conv2d(dim, dim, 1, bias=True)
        self.c_head = nn.Conv2d(dim, 12, 3, padding=1, bias=True)

        self.up0_proj = nn.Conv2d(dim, fr_dim * 4, 1, bias=True)
        self.fr_in = nn.Conv2d(fr_dim + 11, fr_dim, 3, padding=1, bias=True)
        self.fr_stage = nn.ModuleList([_FastNAFBlock(fr_dim) for _ in range(fr_blocks)])
        self.fr_tail_w = nn.Parameter(torch.ones(1, fr_dim, 1, 1))
        self.fr_tail_b = nn.Parameter(torch.zeros(1, fr_dim, 1, 1))
        self.fr_head = nn.Conv2d(fr_dim, 4, 3, padding=1, bias=True)

    def to_channels_last(self) -> "CelPurifyV3":
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last)
        return self

    def forward(self, x: torch.Tensor, single_frame: bool = False) -> torch.Tensor:
        H0, W0 = x.shape[-2], x.shape[-1]
        ph, pw = (-H0) % 16, (-W0) % 16
        if ph or pw:  # size not a multiple of 16: pad, run, crop back (multiples of 16 take the unchanged path)
            return self.forward(pad_bottom_right(x, ph, pw), single_frame=single_frame)[..., :H0, :W0]
        use_cl = self.stem.weight.is_contiguous(memory_format=torch.channels_last)
        if x.ndim == 4:
            B, C, H, W = x.shape
            center_rgb = x
            x_flat = x.contiguous(memory_format=torch.channels_last) if use_cl else x
            center_w = self.haar_dwt_conv(x_flat)
            base_w = center_w
            H2, W2 = center_w.shape[-2:]
            z12 = torch.zeros_like(center_w)
            z4 = torch.zeros((B, 4, H2, W2), device=x.device, dtype=x.dtype)
            v_w = z12
            stem_in = torch.cat([base_w, z12, z12, z12, z4, z4], dim=1)
            is_burst_val = 0.0
        else:
            B, T, C, H, W = x.shape
            mid = T // 2
            center_rgb = x[:, mid]
            center_w, base_w, wiener_w, v_w, c_w, gamma_w = self.temp_head(
                x, self.haar_dwt_conv, single_frame=single_frame
            )
            stem_in = torch.cat([base_w, wiener_w - base_w, center_w - base_w, v_w, c_w, gamma_w], dim=1)
            is_burst_val = 0.0 if (single_frame or T == 1) else 1.0

        H2, W2 = base_w.shape[-2:]
        bw_p = base_w.float().reshape(B, 4, 3, H2, W2)
        r_p, g_p, b_p = bw_p[:, :, 0], bw_p[:, :, 1], bw_p[:, :, 2]
        y_p = 0.2126 * r_p + 0.7152 * g_p + 0.0722 * b_p
        cb_p = -0.1145721 * r_p - 0.3854279 * g_p + 0.5 * b_p
        cr_p = 0.5 * r_p - 0.4541529 * g_p - 0.0458471 * b_p

        mu = stem_in.mean(dim=(-2, -1))
        ab = stem_in.abs().mean(dim=(-2, -1))
        bf = torch.full((B, 1), is_burst_val, device=stem_in.device, dtype=stem_in.dtype)

        yll = y_p[:, 0]
        dv = (yll[:, 1:, :] - yll[:, :-1, :]).abs()
        dh = (yll[:, :, 1:] - yll[:, :, :-1]).abs()
        hv4 = (dv.shape[1] // 4) * 4
        wv4 = (dh.shape[2] // 4) * 4
        dv_ph = dv[:, :hv4, :].view(B, hv4 // 4, 4, W2).mean(dim=(1, 3))
        dh_ph = dh[:, :, :wv4].view(B, H2, wv4 // 4, 4).mean(dim=(1, 2))
        blk_v = (dv_ph.amax(dim=1) / (dv_ph.mean(dim=1) + 1e-4) - 1.0).clamp(0.0, 2.0)
        blk_h = (dh_ph.amax(dim=1) / (dh_ph.mean(dim=1) + 1e-4) - 1.0).clamp(0.0, 2.0)
        y_hf = y_p[:, 1:].abs().mean(dim=(1, 2, 3))
        c_hf = (cb_p[:, 1:].abs().mean(dim=(1, 2, 3)) + cr_p[:, 1:].abs().mean(dim=(1, 2, 3))) * 0.5
        c420 = torch.log1p((c_hf / (y_hf + 1e-4)).clamp(0.0, 2.0) * 100.0) * 0.35
        hh_hv = (
            y_p[:, 3].abs().mean(dim=(-2, -1))
            / (0.5 * (y_p[:, 1].abs().mean(dim=(-2, -1)) + y_p[:, 2].abs().mean(dim=(-2, -1))) + 1e-4)
        ).clamp(0.0, 2.0)
        probe = torch.stack([blk_v, blk_h, c420, hh_hv], dim=1).to(stem_in.dtype)

        cond = F.gelu(self.cond_l2(F.gelu(self.cond_l1(torch.cat([mu, ab, bf, probe], dim=1)))))
        film_all = self.all_film(cond)
        split_sizes = [c for c in self.film_splits for _ in range(2)]
        film_chunks = film_all.split(split_sizes, dim=1)

        if use_cl:
            stem_in = stem_in.contiguous(memory_format=torch.channels_last)

        idx = 0
        e1 = self.stem(stem_in)
        for blk in self.enc1:
            e1 = blk(e1, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        e2 = self.down1(e1)
        for blk in self.enc2:
            e2 = blk(e2, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        e3 = self.down2(e2)
        for blk in self.enc3:
            e3 = blk(e3, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        m = self.down3(e3)
        for blk in self.mid:
            m = blk(m, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        d3 = F.pixel_shuffle(self.up3_proj(m), 2) + self.skip3_proj(e3)
        for blk in self.dec3:
            d3 = blk(d3, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        d2 = F.pixel_shuffle(self.up2_proj(d3), 2) + self.skip2_proj(e2)
        for blk in self.dec2:
            d2 = blk(d2, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        d1 = F.pixel_shuffle(self.up1_proj(d2), 2) + self.skip1_proj(e1)
        for blk in self.dec1:
            d1 = blk(d1, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2

        rms_t = torch.rsqrt(d1.float().pow(2).mean(dim=1, keepdim=True) + self.tail_eps).to(d1.dtype)
        h = d1 * rms_t * self.tail_w + self.tail_b

        by = y_p.to(h.dtype)
        bcb = cb_p.to(h.dtype)
        bcr = cr_p.to(h.dtype)

        yh = self.y_head(h)
        gy = torch.sigmoid(yh[:, 4:])
        out_y = by + self.res_bound * torch.tanh(yh[:, :4]) * gy

        cfl_in = torch.cat([h, out_y, bcb, bcr], dim=1)
        if use_cl:
            cfl_in = cfl_in.contiguous(memory_format=torch.channels_last)
        hc = F.gelu(self.cfl_pw(self.cfl_dw(F.gelu(self.cfl_c1(cfl_in)))))
        ch = self.c_head(hc)
        gc = torch.sigmoid(ch[:, 8:])
        out_cb = bcb + self.res_bound * torch.tanh(ch[:, :4]) * gc
        out_cr = bcr + self.res_bound * torch.tanh(ch[:, 4:8]) * gc

        out_r = out_y + 1.5748 * out_cr
        out_g = out_y - 0.1873243 * out_cb - 0.4681243 * out_cr
        out_b = out_y + 1.8556 * out_cb
        out_w = torch.stack([out_r, out_g, out_b], dim=2).reshape(B, 12, H2, W2)
        out_rgb = haar_iwt_2d(out_w)
        base_rgb = haar_iwt_2d(base_w) if is_burst_val > 0.5 else center_rgb

        h_full = F.pixel_shuffle(self.up0_proj(h), 2)
        clean_gate_2x = 0.5 * (gy.mean(dim=1, keepdim=True) + gc.mean(dim=1, keepdim=True))
        cg_full = F.interpolate(clean_gate_2x, scale_factor=2.0, mode="bilinear", align_corners=False)
        v_full = F.interpolate(v_w.mean(dim=1, keepdim=True), scale_factor=2.0, mode="bilinear", align_corners=False)

        fr_in = torch.cat([h_full, out_rgb, center_rgb - out_rgb, base_rgb - out_rgb, cg_full, v_full], dim=1)
        if use_cl:
            fr_in = fr_in.contiguous(memory_format=torch.channels_last)
        fr = self.fr_in(fr_in)
        for blk in self.fr_stage:
            fr = blk(fr, film_chunks[idx][:, :, None, None], film_chunks[idx + 1][:, :, None, None])
            idx += 2
        rms_fr = torch.rsqrt(fr.float().pow(2).mean(dim=1, keepdim=True) + self.tail_eps).to(fr.dtype)
        fr = fr * rms_fr * self.fr_tail_w + self.fr_tail_b
        frh = self.fr_head(fr)
        return out_rgb + self.res_bound_fr * torch.tanh(frh[:, :3]) * torch.sigmoid(frh[:, 3:4])
