from __future__ import annotations
from typing import TYPE_CHECKING
from pprint import pprint
from nnarchs.architecture import (
    Module,
    NnPytorchArchitecture,
    OnnxConv,
    SizeConstraint,
    TensorRTConv,
)
from nnarchs.model import PyTorchModel
from ...torch_types import StateDict
from ..helpers import get_nsequences
import torch
import torch.nn.functional as F


def parse(model: PyTorchModel) -> None:
    in_nc: int
    state_dict: StateDict = model.state_dict
    scale: int = 1
    in_nc = out_nc = 3

    dim = int(state_dict["stem.weight"].shape[0])
    enc_blocks = (
        get_nsequences(state_dict, "enc1"),
        get_nsequences(state_dict, "enc2")
    )
    enc3_blocks = get_nsequences(state_dict, "enc3")
    mid_blocks = get_nsequences(state_dict, "mid")
    dec_blocks = (
        get_nsequences(state_dict, "dec2"),
        get_nsequences(state_dict, "dec1")
    )
    dec3_blocks = get_nsequences(state_dict, "dec3")
    c4 = int(state_dict["down3.weight"].shape[0])
    temp_hidden = int(state_dict["temp_head.pair_c1.weight"].shape[0])
    film_dim = int(state_dict["cond_l2.weight"].shape[0])
    cond_hidden = int(state_dict["cond_l1.weight"].shape[0])
    fr_dim = int(state_dict["fr_in.weight"].shape[0])

    version: int
    if "up0_proj.weight" in state_dict:
        version = 3
    else:
        version = 2

    model.update(
        scale=scale,
        in_nc=in_nc,
        out_nc=out_nc,

        num_in_ch=in_nc,
        num_out_ch=out_nc,

        version=version,
        dim=dim,
        enc_blocks=enc_blocks,
        enc3_blocks=enc3_blocks,
        mid_blocks=mid_blocks,
        dec_blocks=dec_blocks,
        dec3_blocks=dec3_blocks,
        c4=c4,
        temp_hidden=temp_hidden,
        film_dim=film_dim,
        cond_hidden=cond_hidden,
        fr_dim=fr_dim,
        res_bound=0.25,
    )

    if version == 3:
        model.update(
            fr_blocks=get_nsequences(state_dict, "fr_stage"),
            res_bound_fr=0.15,
            max_shift_px=2.5,
        )



def _fold_raw_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}

    from .module.common import make_haar_dwt_w3
    out["haar_dwt_conv.weight"] = make_haar_dwt_w3()

    out["temp_head.pair_c1.weight"] = raw_sd["temp_head.pair_net.0.weight"].detach().float().clone()
    out["temp_head.pair_c1.bias"] = raw_sd["temp_head.pair_net.0.bias"].detach().float().clone()
    out["temp_head.pair_dw.weight"] = raw_sd["temp_head.pair_net.2.weight"].detach().float().clone()
    out["temp_head.pair_dw.bias"] = raw_sd["temp_head.pair_net.2.bias"].detach().float().clone()
    out["temp_head.pair_pw.weight"] = raw_sd["temp_head.pair_net.3.weight"].detach().float().clone()
    out["temp_head.pair_pw.bias"] = raw_sd["temp_head.pair_net.3.bias"].detach().float().clone()
    out["temp_head.lk_head.weight"] = torch.cat(
        [raw_sd["temp_head.logit_head.weight"], raw_sd["temp_head.kpn_head.weight"]], dim=0
    ).detach().float().clone()
    out["temp_head.lk_head.bias"] = torch.cat(
        [raw_sd["temp_head.logit_head.bias"], raw_sd["temp_head.kpn_head.bias"]], dim=0
    ).detach().float().clone()
    out["temp_head.center_bias_4d"] = raw_sd["temp_head.center_bias"].detach().float().reshape(1, 4, 1, 1).clone()
    out["temp_head.kappa_eff"] = F.softplus(raw_sd["temp_head.wiener_kappa"].detach().float()).clone()

    out["stem.weight"] = raw_sd["stem.weight"].detach().float().clone()
    out["stem.bias"] = raw_sd["stem.bias"].detach().float().clone()
    out["cond_l1.weight"] = raw_sd["cond_net.0.weight"].detach().float().clone()
    out["cond_l1.bias"] = raw_sd["cond_net.0.bias"].detach().float().clone()
    out["cond_l2.weight"] = raw_sd["cond_net.2.weight"].detach().float().clone()
    out["cond_l2.bias"] = raw_sd["cond_net.2.bias"].detach().float().clone()

    film_ws, film_bs = [], []
    for st in ("enc1", "enc2", "enc3", "mid", "dec3", "dec2", "dec1"):
        for i in sorted({int(k.split(".")[1]) for k in raw_sd if k.startswith(f"{st}.")}):
            p = f"{st}.{i}."
            c = raw_sd[p + "pw2.weight"].shape[0]
            w1 = raw_sd[p + "norm1.weight"].detach().double().view(c)
            b1 = raw_sd[p + "norm1.bias"].detach().double().view(c)
            W_s, W_b = raw_sd[p + "film.weight"].detach().double().chunk(2, dim=0)
            b_s, b_b = raw_sd[p + "film.bias"].detach().double().chunk(2, dim=0)
            film_ws.extend([w1[:, None] * W_s, b1[:, None] * W_s + W_b])
            film_bs.extend([w1 * (1.0 + b_s), b1 * (1.0 + b_s) + b_b])

            for k_copy in ("pw1", "dw3", "dw5", "ffn1"):
                out[p + f"{k_copy}.weight"] = raw_sd[p + f"{k_copy}.weight"].detach().float().clone()
                out[p + f"{k_copy}.bias"] = raw_sd[p + f"{k_copy}.bias"].detach().float().clone()
            out[p + "sca_conv.weight"] = raw_sd[p + "sca.1.weight"].detach().float().clone()
            out[p + "sca_conv.bias"] = raw_sd[p + "sca.1.bias"].detach().float().clone()

            beta = raw_sd[p + "beta"].detach().double().view(c)
            out[p + "pw2.weight"] = (raw_sd[p + "pw2.weight"].detach().double() * beta.view(c, 1, 1, 1)).float()
            out[p + "pw2.bias"] = (raw_sd[p + "pw2.bias"].detach().double() * beta).float()
            out[p + "n2_w"] = raw_sd[p + "norm2.weight"].detach().float().clone()
            out[p + "n2_b"] = raw_sd[p + "norm2.bias"].detach().float().clone()
            gamma = raw_sd[p + "gamma"].detach().double().view(c)
            out[p + "ffn2.weight"] = (raw_sd[p + "ffn2.weight"].detach().double() * gamma.view(c, 1, 1, 1)).float()
            out[p + "ffn2.bias"] = (raw_sd[p + "ffn2.bias"].detach().double() * gamma).float()

    out["all_film.weight"] = torch.cat(film_ws, dim=0).float()
    out["all_film.bias"] = torch.cat(film_bs, dim=0).float()

    for d in ("down1", "down2", "down3"):
        W = raw_sd[f"{d}.proj.weight"].detach().double()[:, :, 0, 0]
        c_out, c4 = W.shape
        c_in = c4 // 4
        w_ll, w_lh, w_hl, w_hh = W.split(c_in, dim=1)
        K = torch.empty(c_out, c_in, 2, 2, dtype=torch.float64)
        K[:, :, 0, 0] = 0.5 * (w_ll + w_lh + w_hl + w_hh)
        K[:, :, 0, 1] = 0.5 * (w_ll - w_lh + w_hl - w_hh)
        K[:, :, 1, 0] = 0.5 * (w_ll + w_lh - w_hl - w_hh)
        K[:, :, 1, 1] = 0.5 * (w_ll - w_lh - w_hl + w_hh)
        out[f"{d}.weight"] = K.float()
        out[f"{d}.bias"] = raw_sd[f"{d}.proj.bias"].detach().float().clone()

    for lv in ("3", "2", "1"):
        U = raw_sd[f"up{lv}.proj.weight"].detach().double()[:, :, 0, 0]
        bu = raw_sd[f"up{lv}.proj.bias"].detach().double()
        Fw = raw_sd[f"fuse{lv}.weight"].detach().double()[:, :, 0, 0]
        bf = raw_sd[f"fuse{lv}.bias"].detach().double()
        c_out, c_in = Fw.shape[0], U.shape[1]
        u_ll, u_lh, u_hl, u_hh = U.split(c_out, dim=0)
        bu_ll, bu_lh, bu_hl, bu_hh = bu.split(c_out, dim=0)
        p00 = 0.5 * (u_ll + u_lh + u_hl + u_hh)
        p01 = 0.5 * (u_ll - u_lh + u_hl - u_hh)
        p10 = 0.5 * (u_ll + u_lh - u_hl - u_hh)
        p11 = 0.5 * (u_ll - u_lh - u_hl + u_hh)
        bp00 = 0.5 * (bu_ll + bu_lh + bu_hl + bu_hh)
        bp01 = 0.5 * (bu_ll - bu_lh + bu_hl - bu_hh)
        bp10 = 0.5 * (bu_ll + bu_lh - bu_hl - bu_hh)
        bp11 = 0.5 * (bu_ll - bu_lh - bu_hl + bu_hh)
        w_up, w_skip = Fw.split(c_out, dim=1)
        out[f"up{lv}_proj.weight"] = torch.stack([w_up @ p00, w_up @ p01, w_up @ p10, w_up @ p11], dim=1).reshape(4 * c_out, c_in, 1, 1).float()
        out[f"up{lv}_proj.bias"] = torch.stack([w_up @ bp00, w_up @ bp01, w_up @ bp10, w_up @ bp11], dim=1).reshape(4 * c_out).float()
        out[f"skip{lv}_proj.weight"] = w_skip.reshape(c_out, c_out, 1, 1).float()
        out[f"skip{lv}_proj.bias"] = bf.float()

    out["tail_w"] = raw_sd["tail_norm.weight"].detach().float().clone()
    out["tail_b"] = raw_sd["tail_norm.bias"].detach().float().clone()
    out["y_head.weight"] = torch.cat([raw_sd["y_delta.weight"], raw_sd["y_gate.weight"]], dim=0).detach().float().clone()
    out["y_head.bias"] = torch.cat([raw_sd["y_delta.bias"], raw_sd["y_gate.bias"]], dim=0).detach().float().clone()
    out["cfl_c1.weight"] = raw_sd["cfl_fuse.0.weight"].detach().float().clone()
    out["cfl_c1.bias"] = raw_sd["cfl_fuse.0.bias"].detach().float().clone()
    out["cfl_dw.weight"] = raw_sd["cfl_fuse.2.weight"].detach().float().clone()
    out["cfl_dw.bias"] = raw_sd["cfl_fuse.2.bias"].detach().float().clone()
    out["cfl_pw.weight"] = raw_sd["cfl_fuse.3.weight"].detach().float().clone()
    out["cfl_pw.bias"] = raw_sd["cfl_fuse.3.bias"].detach().float().clone()
    out["c_head.weight"] = torch.cat([raw_sd["c_delta.weight"], raw_sd["c_gate.weight"]], dim=0).detach().float().clone()
    out["c_head.bias"] = torch.cat([raw_sd["c_delta.bias"], raw_sd["c_gate.bias"]], dim=0).detach().float().clone()
    out["fr_in.weight"] = raw_sd["fr_in.weight"].detach().float().clone()
    out["fr_in.bias"] = raw_sd["fr_in.bias"].detach().float().clone()
    out["fr_dw.weight"] = raw_sd["fr_dw.weight"].detach().float().clone()
    out["fr_dw.bias"] = raw_sd["fr_dw.bias"].detach().float().clone()
    out["fr_pw.weight"] = raw_sd["fr_pw.weight"].detach().float().clone()
    out["fr_pw.bias"] = raw_sd["fr_pw.bias"].detach().float().clone()
    out["fr_head.weight"] = torch.cat([raw_sd["fr_out.weight"], raw_sd["fr_gate.weight"]], dim=0).detach().float().clone()
    out["fr_head.bias"] = torch.cat([raw_sd["fr_out.bias"], raw_sd["fr_gate.bias"]], dim=0).detach().float().clone()
    return out



def _load_state(model: PyTorchModel) -> None:
    from torch import nn
    module: nn.Module = model.module

    state_dict = model.state_dict
    if "all_film.weight" not in state_dict:
        state_dict = _fold_raw_state_dict(state_dict)

    module.load_state_dict(state_dict, strict=False)



MODEL_ARCHITECTURES: tuple[NnPytorchArchitecture] = (
    NnPytorchArchitecture(
        name="CelPurify (v2)",
        detection_keys=(
            "stem.weight",
            "down3.weight",
            "temp_head.pair_c1.weight",
            "cond_l2.weight",
            "cond_l1.weight",
            "fr_in.weight",
            "fr_dw.weight",
        ),
        module=Module(file="cel_purify_v2", class_name="CelPurifyV2"),
        parse=parse,
        load_state=_load_state,
        dtypes=('fp32', 'fp16'),
        size_constraint=SizeConstraint(min=(16, 16)),
        to_onnx = OnnxConv(
            dtypes=set(['fp32', 'fp16']),
            shape_strategy_types=set(['static']),
        ),
        to_tensorrt=TensorRTConv(
            dtypes=set(['fp32', 'fp16']),
        ),
    ),
    NnPytorchArchitecture(
        name="CelPurify (v3)",
        detection_keys=(
            "stem.weight",
            "down3.weight",
            "temp_head.pair_c1.weight",
            "cond_l2.weight",
            "cond_l1.weight",
            "fr_in.weight",
            "up0_proj.weight",
        ),
        module=Module(file="cel_purify_v3", class_name="CelPurifyV3"),
        parse=parse,
        load_state=_load_state,
        dtypes=('fp32', 'fp16'),
        size_constraint=SizeConstraint(min=(16, 16)),
        to_onnx = OnnxConv(
            dtypes=set(['fp32', 'fp16']),
            shape_strategy_types=set(['static']),
        ),
        to_tensorrt=TensorRTConv(
            dtypes=set(['fp32', 'fp16']),
        ),
    ),
)


