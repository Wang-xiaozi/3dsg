"""VolPRISM network definition. See README.md for scope and source preparation notes."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from timm.layers import DropPath

from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.blocks.unetr_block import UnetrBasicBlock, UnetrUpBlock
from typing import Tuple, Union


# ============================================================
# 0. 基础件
# ============================================================

class LayerNorm(nn.Module):
    """支持 channels_last (N,D,H,W,C) 或 channels_first (N,C,D,H,W)。"""
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        # channels_first: 对 C 归一化
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[None, :, None, None, None] * x + self.bias[None, :, None, None, None]
        return x


class UXBlock(nn.Module):
    """ConvNeXt-like 3D block（UXNet 原版）。"""
    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv3d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_last")
        self.pwconv1 = nn.Conv3d(dim, 4 * dim, kernel_size=1, groups=dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv3d(4 * dim, dim, kernel_size=1, groups=dim)
        self.gamma = nn.Parameter(
            layer_scale_init_value * torch.ones((dim)), requires_grad=True
        ) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        identity = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 4, 1).contiguous()
        x = self.norm(x)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = x.permute(0, 2, 3, 4, 1).contiguous()
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        x = identity + self.drop_path(x)
        return x


class UXNetEncoder(nn.Module):
    """UXNet encoder，输出多尺度特征 outs[0..3]。"""
    def __init__(
        self,
        in_chans=1,
        depths=(2, 2, 2, 2),
        dims=(48, 96, 192, 384),
        drop_path_rate=0.0,
        layer_scale_init_value=1e-6,
        out_indices=(0, 1, 2, 3),
    ):
        super().__init__()
        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(
            nn.Conv3d(in_chans, dims[0], kernel_size=7, stride=2, padding=3),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
        )
        self.downsample_layers.append(stem)

        for i in range(3):
            self.downsample_layers.append(nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv3d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            ))

        self.stages = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage = nn.Sequential(*[
                UXBlock(dim=dims[i], drop_path=dp_rates[cur + j],
                         layer_scale_init_value=layer_scale_init_value)
                for j in range(depths[i])
            ])
            self.stages.append(stage)
            cur += depths[i]

        self.out_indices = set(out_indices)
        norm_layer = partial(LayerNorm, eps=1e-6, data_format="channels_first")
        for i_layer in range(4):
            self.add_module(f"norm{i_layer}", norm_layer(dims[i_layer]))

    def forward_features(self, x):
        outs = []
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            if i in self.out_indices:
                outs.append(getattr(self, f"norm{i}")(x))
        return tuple(outs)

    def forward(self, x):
        return self.forward_features(x)


# ============================================================
# A. Radial Spectral Band Filtering (RSBF)  ——  真正的频带分解 + 跨通道复数混合
# ============================================================

def _build_radial_band_masks(d, h, w, num_bands, device, dtype):
    """
    构造径向频率分带掩码（用于 rfftn 后的频谱，最后一维 = w//2+1）。

    返回 list[num_bands]，每个形状 (D, H, Wf)，{0,1} 掩码，
    覆盖整个频谱且互不重叠（最后一带含右边界）。
    低频→band0，高频→band(num_bands-1)。
    """
    Wf = w // 2 + 1
    fd = torch.fft.fftfreq(d, device=device).to(dtype)            # (D,) in [-0.5, 0.5)
    fh = torch.fft.fftfreq(h, device=device).to(dtype)            # (H,)
    fw = torch.fft.fftfreq(w, device=device).to(dtype)[:Wf]       # (Wf,) 非负
    r = torch.sqrt(
        fd.view(d, 1, 1) ** 2 + fh.view(1, h, 1) ** 2 + fw.view(1, 1, Wf) ** 2
    )                                                              # (D, H, Wf)
    rmax = r.max().clamp_min(1e-6)
    rn = r / rmax                                                  # 归一化到 [0, 1]
    edges = torch.linspace(0.0, 1.0, num_bands + 1, device=device, dtype=dtype)
    masks = []
    for i in range(num_bands):
        lo, hi = edges[i], edges[i + 1]
        if i == num_bands - 1:
            m = (rn >= lo) & (rn <= hi + 1e-6)
        else:
            m = (rn >= lo) & (rn < hi)
        masks.append(m.to(dtype))
    return masks  # list of (D, H, Wf)


class SpectralBandFilter3D(nn.Module):#Radial Spectral Band Filtering (RSBF)
    """
    频带分解 + 跨通道复数滤波（替代原 FFTGate3D 的 groups=C 伪频域）。

    Pipeline:
      X  = rFFTN(x)                                   # (B,C,D,H,Wf) complex
      R  = real_conv(X.real), I = imag_conv(X.imag)    # full 1×1 conv 跨通道混合
      Xp = complex(R, I)
      Xp = Xp * scale,  scale = Σ_k w_k(mod) * mask_k   # 径向频带加权
      x' = irFFTN(Xp)
      y  = LN( x + spatial_proj(x') ) -> GELU          # 残差融合

    Args:
      channels:          通道数 C
      num_bands:         频带数（默认 3：低/中/高）
      init_band_weights: 频带基础权重初值（默认 1，初始=不改变频谱分布）
      use_fp32_fft:      half 精度下回退 fp32 做 FFT，数值稳定
    """
    def __init__(
        self,
        channels: int,
        num_bands: int = 3,
        init_band_weights: float = 1.0,
        eps: float = 1e-6,
        use_fp32_fft: bool = True,
    ):
        super().__init__()
        self.channels = channels
        self.num_bands = num_bands
        self.use_fp32_fft = use_fp32_fft
        self.eps = eps

        # 跨通道复数混合（full 1×1 conv，不再 groups）—— 核心修复点
        self.real_conv = nn.Conv3d(channels, channels, kernel_size=1, bias=True)
        self.imag_conv = nn.Conv3d(channels, channels, kernel_size=1, bias=True)

        # 可学习频带重组权重；训练时被 CSSM 的 FiLM 系数进一步调制
        self.band_weights = nn.Parameter(
            torch.full((num_bands,), float(init_band_weights))
        )

        # 回到空间域后的残差投影
        self.spatial_proj = nn.Conv3d(channels, channels, kernel_size=1, bias=True)
        self.norm = LayerNorm(channels, eps=eps, data_format="channels_first")
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, modulation: torch.Tensor = None) -> torch.Tensor:
        """
        x:          (B, C, D, H, W)
        modulation: 可选 (B, num_bands)，对频带权重的 FiLM 调制（来自 CSSM）
        return:     (B, C, D, H, W)
        """
        b, c, d, h, w = x.shape
        if c != self.channels:
            raise ValueError(f"SpectralBandFilter3D expected C={self.channels}, got {c}")

        x_in = x
        # half 精度下回退 fp32，保证 cuFFT 数值稳定
        x_fft = x.float() if (self.use_fp32_fft and x.dtype != torch.float32) else x

        # 1) 频谱
        X = torch.fft.rfftn(x_fft, dim=(2, 3, 4), norm="ortho")   # complex (B,C,D,H,Wf)

        # 2) 跨通道复数混合（real / imag 分别做 full conv）
        R = self.real_conv(X.real)
        I = self.imag_conv(X.imag)
        Xp = torch.complex(R, I)

        # 3) 频带加权（径向分带掩码 × 频带权重）
        masks = _build_radial_band_masks(d, h, w, self.num_bands, x.device, Xp.real.dtype)
        mask_stack = torch.stack(masks, dim=0)                    # (num_bands, D, H, Wf)

        if modulation is not None:
            # w_eff: (B, num_bands) = base * (1 + film)
            w_eff = self.band_weights.unsqueeze(0) * (1.0 + modulation)
            # (B, num_bands, 1,1,1) * (1, num_bands, D, H, Wf) -> (B, num_bands, D, H, Wf)
            scale = (w_eff.view(b, self.num_bands, 1, 1, 1)
                     * mask_stack.unsqueeze(0)).sum(dim=1)        # (B, D, H, Wf)
            scale = scale.view(b, 1, d, h, -1)                     # (B,1,D,H,Wf) 广播到 C
        else:
            bw = self.band_weights.view(self.num_bands, 1, 1, 1)  # (num_bands,1,1,1)
            scale = (mask_stack * bw).sum(dim=0)                   # (D, H, Wf)
            scale = scale.view(1, 1, d, h, -1)                     # (1,1,D,H,Wf)

        Xp = Xp * scale                                            # complex * real

        # 4) 回空间域
        x_rec = torch.fft.irfftn(Xp, s=(d, h, w), dim=(2, 3, 4), norm="ortho")
        if x_rec.dtype != x_in.dtype:
            x_rec = x_rec.to(dtype=x_in.dtype)

        # 5) 残差融合 + LN + GELU
        y = x_in + self.spatial_proj(x_rec)
        y = self.act(self.norm(y))
        return y


# ============================================================
# B. Cross-Scale Semantic Spectral Modulation (CSSM)  ——  深层语义调制各尺度频带
# ============================================================

class CrossScaleSpectralModulation(nn.Module):#Cross-Scale Semantic Spectral Modulation (CSSM)
    """
    用最深层特征 outs[3]（语义最强）生成 (num_scales × num_bands) 的 FiLM 系数，
    对每个尺度的频带权重做条件调制。

    动机：浅层高频分辨能力强但语义弱，易把噪声当信号；
         深层知道“哪些是结构/病灶”，可指导浅层保留对应频带。

    最后一层 Linear 零初始化 → 训练初期 modulation=0，SBF 保持基础频带权重，
    稳定起步，逐步学习跨尺度调制。
    """
    def __init__(self, context_channels: int, num_scales: int = 4, num_bands: int = 3, reduction: int = 4):
        super().__init__()
        self.num_scales = num_scales
        self.num_bands = num_bands
        hidden = max(context_channels // reduction, 32)
        self.mlp = nn.Sequential(
            nn.Linear(context_channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_scales * num_bands),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        """
        ctx: (B, context_channels, D, H, W) —— 最深层特征
        return: (B, num_scales, num_bands)  FiLM 调制系数
        """
        g = F.adaptive_avg_pool3d(ctx, 1).flatten(1)            # (B, C)
        m = self.mlp(g)                                          # (B, num_scales*num_bands)
        m = m.view(g.size(0), self.num_scales, self.num_bands)
        return m


# ============================================================
# C. Boundary-Guided Feedback Refinement (BGFR)  ——  边界概率回灌主分割路径
# ============================================================

class BoundaryGateRefine(nn.Module):#Boundary-Guided Feedback Refinementt (BGFR)
    """
    从 decoder 高分辨率特征预测边界概率，并将其作为空间软门控回灌特征：

        b   = sigmoid( head(feat) )                       # (B,1,D,H,W) 边界概率
        g   = tanh( gate_conv( cat([feat, b]) ) )         # (B,C,D,H,W) 门控
        out = feat + λ * g ⊙ b                            # 仅在边界附近增强特征

    本模块未定义额外边界损失；边界分支通过回灌路径接收分割目标的梯度。
    boundary_prob 可选返回。λ 可学习，使用较小初值。
    """
    def __init__(self, channels: int, out_chans: int = 1, init_gate_gain: float = 0.1):
        super().__init__()
        self.boundary_head = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(channels, out_chans, kernel_size=1),
            nn.Sigmoid(),
        )
        self.gate_conv = nn.Conv3d(channels + out_chans, channels, kernel_size=3, padding=1)
        self.gate_act = nn.Tanh()
        self.gate_gain = nn.Parameter(torch.tensor(float(init_gate_gain)))

    def forward(self, feat: torch.Tensor):
        """
        feat: (B, C, D, H, W)
        return: (refined_feat, boundary_prob)
        """
        b = self.boundary_head(feat)                          # (B,1,D,H,W)
        gate = self.gate_conv(torch.cat([feat, b], dim=1))    # (B,C,D,H,W)
        gate = self.gate_act(gate)
        refined = feat + self.gate_gain * gate * b            # 仅在边界附近增强
        return refined, b


# ============================================================
# 主网络：VolPRISM
# ============================================================

class VolPRISM(nn.Module):
    """
    VolPRISM + 频带分解频域增强 + 跨尺度频带调制 + 边界门控回灌。

    forward 默认返回:
      seg_logits: (B, out_chans, D, H, W)
    当 return_boundary=True:
      (seg_logits, boundary_prob)   —— boundary_prob: (B, boundary_out_chans, D, H, W)
    """
    def __init__(
        self,
        in_chans: int = 1,
        out_chans: int = 13,
        depths=(2, 2, 2, 2),
        feat_size=(48, 96, 192, 384),
        drop_path_rate: float = 0.0,
        layer_scale_init_value: float = 1e-6,
        hidden_size: int = 768,
        norm_name: Union[Tuple, str] = "instance",
        res_block: bool = True,
        spatial_dims: int = 3,
        use_fp32_fft: bool = True,
        num_bands: int = 3,
        boundary_out_chans: int = 1,
        return_boundary: bool = False,
        boundary_gate_gain: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.depths = list(depths)
        self.feat_size = list(feat_size)
        self.hidden_size = hidden_size
        self.spatial_dims = spatial_dims
        self.boundary_out_chans = boundary_out_chans
        self.return_boundary = return_boundary

        # ---------- UXNet encoder ----------
        self.uxnet_3d = UXNetEncoder(
            in_chans=in_chans,
            depths=self.depths,
            dims=self.feat_size,
            drop_path_rate=drop_path_rate,
            layer_scale_init_value=layer_scale_init_value,
            out_indices=(0, 1, 2, 3),
        )

        # ---------- 跨尺度频带调制器 ----------
        self.cssm = CrossScaleSpectralModulation(
            context_channels=self.feat_size[3],
            num_scales=4,
            num_bands=num_bands,
            reduction=4,
        )

        # ---------- 多尺度频带滤波（A 模块，替代原 fft0..3） ----------
        self.sbf0 = SpectralBandFilter3D(self.feat_size[0], num_bands=num_bands, use_fp32_fft=use_fp32_fft)
        self.sbf1 = SpectralBandFilter3D(self.feat_size[1], num_bands=num_bands, use_fp32_fft=use_fp32_fft)
        self.sbf2 = SpectralBandFilter3D(self.feat_size[2], num_bands=num_bands, use_fp32_fft=use_fp32_fft)
        self.sbf3 = SpectralBandFilter3D(self.feat_size[3], num_bands=num_bands, use_fp32_fft=use_fp32_fft)

        # ---------- 浅层全分辨率分支 + 升维 encoders（保留以匹配 MONAI UnetrUpBlock 的 skip 拼接） ----------
        self.encoder1 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=in_chans,
            out_channels=self.feat_size[0],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder2 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[0],
            out_channels=self.feat_size[1],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder3 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[1],
            out_channels=self.feat_size[2],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder4 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[2],
            out_channels=self.feat_size[3],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder5 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[3],
            out_channels=hidden_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )

        # ---------- Decoder（与原版一致；skip 经 encoder2/3/4 升维后通道匹配） ----------
        self.decoder5 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=hidden_size,
            out_channels=self.feat_size[3],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[3],
            out_channels=self.feat_size[2],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder3 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[2],
            out_channels=self.feat_size[1],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder2 = UnetrUpBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[1],
            out_channels=self.feat_size[0],
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder1 = UnetrBasicBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[0],
            out_channels=self.feat_size[0],
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )

        # ---------- 边界门控回灌（C 模块） ----------
        self.boundary_refine = BoundaryGateRefine(
            channels=self.feat_size[0],
            out_chans=boundary_out_chans,
            init_gate_gain=boundary_gate_gain,
        )

        # ---------- 分割头 ----------
        self.out = UnetOutBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[0],
            out_channels=out_chans,
        )

    def forward(self, x_in: torch.Tensor):
        # UXNet 多尺度特征
        outs = self.uxnet_3d(x_in)                  # outs[0..3]

        # 浅层全分辨率特征
        enc1 = self.encoder1(x_in)                  # (1/1, 48)

        # 跨尺度频带调制系数（用最深层语义生成）
        mod = self.cssm(outs[3])                    # (B, 4, num_bands)

        # 各尺度频带滤波 + FiLM 调制（替代原 fft0..3）
        x2 = self.sbf0(outs[0], mod[:, 0])
        x3 = self.sbf1(outs[1], mod[:, 1])
        x4 = self.sbf2(outs[2], mod[:, 2])
        x5 = self.sbf3(outs[3], mod[:, 3])

        # 升维 encoders（通道对齐 MONAI decoder 的 skip 拼接）
        enc2 = self.encoder2(x2)
        enc3 = self.encoder3(x3)
        enc4 = self.encoder4(x4)
        enc_hidden = self.encoder5(x5)

        # Decoder（skip 通道已对齐）
        dec3 = self.decoder5(enc_hidden, enc4)
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, enc2)
        dec0 = self.decoder2(dec1, enc1)
        feat = self.decoder1(dec0)                  # (1/1, 48)

        # 边界门控回灌
        feat_refined, boundary_prob = self.boundary_refine(feat)

        # 分割头
        seg_logits = self.out(feat_refined)

        if self.return_boundary:
            return seg_logits, boundary_prob
        return seg_logits
