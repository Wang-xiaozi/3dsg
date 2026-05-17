import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from timm.models.layers import DropPath

from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.blocks.unetr_block import UnetrBasicBlock, UnetrUpBlock
from typing import Tuple, Union


class LayerNorm(nn.Module):
    """
    LayerNorm supporting channels_last (N, H, W, D, C) or channels_first (N, C, D, H, W).
    """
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

        # channels_first: normalize over C (x is [N, C, D, H, W])
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[None, :, None, None, None] * x + self.bias[None, :, None, None, None]
        return x


class IsingChannelCoupler3D(nn.Module):
    """
    Ising Channel Coupler for 3D feature maps.
    Models local channel interactions based on the 1D Ising model paradigm,
    avoiding global dense connections.
    Input: (B, C, D, H, W), Output same shape.
    """
    def __init__(self, channels: int, k_size: int = 3):
        super().__init__()
        if k_size % 2 == 0:
            k_size += 1
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=k_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x).squeeze(-1).squeeze(-1).squeeze(-1).unsqueeze(1)
        y = self.conv(y)
        y = self.sigmoid(y).squeeze(1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        return x * y


class GCSCRBlock3D(nn.Module):
    """
    Gibbs-Coupled Structural–Channel Residual Block (GCSCRBlock3D)

    A ConvNeXt-like 3D block variant:
      - Keep DWConv residual backbone
      - Use channels_first LayerNorm (avoid permute to channels_last)
      - Replace grouped 1x1 conv (groups=dim) with standard 1x1 conv for better channel mixing
      - Add lightweight IsingChannelCoupler3D (ICC) for local channel interaction
      - Keep LayerScale + DropPath behavior

    Input/Output: (B, C, D, H, W) unchanged.
    """
    def __init__(
        self,
        dim: int,
        drop_path: float = 0.0,
        layer_scale_init_value: float = 1e-6,
        expand_ratio: int = 4,
        dw_kernel_size: int = 5,
    ):
        super().__init__()

        pad = dw_kernel_size // 2
        self.dwconv = nn.Conv3d(dim, dim, kernel_size=dw_kernel_size, padding=pad, groups=dim)

        self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_first")

        hidden_dim = int(dim * expand_ratio)
        self.pwconv1 = nn.Conv3d(dim, hidden_dim, kernel_size=1, groups=1, bias=True)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv3d(hidden_dim, dim, kernel_size=1, groups=1, bias=True)

        self.icc = IsingChannelCoupler3D(dim, k_size=3)

        self.gamma = nn.Parameter(
            layer_scale_init_value * torch.ones((dim)),
            requires_grad=True
        ) if layer_scale_init_value > 0 else None

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)

        x = self.icc(x)

        if self.gamma is not None:
            x = x * self.gamma[None, :, None, None, None]

        x = identity + self.drop_path(x)
        return x


class uxnet_conv(nn.Module):
    """
    3D encoder producing multi-stage features (outs[0..3]).
    """
    def __init__(
        self,
        in_chans=1,
        depths=(2, 2, 2, 2),
        dims=(48, 96, 192, 384),
        drop_path_rate=0.0,
        layer_scale_init_value=1e-6,
        out_indices=(0, 1, 2, 3),
        block_cls=GCSCRBlock3D,
        block_kwargs=None,
    ):
        super().__init__()

        if block_kwargs is None:
            block_kwargs = {}

        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(
            nn.Conv3d(in_chans, dims[0], kernel_size=7, stride=2, padding=3),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
        )
        self.downsample_layers.append(stem)

        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv3d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[
                    block_cls(
                        dim=dims[i],
                        drop_path=dp_rates[cur + j],
                        layer_scale_init_value=layer_scale_init_value,
                        **block_kwargs,
                    )
                    for j in range(depths[i])
                ]
            )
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
                norm_layer = getattr(self, f"norm{i}")
                outs.append(norm_layer(x))
        return tuple(outs)

    def forward(self, x):
        return self.forward_features(x)


class MCSG3D(nn.Module):
    """
    Multi-Scale Complex-Spectral Gating (MCSG3D)

    Lightweight frequency-domain gating/filtering block for 3D feature maps.
    """
    def __init__(self, channels: int, eps: float = 1e-6, use_fp32_fft: bool = True):
        super().__init__()
        self.channels = channels
        self.use_fp32_fft = use_fp32_fft

        self.ri_mix = nn.Conv3d(2 * channels, 2 * channels, kernel_size=1, groups=channels, bias=True)
        self.spatial_proj = nn.Conv3d(channels, channels, kernel_size=1, bias=True)

        self.norm = LayerNorm(channels, eps=eps, data_format="channels_first")
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        if c != self.channels:
            raise ValueError(f"MCSG3D expected C={self.channels}, got {c}")

        x_in = x

        def is_power_of_two(n: int) -> bool:
            return (n & (n - 1) == 0) and n != 0

        if not (is_power_of_two(d) and is_power_of_two(h) and is_power_of_two(w)):
            y = x_in + self.spatial_proj(x_in)
            y = self.act(self.norm(y))
            return y

        x_fft_in = x.float() if (self.use_fp32_fft and x.dtype != torch.float32) else x
        X = torch.fft.rfftn(x_fft_in, dim=(2, 3, 4), norm="ortho")

        ri = torch.cat([X.real, X.imag], dim=1)
        ri = self.ri_mix(ri)
        real, imag = torch.chunk(ri, 2, dim=1)
        Xp = torch.complex(real, imag)

        x_rec = torch.fft.irfftn(Xp, s=(d, h, w), dim=(2, 3, 4), norm="ortho")

        if x_rec.dtype != x_in.dtype:
            x_rec = x_rec.to(dtype=x_in.dtype)

        y = x_in + self.spatial_proj(x_rec)
        y = self.act(self.norm(y))
        return y


class NoePlex(nn.Module):
    """
    Encoder (uxnet_conv) + UNETR-style decoder + multi-scale complex-spectral enhancement

    forward:
      seg_logits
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
    ) -> None:
        super().__init__()

        self.in_chans = in_chans
        self.out_chans = out_chans
        self.depths = list(depths)
        self.feat_size = list(feat_size)
        self.hidden_size = hidden_size
        self.spatial_dims = spatial_dims

        self.uxnet_3d = uxnet_conv(
            in_chans=in_chans,
            depths=self.depths,
            dims=self.feat_size,
            drop_path_rate=drop_path_rate,
            layer_scale_init_value=layer_scale_init_value,
            out_indices=(0, 1, 2, 3),
            block_cls=GCSCRBlock3D,
            block_kwargs=dict(
                expand_ratio=4,
                dw_kernel_size=5,
            ),
        )

        self.mcsg0 = MCSG3D(self.feat_size[0], use_fp32_fft=use_fp32_fft)
        self.mcsg1 = MCSG3D(self.feat_size[1], use_fp32_fft=use_fp32_fft)
        self.mcsg2 = MCSG3D(self.feat_size[2], use_fp32_fft=use_fp32_fft)
        self.mcsg3 = MCSG3D(self.feat_size[3], use_fp32_fft=use_fp32_fft)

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

        self.out = UnetOutBlock(
            spatial_dims=spatial_dims,
            in_channels=self.feat_size[0],
            out_channels=out_chans
        )

    def forward(self, x_in: torch.Tensor):
        outs = self.uxnet_3d(x_in)  # (x2, x3, x4, x5)

        enc1 = self.encoder1(x_in)

        x2 = self.mcsg0(outs[0])
        x3 = self.mcsg1(outs[1])
        x4 = self.mcsg2(outs[2])
        x5 = self.mcsg3(outs[3])

        enc2 = self.encoder2(x2)
        enc3 = self.encoder3(x3)
        enc4 = self.encoder4(x4)
        enc_hidden = self.encoder5(x5)

        dec3 = self.decoder5(enc_hidden, enc4)
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, enc2)
        dec0 = self.decoder2(dec1, enc1)
        feat = self.decoder1(dec0)

        seg_logits = self.out(feat)
        return seg_logits