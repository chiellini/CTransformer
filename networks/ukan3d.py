import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Use MONAI's DropPath and trunc_normal_ (same source as other CellAtlas networks)
from monai.networks.layers import DropPath
from torch.nn.init import trunc_normal_


def to_3tuple(x):
    if isinstance(x, (list, tuple)):
        if len(x) == 1:
            return (x[0], x[0], x[0])
        elif len(x) == 2:
            return (x[0], x[1], x[1])
        else:
            return x
    elif isinstance(x, (int, float)):
        return (x, x, x)
    else:
        raise TypeError(f"Unsupported type for to_3tuple: {type(x)}")


def normalization(nchannels, norm="bn"):
    if norm == "bn":
        return nn.BatchNorm3d(nchannels)
    elif norm == "in":
        return nn.InstanceNorm3d(nchannels)
    elif norm == "gn":
        return nn.GroupNorm(4, nchannels)
    else:
        return nn.BatchNorm3d(nchannels)


class ConvLayer3D(nn.Module):
    def __init__(self, in_ch, out_ch, norm="bn"):
        super(ConvLayer3D, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            normalization(out_ch, norm=norm),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            normalization(out_ch, norm=norm),
            nn.ReLU(inplace=True)
        )

    def forward(self, input):
        return self.conv(input)


class D_ConvLayer3D(nn.Module):
    def __init__(self, in_ch, out_ch, norm="bn"):
        super(D_ConvLayer3D, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, in_ch, 3, padding=1),
            normalization(in_ch, norm=norm),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            normalization(out_ch, norm=norm),
            nn.ReLU(inplace=True)
        )

    def forward(self, input):
        return self.conv(input)


class DW_bn_relu3D(nn.Module):
    def __init__(self, dim=768):
        super(DW_bn_relu3D, self).__init__()
        self.dwconv = nn.Conv3d(dim, dim, 3, 1, 1, bias=True, groups=dim)
        self.bn = nn.BatchNorm3d(dim)
        self.relu = nn.ReLU()

    def forward(self, x, D, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, D, H, W)
        x = self.dwconv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class PatchEmbed3D(nn.Module):
    def __init__(self, img_size=128, patch_size=3, stride=2, in_chans=1, embed_dim=768):
        super().__init__()
        img_size = to_3tuple(img_size)
        patch_size = to_3tuple(patch_size)

        self.img_size = img_size
        self.patch_size = patch_size
        self.D, self.H, self.W = (img_size[0] // patch_size[0],
                                  img_size[1] // patch_size[1],
                                  img_size[2] // patch_size[2])
        self.num_patches = self.D * self.H * self.W

        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=(patch_size[0] // 2, patch_size[1] // 2, patch_size[2] // 2))
        self.norm = nn.LayerNorm(embed_dim)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv3d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        x = self.proj(x)
        _, _, D, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, D, H, W


class KANLayer3D(nn.Module):
    """KAN-based feed-forward layer with depthwise conv.
    When no_kan=True, falls back to standard nn.Linear (no pykan dependency).
    """

    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0., no_kan=True):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        if not no_kan:
            try:
                from kan import KANLinear
                _has_kan = True
            except ImportError:
                _has_kan = False
        else:
            _has_kan = False

        if _has_kan:
            grid_size = 5
            spline_order = 3
            scale_noise = 0.1
            scale_base = 1.0
            scale_spline = 1.0
            base_activation = nn.SiLU
            grid_eps = 0.02
            grid_range = [-1, 1]
            self.fc1 = KANLinear(
                in_features, hidden_features,
                grid_size=grid_size, spline_order=spline_order,
                scale_noise=scale_noise, scale_base=scale_base,
                scale_spline=scale_spline,
                base_activation=base_activation, grid_eps=grid_eps,
                grid_range=grid_range,
            )
            self.fc2 = KANLinear(
                hidden_features, out_features,
                grid_size=grid_size, spline_order=spline_order,
                scale_noise=scale_noise, scale_base=scale_base,
                scale_spline=scale_spline,
                base_activation=base_activation, grid_eps=grid_eps,
                grid_range=grid_range,
            )
            self.fc3 = KANLinear(
                hidden_features, out_features,
                grid_size=grid_size, spline_order=spline_order,
                scale_noise=scale_noise, scale_base=scale_base,
                scale_spline=scale_spline,
                base_activation=base_activation, grid_eps=grid_eps,
                grid_range=grid_range,
            )
        else:
            self.fc1 = nn.Linear(in_features, hidden_features)
            self.fc2 = nn.Linear(hidden_features, out_features)
            self.fc3 = nn.Linear(hidden_features, out_features)

        self.dwconv_1 = DW_bn_relu3D(hidden_features)
        self.dwconv_2 = DW_bn_relu3D(hidden_features)
        self.dwconv_3 = DW_bn_relu3D(hidden_features)
        self.drop = nn.Dropout(drop)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv3d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, D, H, W):
        B, N, C = x.shape

        x = self.fc1(x.reshape(B * N, C))
        x = x.reshape(B, N, C).contiguous()
        x = self.dwconv_1(x, D, H, W)
        x = self.fc2(x.reshape(B * N, C))
        x = x.reshape(B, N, C).contiguous()
        x = self.dwconv_2(x, D, H, W)
        x = self.fc3(x.reshape(B * N, C))
        x = x.reshape(B, N, C).contiguous()
        x = self.dwconv_3(x, D, H, W)

        return x


class KANBlock3D(nn.Module):
    def __init__(self, dim, drop=0., drop_path=0., act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm, no_kan=True):
        super().__init__()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim)
        self.layer = KANLayer3D(in_features=dim, hidden_features=mlp_hidden_dim,
                                act_layer=act_layer, drop=drop, no_kan=no_kan)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv3d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, D, H, W):
        x = x + self.drop_path(self.layer(self.norm2(x), D, H, W))
        return x


class UKAN3D(nn.Module):
    """UKAN3D: KAN-based 3D U-Net for membrane segmentation.

    Adapted from CMap-master. Uses tokenized KAN blocks in the bottleneck
    with 3D CNN encoder/decoder stages. Falls back to standard Linear layers
    when pykan is not installed (no_kan=True, default).

    Args:
        in_channels: number of input channels (default 1 for membrane)
        num_classes: output channels (default 1 for EDT regression)
        deep_supervision: enable deep supervision
        input_size: (D, H, W) tuple for resize alignment
        encoder_dims: encoder stage output channels
        embed_dims: KAN stage embedding dimensions
        no_kan: use nn.Linear instead of KANLinear (default True, no pykan needed)
        drop_rate: dropout rate
        drop_path_rate: stochastic depth rate
        norm: normalization type ('bn', 'in', 'gn')
    """

    def __init__(self, in_channels=1, num_classes=1, deep_supervision=False,
                 input_size=(160, 356, 256),
                 encoder_dims=None, embed_dims=None,
                 no_kan=True, drop_rate=0., drop_path_rate=0., norm="in"):
        super().__init__()

        if encoder_dims is None:
            encoder_dims = [8, 16, 32]
        if embed_dims is None:
            embed_dims = [32, 64, 128]

        self.input_size = input_size
        self.deep_supervision = deep_supervision

        # Compute stage output sizes
        self.encoder1_size = [s // 2 for s in input_size]
        self.encoder2_size = [s // 4 for s in input_size]
        self.encoder3_size = [s // 8 for s in input_size]

        # Patch embedding output sizes
        self.patch3_size = [s // 16 for s in input_size]
        self.patch4_size = [s // 32 for s in input_size]

        # Encoder - 3D convolution stages
        self.encoder1 = ConvLayer3D(in_channels, encoder_dims[0], norm=norm)
        self.encoder2 = ConvLayer3D(encoder_dims[0], encoder_dims[1], norm=norm)
        self.encoder3 = ConvLayer3D(encoder_dims[1], encoder_dims[2], norm=norm)

        # Normalization layers
        self.norm3 = nn.LayerNorm(embed_dims[1])
        self.norm4 = nn.LayerNorm(embed_dims[2])
        self.dnorm3 = nn.LayerNorm(embed_dims[1])
        self.dnorm4 = nn.LayerNorm(embed_dims[0])

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, 2)]

        # KAN Blocks
        self.block1 = nn.ModuleList([KANBlock3D(
            dim=embed_dims[1], drop=drop_rate, drop_path=dpr[0], no_kan=no_kan
        )])
        self.block2 = nn.ModuleList([KANBlock3D(
            dim=embed_dims[2], drop=drop_rate, drop_path=dpr[1], no_kan=no_kan
        )])
        self.dblock1 = nn.ModuleList([KANBlock3D(
            dim=embed_dims[1], drop=drop_rate, drop_path=dpr[0], no_kan=no_kan
        )])
        self.dblock2 = nn.ModuleList([KANBlock3D(
            dim=embed_dims[0], drop=drop_rate, drop_path=dpr[1], no_kan=no_kan
        )])

        # Patch Embedding
        self.patch_embed3 = PatchEmbed3D(
            img_size=self.encoder3_size,
            patch_size=(3, 3, 3),
            stride=(2, 2, 2),
            in_chans=encoder_dims[2],
            embed_dim=embed_dims[1]
        )

        self.patch_embed4 = PatchEmbed3D(
            img_size=self.patch3_size,
            patch_size=(3, 3, 3),
            stride=(2, 2, 2),
            in_chans=embed_dims[1],
            embed_dim=embed_dims[2]
        )

        # Decoder - transposed convolutions for upsampling
        self.decoder1 = nn.ConvTranspose3d(embed_dims[2], embed_dims[1],
                                           kernel_size=2, stride=2)
        self.decoder1_conv = D_ConvLayer3D(embed_dims[1], embed_dims[1], norm=norm)

        self.decoder2 = nn.ConvTranspose3d(embed_dims[1], encoder_dims[2],
                                           kernel_size=2, stride=2)
        self.decoder2_conv = D_ConvLayer3D(encoder_dims[2], encoder_dims[2], norm=norm)

        self.decoder3 = nn.ConvTranspose3d(encoder_dims[2], encoder_dims[1],
                                           kernel_size=2, stride=2)
        self.decoder3_conv = D_ConvLayer3D(encoder_dims[1], encoder_dims[1], norm=norm)

        self.decoder4 = nn.ConvTranspose3d(encoder_dims[1], encoder_dims[0],
                                           kernel_size=2, stride=2)
        self.decoder4_conv = D_ConvLayer3D(encoder_dims[0], encoder_dims[0], norm=norm)

        self.decoder5 = nn.ConvTranspose3d(encoder_dims[0], encoder_dims[0],
                                           kernel_size=2, stride=2)
        self.decoder5_conv = D_ConvLayer3D(encoder_dims[0], encoder_dims[0], norm=norm)

        # Final output
        self.final = nn.Conv3d(encoder_dims[0], num_classes, kernel_size=1)

        if num_classes > 1:
            self.out = nn.Softmax(dim=1)
        else:
            self.out = nn.Sigmoid()

        # Weight initialization
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv3d):
            torch.nn.init.kaiming_normal_(m.weight)
        elif isinstance(m, (nn.BatchNorm3d, nn.GroupNorm, nn.LayerNorm)):
            if hasattr(m, 'weight') and m.weight is not None:
                nn.init.constant_(m.weight, 1.)
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias, 0.)

    def _center_crop(self, x, target_shape):
        """Center-crop tensor to target shape."""
        _, _, D, H, W = x.shape
        target_D, target_H, target_W = target_shape

        start_D = (D - target_D) // 2
        start_H = (H - target_H) // 2
        start_W = (W - target_W) // 2

        end_D = start_D + target_D
        end_H = start_H + target_H
        end_W = start_W + target_W

        return x[:, :, start_D:end_D, start_H:end_H, start_W:end_W]

    def forward(self, x):
        B = x.shape[0]

        # Encoder - 3D convolution stages
        out = F.relu(F.max_pool3d(self.encoder1(x), 2, 2))
        t1 = out

        out = F.relu(F.max_pool3d(self.encoder2(out), 2, 2))
        t2 = out

        out = F.relu(F.max_pool3d(self.encoder3(out), 2, 2))
        t3 = out

        # Tokenized KAN stage
        out, D, H, W = self.patch_embed3(out)

        for blk in self.block1:
            out = blk(out, D, H, W)
        out = self.norm3(out)
        out = out.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()
        t4 = out

        # Bottleneck
        out, D, H, W = self.patch_embed4(out)

        for blk in self.block2:
            out = blk(out, D, H, W)
        out = self.norm4(out)
        out = out.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()

        # Decoder
        out = self.decoder1(out)
        out = self.decoder1_conv(out)

        # Size alignment
        if out.shape != t4.shape:
            out = self._center_crop(out, t4.shape[2:])

        out = torch.add(out, t4)

        _, _, D, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)
        for blk in self.dblock1:
            out = blk(out, D, H, W)
        out = self.dnorm3(out)
        out = out.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()

        out = self.decoder2(out)
        out = self.decoder2_conv(out)

        if out.shape != t3.shape:
            out = self._center_crop(out, t3.shape[2:])

        out = torch.add(out, t3)

        _, _, D, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)
        for blk in self.dblock2:
            out = blk(out, D, H, W)
        out = self.dnorm4(out)
        out = out.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()

        # Final upsampling
        out = self.decoder3(out)
        out = self.decoder3_conv(out)

        if out.shape != t2.shape:
            out = self._center_crop(out, t2.shape[2:])

        out = torch.add(out, t2)

        out = self.decoder4(out)
        out = self.decoder4_conv(out)

        if out.shape != t1.shape:
            out = self._center_crop(out, t1.shape[2:])

        out = torch.add(out, t1)

        out = self.decoder5(out)
        out = self.decoder5_conv(out)

        out = self.final(out)
        out = self.out(out)

        return out
