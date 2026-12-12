import torch
import torch.nn as nn

from pytorch3d.ops import sample_farthest_points

from model import PointTransformerV3, flash_attn
from pointnet import PointNetEncoder as _PointNetEncoder, build_ptv3_input


class PointNetEncoder(_PointNetEncoder):
    def __init__(
        self,
        normal_channel=False,
        max_instances=5,
        num_classes=None,
        grid_size=0.02,
        pt_out_dim=64,
        enable_flash=None,
    ):
        super().__init__(
            normal_channel=normal_channel,
            max_instances=max_instances,
            num_classes=num_classes,
            grid_size=grid_size,
            pt_out_dim=pt_out_dim,
            enable_flash=enable_flash,
        )


class PTv3PointTokenEncoder(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        target_points: int = 256,
        normal_channel: bool = False,
        grid_size: float = 0.02,
        pt_out_dim: int = 64,
        enable_flash=None,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.target_points = int(target_points)
        self.dim_pos = 3
        additional_channel = 3 if normal_channel else 0
        self.in_channels = self.dim_pos + additional_channel

        if enable_flash is None:
            enable_flash = flash_attn is not None

        self.grid_size = float(grid_size)
        self.backbone = PointTransformerV3(
            in_channels=self.in_channels,
            enable_flash=enable_flash,
            cls_mode=False,
        )
        self.pt_out_dim = int(pt_out_dim)

        self.proj = nn.Linear(self.pt_out_dim, self.hidden_size)

    def forward(self, x: torch.Tensor):
        x = x.float()
        batch_size, n_points, _ = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):
            point = self.backbone(build_ptv3_input(x, self.grid_size))
        features = point.feat.view(batch_size, n_points, -1)

        _, indices = sample_farthest_points(
            x[..., :3].contiguous(), K=self.target_points
        )
        indices = indices.unsqueeze(-1).expand(-1, -1, features.shape[-1])
        return self.proj(features.gather(1, indices))
