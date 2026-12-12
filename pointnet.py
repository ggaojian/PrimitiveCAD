import torch
import torch.nn as nn
import torch.nn.functional as F

from model import PointTransformerV3, flash_attn


def build_ptv3_input(points, grid_size):
    batch_size, n_points, channels = points.shape
    return {
        "coord": points[..., :3].contiguous().view(-1, 3),
        "feat": points.contiguous().view(-1, channels),
        "batch": torch.arange(batch_size, device=points.device).repeat_interleave(
            n_points
        ),
        "grid_size": grid_size,
    }


class PointNetEncoder(nn.Module):
    def __init__(
        self,
        normal_channel=False,
        max_instances=5,
        num_classes=None,
        grid_size=0.04,
        pt_out_dim=64,
        enable_flash=None,
    ):
        super().__init__()
        self.max_instances = max_instances
        self.num_classes = (
            int(num_classes) if num_classes is not None else (max_instances * 2)
        )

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

        self.fc1 = nn.Conv1d(self.pt_out_dim, 128, 1)
        self.bn1 = nn.BatchNorm1d(128)

        self.normal_head = nn.Conv1d(128, 3, 1)

        self.label_head = nn.Conv1d(128, self.num_classes, 1)

    def forward(self, x: torch.Tensor):
        batch_size, n_points, _ = x.shape
        point = self.backbone(build_ptv3_input(x.float(), self.grid_size))
        feat = point.feat.view(batch_size, n_points, -1).transpose(1, 2).contiguous()

        out = F.relu(self.bn1(self.fc1(feat)))
        out = F.dropout(out, p=0.5, training=self.training)

        normal_pred = self.normal_head(out).permute(0, 2, 1).contiguous()
        label_pred = self.label_head(out)

        return {
            "point_normals_pred": normal_pred,
            "point_labels_pred": label_pred,
        }
