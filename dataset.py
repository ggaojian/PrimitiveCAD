import os
import pickle
import trimesh
import numpy as np

import torch
from torch.utils.data import Dataset
from pytorch3d.ops import sample_farthest_points


def mesh_to_point_cloud(mesh, n_points, n_pre_points=8192, n_full_points=1024):
    vertices, _ = trimesh.sample.sample_surface(mesh, n_pre_points)
    points = torch.from_numpy(vertices).float().unsqueeze(0)

    with torch.no_grad():
        full_points, _ = sample_farthest_points(
            points, K=min(n_full_points, points.shape[1])
        )
        sampled_points, _ = sample_farthest_points(
            full_points, K=min(n_points, full_points.shape[1])
        )

    return sampled_points[0].numpy(), full_points[0].numpy()


class CADProgramDataset(Dataset):
    def __init__(
        self,
        root_dir,
        split,
        n_points,
        noise_scale_pc,
        n_samples=None,
        ext="stl",
    ):
        super().__init__()
        self.root_dir = root_dir
        self.split = split
        self.n_samples = n_samples
        self.n_points = n_points
        self.noise_scale_pc = noise_scale_pc
        if self.split in ["train", "val"]:
            pkl_path = os.path.join(self.root_dir, f"{self.split}.pkl")
            with open(pkl_path, "rb") as f:
                self.annotations = pickle.load(f)
        else:
            paths = os.listdir(os.path.join(self.root_dir, self.split))
            self.annotations = [
                {"mesh_path": os.path.join(self.split, f)}
                for f in paths
                if f.endswith(f".{ext}")
            ]

    def __len__(self):
        return self.n_samples if self.n_samples is not None else len(self.annotations)

    def __getitem__(self, index):
        item = self.annotations[index]

        input_item = self.get_point_cloud(item)
        input_item["file_name"] = os.path.splitext(os.path.basename(item["mesh_path"]))[
            0
        ]

        if self.split in ["train", "val"]:
            py_path = item["py_path"]
            py_path = os.path.join(self.root_dir, py_path)
            with open(py_path, "r") as f:
                answer = f.read()
            input_item["answer"] = answer

        return input_item

    def get_point_cloud(self, item):
        mesh = trimesh.load(os.path.join(self.root_dir, item["mesh_path"]))
        mesh = self._augment_pc(mesh)
        low, high = mesh.bounds
        center = (low + high) * 0.5
        extent = (high - low).max()
        mesh.vertices = (mesh.vertices - center) / max(extent, 1e-12) + 0.5
        point_cloud_n_points, point_cloud_1024 = mesh_to_point_cloud(
            mesh, self.n_points
        )

        input_item = {
            "point_cloud": point_cloud_n_points,
            "point_cloud_1024": point_cloud_1024,
        }
        return input_item
    def _augment_pc(self, mesh):
        if self.noise_scale_pc is not None and np.random.rand() < 0.5:
            mesh.vertices += np.random.normal(
                loc=0, scale=self.noise_scale_pc, size=mesh.vertices.shape
            )
        return mesh
