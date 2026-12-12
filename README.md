# PrimitiveCAD

PrimitiveCAD reconstructs parametric CAD models from point clouds.

> [PrimitiveCAD: An LLM-Based Point-to-CAD Reconstruction with Primitive-Aware Tokenization and Operation Alignment](https://dl.acm.org/doi/10.1145/3767308.3835531)
>
> ACM Multimedia 2026

The reinforcement learning (RL) model weights are hosted on [Hugging Face](https://huggingface.co/GGxuanxx/PrimitiveCAD).

## Installation and Data Preparation

Training and inference require a CUDA environment with BF16 support, along with PyTorch, Transformers (Qwen2-VL), Accelerate, PyTorch3D, spconv, torch-scatter, timm, addict, NumPy, Trimesh, and tqdm. Install the dependencies for mesh evaluation with the command below.

```bash
python -m pip install cadquery numpy scipy trimesh tqdm manifold3d
```

Run the commands below from the repository root. Training uses CAD-Recode v1.5. The `mesh_path` and `py_path` fields in the annotations are relative to the dataset root.

Place the DeepCAD and Fusion360 test meshes (`.stl`) in `./data/deepcad_test_mesh/` and `./data/fusion360_test_mesh/`, respectively.

## Training

Run `train.py` for supervised fine-tuning. By default, it initializes the model from `Qwen/Qwen2-VL-2B-Instruct`.

```bash
python train.py --data-path ./data --log-path ./work_dirs
```

## Inference

Run `test.py` to generate CadQuery programs. Set `--checkpoint-path` to the directory containing the downloaded RL weights and use `--split` to select the test set.

```bash
python test.py --split deepcad_test_mesh --checkpoint-path ./checkpoints/PrimitiveCAD --batch-size 1 --py-path ./work_dirs/deepcad/tmp_py
python test.py --split fusion360_test_mesh --checkpoint-path ./checkpoints/PrimitiveCAD --batch-size 1 --py-path ./work_dirs/fusion360/tmp_py
```

## Evaluation

Run `evaluate.py` to compute IoU and Chamfer distance. Set `--gt-mesh-path` to the test mesh directory and `--pred-py-path` to the inference output directory for the same test set.

```bash
python evaluate.py --gt-mesh-path ./data/deepcad_test_mesh --pred-py-path ./work_dirs/deepcad/tmp_py
python evaluate.py --gt-mesh-path ./data/fusion360_test_mesh --pred-py-path ./work_dirs/fusion360/tmp_py
```
