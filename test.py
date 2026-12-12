from pathlib import Path
from tqdm import tqdm
from functools import partial
from argparse import ArgumentParser

import torch
from transformers import AutoTokenizer
from torch.utils.data import DataLoader

from primitivecad import PrimitiveCAD, collate
from dataset import CADProgramDataset


def run(data_path, split, checkpoint_path, py_path, batch_size=16):
    output_dir = Path(py_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError(f"Prediction output directory must be empty: {output_dir}")

    model = PrimitiveCAD.from_pretrained(
        checkpoint_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
    )

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, padding_side="left")
    dataset = CADProgramDataset(
        root_dir=data_path,
        split=split,
        n_points=256,
        noise_scale_pc=None,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=16,
        collate_fn=partial(collate, tokenizer=tokenizer, n_points=256, eval=True),
    )

    for batch in tqdm(dataloader):
        file_names = batch.pop("file_name")
        model_inputs = {name: value.to(model.device) for name, value in batch.items()}
        generated_ids = model.generate(**model_inputs, max_new_tokens=768)
        prompt_length = model_inputs["input_ids"].shape[1]
        py_strings = tokenizer.batch_decode(
            generated_ids[:, prompt_length:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        for stem, py_string in zip(file_names, py_strings):
            (output_dir / f"{stem}+0.py").write_text(py_string, encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--data-path", type=str, default="./data")
    parser.add_argument("--split", type=str, default="deepcad_test_mesh")
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--py-path", type=str, default="./work_dirs/tmp_py")
    run(**vars(parser.parse_args()))
