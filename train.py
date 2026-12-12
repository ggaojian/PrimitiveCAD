import os
from argparse import ArgumentParser
from functools import partial

import torch
from transformers import AutoTokenizer, Trainer, TrainingArguments, TrainerCallback

from dataset import CADProgramDataset
from primitivecad import QWEN_CHECKPOINT, PrimitiveCAD, SoftOpLoss, collate


class PrintToFileCallback(TrainerCallback):
    def on_init_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            os.makedirs(args.logging_dir, exist_ok=True)

    def on_log(self, args, state, control, logs, **kwargs):
        if state.is_world_process_zero:
            with open(os.path.join(args.logging_dir, "log.txt"), "a") as f:
                f.write(str(logs) + "\n")


def run(data_path, log_path, checkpoint_path=QWEN_CHECKPOINT):
    cad_data_path = os.path.join(data_path, "cad-recode-v1.5")
    dataset_options = dict(
        root_dir=cad_data_path,
        n_points=256,
    )
    train_dataset = CADProgramDataset(
        split="train", noise_scale_pc=0.01, **dataset_options
    )
    eval_dataset = CADProgramDataset(
        split="val", noise_scale_pc=None, **dataset_options
    )

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, padding_side="left")

    model = PrimitiveCAD.from_pretrained(checkpoint_path, torch_dtype=torch.float32)
    ptv3_checkpoint_path = ""
    if ptv3_checkpoint_path:
        checkpoint = torch.load(ptv3_checkpoint_path, map_location="cpu", weights_only=True)
        state_dict = next(
            (checkpoint[key] for key in ("state_dict", "model_state_dict", "model")
             if isinstance(checkpoint.get(key), dict)),
            checkpoint,
        )
        state_dict = {
            key.removeprefix("module.").removeprefix("model."): value
            for key, value in state_dict.items()
        }
        for prefix in ("pointnet_encoder.backbone.", "backbone."):
            backbone_state = {
                key[len(prefix):]: value for key, value in state_dict.items()
                if key.startswith(prefix)
            }
            if backbone_state:
                state_dict = backbone_state
                break
        model.pointnet_encoder.backbone.load_state_dict(state_dict)
        del checkpoint, state_dict, backbone_state

    model.soft_op_loss = SoftOpLoss(tokenizer)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=log_path,
            bf16=True,
            per_device_train_batch_size=15,
            dataloader_num_workers=18,
            max_steps=120000,
            lr_scheduler_type="cosine",
            learning_rate=2e-4,
            warmup_steps=1000,
            weight_decay=0.01,
            gradient_accumulation_steps=2,
            remove_unused_columns=False,
            logging_steps=1000,
            save_total_limit=2,
            save_strategy="steps",
            save_steps=10000,
            eval_strategy="steps",
            eval_steps=10000,
            load_best_model_at_end=True,
            report_to=None,
        ),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=partial(collate, tokenizer=tokenizer, n_points=256),
        processing_class=tokenizer,
        callbacks=[PrintToFileCallback()],
    )

    trainer.train()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--data-path", type=str, default="../data")
    parser.add_argument("--log-path", type=str, default="./work_dirs")
    parser.add_argument(
        "--checkpoint-path",
        default=QWEN_CHECKPOINT,
        help="Qwen base model or local snapshot (default: %(default)s)",
    )

    run(**vars(parser.parse_args()))
