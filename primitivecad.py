import os
import re

import torch
from torch import nn
from torch.nn import CrossEntropyLoss

from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen2_vl.modeling_qwen2_vl import (
    Qwen2VLModel,
    Qwen2VLPreTrainedModel,
)

from pointnet_ptv3 import PTv3PointTokenEncoder


QWEN_CHECKPOINT = "Qwen/Qwen2-VL-2B-Instruct"
OPS = (
    "sketch",
    "extrude",
    "box",
    "cylinder",
)
OP_PATTERNS = tuple(re.compile(rf"\.{op}\s*\(") for op in OPS)


def collate(batch, tokenizer, n_points, eval=False):
    point_prefix = tokenizer.pad_token * (2 * n_points)
    prompts = []
    for sample in batch:
        messages = [{"role": "user", "content": "Generate cadquery code"}]
        if not eval:
            messages.append({"role": "assistant", "content": sample["answer"]})
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=eval
        )
        prompts.append(point_prefix + prompt)

    inputs = tokenizer(prompts, padding=True, return_tensors="pt")
    inputs["point_clouds"] = torch.stack(
        [torch.as_tensor(sample["point_cloud"]) for sample in batch]
    )
    inputs["point_cloud_1024"] = torch.stack(
        [torch.as_tensor(sample["point_cloud_1024"]) for sample in batch]
    )

    if eval:
        inputs["file_name"] = [sample["file_name"] for sample in batch]
    else:
        labels = torch.full_like(inputs["input_ids"], -100)
        for row, token_ids in enumerate(inputs["input_ids"].tolist()):
            for start, end in find_assistant_content_sublist_indexes(token_ids):
                labels[row, start + 2 : end + 1] = inputs["input_ids"][
                    row, start + 2 : end + 1
                ]
        inputs["labels"] = labels
        inputs["op_counts"] = torch.tensor(
            [
                [len(pattern.findall(sample["answer"])) for pattern in OP_PATTERNS]
                for sample in batch
            ],
            dtype=torch.float32,
        )

    return inputs


def find_assistant_content_sublist_indexes(token_ids):
    spans = []
    end = None
    for index in range(len(token_ids) - 1, -1, -1):
        if token_ids[index] == 151645:
            end = index
        elif (
            end is not None
            and token_ids[index] == 151644
            and token_ids[index + 1] == 77091
        ):
            spans.append((index, end))
    return spans[::-1]


class SoftOpLoss(nn.Module):
    def __init__(self, tokenizer):
        super().__init__()
        forms = (
            ".{}(",
            ").{}(",
            "().{}(",
            "\n.{}(",
            " {}(",
            "{}(",
            "\n{}(",
            ".{}",
            ").{}",
            "().{}",
            "\n.{}",
            "{}",
        )
        variants = []
        for op in OPS:
            sequences = (
                tuple(tokenizer.encode(form.format(op), add_special_tokens=False))
                for form in forms
            )
            variants.append(tuple(dict.fromkeys(filter(None, sequences))))

        token_ids = sorted(
            {token for group in variants for seq in group for token in seq}
        )
        self.register_buffer(
            "token_ids", torch.tensor(token_ids, dtype=torch.long), persistent=False
        )
        token_index = {token: index for index, token in enumerate(token_ids)}
        self.variants_per_op = 1 + max(map(len, variants))
        by_length = {}
        for op_index, group in enumerate(variants):
            for variant_index, seq in enumerate(group, start=1):
                sequences, positions = by_length.setdefault(len(seq), ([], []))
                sequences.append([token_index[token] for token in seq])
                positions.append(op_index * self.variants_per_op + variant_index)
        self.lengths = tuple(sorted(by_length))
        for length, (sequences, positions) in by_length.items():
            self.register_buffer(f"sequences_{length}", torch.tensor(sequences), persistent=False)
            self.register_buffer(f"positions_{length}", torch.tensor(positions), persistent=False)

    def forward(self, logits, mask, gt_counts):
        log_z = torch.cat(
            [chunk.logsumexp(dim=-1) for chunk in logits.split(512, dim=1)], dim=1
        )
        log_probs = logits.index_select(-1, self.token_ids) - log_z.unsqueeze(-1)
        variant_counts = log_probs.new_zeros((mask.shape[0], len(OPS) * self.variants_per_op))
        for length in self.lengths:
            width = mask.shape[1] - length + 1
            if width <= 0:
                continue
            sequences = getattr(self, f"sequences_{length}")
            positions = getattr(self, f"positions_{length}")
            valid = mask.unfold(1, length, 1).all(dim=-1)
            log_prob = sum(
                log_probs[:, offset : offset + width].index_select(-1, sequences[:, offset])
                for offset in range(length)
            )
            counts = log_prob.exp().masked_fill(~valid[..., None], 0).sum(dim=1)
            variant_counts = variant_counts.scatter(1, positions.expand(mask.shape[0], -1), counts)

        predicted = variant_counts.view(mask.shape[0], len(OPS), self.variants_per_op).max(dim=-1).values
        target = gt_counts.to(predicted)
        difference = ((target - predicted).square() + 1e-6).sqrt()
        total = target + predicted
        intersection = (0.5 * (total - difference)).sum(dim=-1)
        union = (0.5 * (total + difference)).sum(dim=-1)
        return (1.0 - intersection / (union + 1e-8)).mean()


class FourierEmbedder(nn.Module):
    def __init__(
        self,
        num_freqs=6,
        logspace=True,
        include_input=True,
        include_pi=True,
    ):
        super().__init__()

        if logspace:
            frequencies = 2.0 ** torch.arange(num_freqs, dtype=torch.float32)
        else:
            frequencies = torch.linspace(
                1.0, 2.0 ** (num_freqs - 1), num_freqs, dtype=torch.float32
            )

        if include_pi:
            frequencies *= torch.pi

        self.register_buffer("frequencies", frequencies, persistent=False)
        self.include_input = include_input

    def forward(self, x):
        embed = (x[..., None].contiguous() * self.frequencies).view(*x.shape[:-1], -1)
        if self.include_input:
            return torch.cat((x, embed.sin(), embed.cos()), dim=-1)
        return torch.cat((embed.sin(), embed.cos()), dim=-1)


class FourierPointEncoder(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.fourier_embedder = FourierEmbedder(num_freqs=8, include_pi=False)
        self.projection = nn.Linear(51, hidden_size)

    def forward(self, points):
        return self.projection(self.fourier_embedder(points[..., :3]))


class PrimitiveCAD(Qwen2VLPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]
    _keys_to_ignore_on_load_unexpected = [r"^visual\."]

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen2VLModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, self.vocab_size, bias=False)
        self.post_init()

        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            self.pointnet_encoder = PTv3PointTokenEncoder(
                hidden_size=config.hidden_size,
                grid_size=float(os.getenv("PTV3_GRID_SIZE", "0.04")),
                pt_out_dim=int(os.getenv("PTV3_OUT_DIM", "64")),
            )
            self.fourier_encoder = FourierPointEncoder(config.hidden_size)
        finally:
            torch.set_default_dtype(default_dtype)

        self.pointnet_encoder.backbone.requires_grad_(False).eval()
        self.soft_op_loss = None

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self.pointnet_encoder.backbone.eval()
        return self

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        cache_position=None,
        point_clouds=None,
        point_cloud_1024=None,
        op_counts=None,
    ):
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        if inputs_embeds is None:
            inputs_embeds = self.model.embed_tokens(input_ids)

            if past_key_values is None or past_key_values.get_seq_length() == 0:
                point_tokens = self.pointnet_encoder(point_cloud_1024)
                fourier_tokens = self.fourier_encoder(point_clouds.float())
                point_embeds = torch.cat((fourier_tokens, point_tokens), dim=1).to(
                    inputs_embeds
                )

                if attention_mask is None:
                    inputs_embeds[:, : point_embeds.shape[1]] = point_embeds
                else:
                    device = inputs_embeds.device
                    start = attention_mask.shape[1] - attention_mask.long().sum(dim=1)
                    rows = torch.arange(inputs_embeds.shape[0], device=device)[:, None]
                    offsets = torch.arange(point_embeds.shape[1], device=device)
                    inputs_embeds[rows, start.to(device)[:, None] + offsets] = (
                        point_embeds
                    )

        if attention_mask is not None:
            attention_mask = attention_mask.to(inputs_embeds.device)
            if position_ids is None and attention_mask.ndim == 2:
                position_ids = attention_mask.long().cumsum(dim=-1) - 1
                position_ids.masked_fill_(attention_mask == 0, 1)
                position_ids = position_ids[:, -inputs_embeds.shape[1] :]

        outputs = self.model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = ce_loss = op_loss = None
        if labels is not None:
            logits = logits.float()
            shift_logits = logits[..., :-1, :]
            shift_labels = labels[..., 1:].to(logits.device)
            ce_loss = CrossEntropyLoss()(
                shift_logits.reshape(-1, self.vocab_size), shift_labels.reshape(-1)
            )
            loss = ce_loss
            if self.soft_op_loss is not None and op_counts is not None:
                op_loss = self.soft_op_loss(
                    shift_logits, shift_labels.ne(-100), op_counts
                )
                loss = 0.2 * ce_loss + 0.8 * op_loss

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        output = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
        output.ce_loss = ce_loss
        output.op_loss = op_loss
        return output
