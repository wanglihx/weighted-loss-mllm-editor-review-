import os
import torch
import torch.nn as nn

from torch.utils.data import Sampler

from transformers import Trainer
from transformers.trainer import (
    is_sagemaker_mp_enabled,
    get_parameter_names,
    has_length,
    ALL_LAYERNORM_LAYERS,
    logger,
)
from typing import List, Optional

from llava.constants import IMAGE_TOKEN_INDEX, IGNORE_INDEX


def expand_labels_for_image_tokens(input_ids, labels, logits_len, num_img_tokens=576):
    """
    Expand the unexpanded labels [B, L] to the model logits length [B, T].

    Fixes both errors identified by the editor (Round 3, Comment 1):

    1. Image-token positions are located in `input_ids` (where LLaVA keeps
       IMAGE_TOKEN_INDEX) instead of in `labels` (where LLaVA preprocessing
       has already masked the image token to IGNORE_INDEX). With the old
       code, `labels == IMAGE_TOKEN_INDEX` was always false, no offset was
       applied, and the answer labels were misaligned with the logits.

    2. The scatter is performed per row on a [B, T] tensor (dim=1), so the
       labels of sample b are written only into row b. With the old code, a
       flat [B*T] buffer was scattered with indices that lacked the
       `b * T` batch offset, writing the labels of all samples into the
       first row and leaving the other rows unsupervised.

    Parameters
    ----------
    input_ids : torch.LongTensor, shape [B, L]
        Token ids, where each <image> placeholder is IMAGE_TOKEN_INDEX.
    labels : torch.LongTensor, shape [B, L]
        Unexpanded labels, where image and instruction positions are
        IGNORE_INDEX and only the answer tokens carry supervision.
    logits_len : int
        T, the sequence length of model logits (= L + n_img * (num_img_tokens - 1)
        per sample).
    num_img_tokens : int
        Number of visual patches replacing one <image> token (576 for the
        current 336x336 vision configuration, 24x24 patches).

    Returns
    -------
    torch.LongTensor, shape [B, T]
        Expanded labels aligned with logits. Patch positions remain
        IGNORE_INDEX; answer tokens are shifted right by
        (num_img_tokens - 1) per preceding image token.
    """
    B, L = labels.shape
    T = logits_len

    is_img = (input_ids == IMAGE_TOKEN_INDEX).long()
    # For every position, the number of *preceding* image tokens times the
    # expansion delta gives the right shift (standard LLaVA expansion rule).
    offsets = (torch.cumsum(is_img, dim=1) - is_img) * (num_img_tokens - 1)
    src_pos = torch.arange(L, device=labels.device).unsqueeze(0).expand(B, L)
    tgt_pos = src_pos + offsets  # [B, L], strictly increasing per row

    if int(tgt_pos.max()) >= T:
        raise ValueError(
            f"Label expansion exceeds logits length: max position "
            f"{int(tgt_pos.max())} >= T={T}. Check num_img_tokens={num_img_tokens} "
            f"against the model's vision configuration."
        )

    expanded = torch.full(
        (B, T), IGNORE_INDEX, dtype=labels.dtype, device=labels.device
    )
    # Per-row scatter: row b receives only sample b's labels (no batch offset bug).
    expanded.scatter_(1, tgt_pos, labels)
    return expanded


def maybe_zero_3(param, ignore_status=False, name=None):
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
    if hasattr(param, "ds_id"):
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                print(name, 'no ignore status')
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param

def get_mm_adapter_state_maybe_zero_3(named_params, keys_to_match):
    to_return = {k: t for k, t in named_params if any(key_match in k for key_match in keys_to_match)}
    to_return = {k: maybe_zero_3(v, ignore_status=True, name=k).cpu() for k, v in to_return.items()}
    return to_return

def split_to_even_chunks(indices, lengths, num_chunks):
    """
    Split a list of indices into `chunks` chunks of roughly equal lengths.
    """

    if len(indices) % num_chunks != 0:
        return [indices[i::num_chunks] for i in range(num_chunks)]

    num_indices_per_chunk = len(indices) // num_chunks

    chunks = [[] for _ in range(num_chunks)]
    chunks_lengths = [0 for _ in range(num_chunks)]
    for index in indices:
        shortest_chunk = chunks_lengths.index(min(chunks_lengths))
        chunks[shortest_chunk].append(index)
        chunks_lengths[shortest_chunk] += lengths[index]
        if len(chunks[shortest_chunk]) == num_indices_per_chunk:
            chunks_lengths[shortest_chunk] = float("inf")

    return chunks

def get_modality_length_grouped_indices(lengths, batch_size, world_size, generator=None):
    # We need to use torch for the random part as a distributed sampler will set the random seed for torch.
    assert all(l != 0 for l in lengths), "Should not have zero length."
    if all(l > 0 for l in lengths) or all(l < 0 for l in lengths):
        # all samples are in the same modality
        return get_length_grouped_indices(lengths, batch_size, world_size, generator=generator)
    mm_indices, mm_lengths = zip(*[(i, l) for i, l in enumerate(lengths) if l > 0])
    lang_indices, lang_lengths = zip(*[(i, -l) for i, l in enumerate(lengths) if l < 0])

    mm_shuffle = [mm_indices[i] for i in get_length_grouped_indices(mm_lengths, batch_size, world_size, generator=None)]
    lang_shuffle = [lang_indices[i] for i in get_length_grouped_indices(lang_lengths, batch_size, world_size, generator=None)]
    megabatch_size = world_size * batch_size
    mm_megabatches = [mm_shuffle[i : i + megabatch_size] for i in range(0, len(mm_shuffle), megabatch_size)]
    lang_megabatches = [lang_shuffle[i : i + megabatch_size] for i in range(0, len(lang_shuffle), megabatch_size)]

    last_mm = mm_megabatches[-1]
    last_lang = lang_megabatches[-1]
    additional_batch = last_mm + last_lang
    megabatches = mm_megabatches[:-1] + lang_megabatches[:-1]
    megabatch_indices = torch.randperm(len(megabatches), generator=generator)
    megabatches = [megabatches[i] for i in megabatch_indices]

    if len(additional_batch) > 0:
        megabatches.append(sorted(additional_batch))

    return [i for megabatch in megabatches for i in megabatch]

def get_length_grouped_indices(lengths, batch_size, world_size, generator=None, merge=True):
    # We need to use torch for the random part as a distributed sampler will set the random seed for torch.
    indices = torch.randperm(len(lengths), generator=generator)
    megabatch_size = world_size * batch_size
    megabatches = [indices[i : i + megabatch_size].tolist() for i in range(0, len(lengths), megabatch_size)]
    megabatches = [sorted(megabatch, key=lambda i: lengths[i], reverse=True) for megabatch in megabatches]
    megabatches = [split_to_even_chunks(megabatch, lengths, world_size) for megabatch in megabatches]

    return [i for megabatch in megabatches for batch in megabatch for i in batch]

class LengthGroupedSampler(Sampler):
    r"""
    Sampler that samples indices in a way that groups together features of the dataset of roughly the same length while
    keeping a bit of randomness.
    """

    def __init__(
        self,
        batch_size: int,
        world_size: int,
        lengths: Optional[List[int]] = None,
        generator=None,
        group_by_modality: bool = False,
    ):
        if lengths is None:
            raise ValueError("Lengths must be provided.")

        self.batch_size = batch_size
        self.world_size = world_size
        self.lengths = lengths
        self.generator = generator
        self.group_by_modality = group_by_modality

    def __len__(self):
        return len(self.lengths)

    def __iter__(self):
        if self.group_by_modality:
            indices = get_modality_length_grouped_indices(self.lengths, self.batch_size, self.world_size, generator=self.generator)
        else:
            indices = get_length_grouped_indices(self.lengths, self.batch_size, self.world_size, generator=self.generator)
        return iter(indices)

class LLaVATrainer(Trainer):

    def __init__(self, *args, class_weights=None, num_img_tokens=576, **kwargs):
        super().__init__(*args, **kwargs)
        # Per-class weights based on the training distribution:
        # KL-0: 0.506, KL-1: 1.105, KL-2: 0.762, KL-3: 1.527, KL-4: 6.680
        self.class_weights = (
            list(class_weights)
            if class_weights is not None
            else [0.506, 1.105, 0.762, 1.527, 6.680]
        )
        self.num_img_tokens = num_img_tokens

    def compute_loss(self, model, inputs, return_outputs=False):
        """
        Per-sample class-weighted loss for LLaVA-Med (JMIR 12-11 revision v3).

        Fixes the two label-expansion errors reported by the editor
        (Round 3, Comment 1):
          * image tokens are located via input_ids, not labels;
          * expanded labels are scattered per batch row ([B, T], dim=1).

        Loss reduction: weighted token mean
            loss = sum(w_b * CE_t * mask_t) / sum(w_b * mask_t)
        which reduces *exactly* to the model's built-in loss
        (outputs.loss) when all class weights equal 1, providing the
        regression check requested by the editor.
        """
        class_labels = inputs.pop('class_labels', None)
        if class_labels is None:
            raise ValueError(
                "class_labels is missing from the batch. Weighted training "
                "requires the ground-truth KL grade of every image; refusing "
                "to fall back silently to the default loss."
            )

        outputs = model(**inputs)

        class_weights = torch.tensor(
            self.class_weights,
            device=outputs.logits.device,
            dtype=torch.float32
        )
        class_labels = class_labels.to(outputs.logits.device).long()

        if class_labels.numel() == 0 or not ((class_labels >= 0) & (class_labels < len(class_weights))).all():
            raise ValueError(
                f"class_labels out of range [0, {len(class_weights) - 1}]: "
                f"{class_labels.tolist()}"
            )

        labels = inputs['labels']
        input_ids = inputs['input_ids']
        logits = outputs.logits  # [B, T, V], T = expanded sequence length
        T = logits.size(1)

        # ---- Expand labels: each <image> token -> num_img_tokens patch tokens (all IGNORE_INDEX) ----
        expanded_labels = expand_labels_for_image_tokens(
            input_ids, labels, T, num_img_tokens=self.num_img_tokens
        )

        # ---- Shift and compute per-token CE ----
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = expanded_labels[..., 1:].contiguous()
        loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
        loss_per_token = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)).float(),
            shift_labels.view(-1)
        )
        loss_per_token = loss_per_token.view(shift_labels.shape)

        mask = (shift_labels != IGNORE_INDEX).float()
        w = class_weights[class_labels]  # [B]

        # ---- Weighted token mean ----
        numerator = (loss_per_token * mask * w.unsqueeze(1)).sum()
        denominator = (mask * w.unsqueeze(1)).sum().clamp(min=1)
        loss = numerator / denominator

        return (loss, outputs) if return_outputs else loss

    def _get_train_sampler(self) -> Optional[torch.utils.data.Sampler]:
        if self.train_dataset is None or not has_length(self.train_dataset):
            return None

        if self.args.group_by_modality_length:
            lengths = self.train_dataset.modality_lengths
            return LengthGroupedSampler(
                self.args.train_batch_size,
                world_size=self.args.world_size * self.args.gradient_accumulation_steps,
                lengths=lengths,
                group_by_modality=True,
            )
        else:
            return super()._get_train_sampler()

    def create_optimizer(self):
        """
        Setup the optimizer.

        We provide a reasonable default that works well. If you want to use something else, you can pass a tuple in the
        Trainer's init through `optimizers`, or subclass and override this method in a subclass.
        """
        if is_sagemaker_mp_enabled():
            return super().create_optimizer()

        opt_model = self.model

        if self.optimizer is None:
            decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
            decay_parameters = [name for name in decay_parameters if "bias" not in name]
            if self.args.mm_projector_lr is not None:
                projector_parameters = [name for name, _ in opt_model.named_parameters() if "mm_projector" in name]
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n in decay_parameters and n not in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n not in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n in decay_parameters and n in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                        "lr": self.args.mm_projector_lr,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n not in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                        "lr": self.args.mm_projector_lr,
                    },
                ]
            else:
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n in decay_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n not in decay_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                    },
                ]

            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)

            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
            if optimizer_cls.__name__ == "Adam8bit":
                import bitsandbytes

                manager = bitsandbytes.optim.GlobalOptimManager.get_instance()

                skipped = 0
                for module in opt_model.modules():
                    if isinstance(module, nn.Embedding):
                        skipped += sum({p.data_ptr(): p.numel() for p in module.parameters()}.values())
                        logger.info(f"skipped {module}: {skipped/2**20}M params")
                        manager.register_module_override(module, "weight", {"optim_bits": 32})
                        logger.debug(f"bitsandbytes: {manager.state_dict()['weight']}")

                logger.info(f"skipped: {skipped/2**20}M params")

        return self.optimizer

    def _save_checkpoint(self, model, trial, metrics=None):
        if getattr(self.args, 'tune_mm_mlp_adapter', False):
            from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
            checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"

            run_dir = self._get_output_dir(trial=trial)
            output_dir = os.path.join(run_dir, checkpoint_folder)

            # Only save Adapter
            keys_to_match = ['mm_projector', 'vision_resampler']
            if getattr(self.args, "use_im_start_end", False):
                keys_to_match.extend(['embed_tokens', 'embed_in'])

            weight_to_save = get_mm_adapter_state_maybe_zero_3(self.model.named_parameters(), keys_to_match)

            if self.args.local_rank == 0 or self.args.local_rank == -1:
                self.model.config.save_pretrained(output_dir)
                torch.save(weight_to_save, os.path.join(output_dir, f'mm_projector.bin'))
        else:
            super(LLaVATrainer, self)._save_checkpoint(model, trial, metrics)

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        if getattr(self.args, 'tune_mm_mlp_adapter', False):
            pass
        else:
            super(LLaVATrainer, self)._save(output_dir, state_dict)
