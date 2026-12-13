"""
verify_loss.py — Verification of the corrected per-sample weighted loss
(JMIR-12-11 revision, Round 3 Comment 1).

Part 1 (pure tensor unit test, no model / no GPU):
    Verifies `expand_labels_for_image_tokens`:
      * image-patch positions stay IGNORE_INDEX;
      * answer tokens are shifted right by num_img_tokens - 1 = 575;
      * each batch row keeps only its own labels (no cross-row mixing);
      * both rows retain a positive number of supervised tokens.

Part 2 (model regression check, requires the LLaVA environment + GPU):
    Builds a two-image batch (one KL-1, one KL-4 sample) and asserts that,
    with all class weights set to 1, the loss computed by the corrected
    trainer equals the model's built-in loss `outputs.loss` (relative
    error < tolerance). This is the exact regression check requested by
    the editor: the weighted loss must reproduce the standard model loss
    when all class weights equal 1.

Usage:
    # Part 1 only
    python verify_loss.py --part1

    # Part 2
    python verify_loss.py --part2 \
        --model_name_or_path /path/to/llava-med-v1.5-mistral-7b \
        --data_json /path/to/grading_dataset5778.json \
        --image_folder /path/to/kneeKL299 \
        [--vision_tower /path/to/clip-oa] \
        [--tolerance 1e-5]

Run inside the LLaVA environment with PYTHONPATH pointing at the LLaVA
repository whose `llava/train/llava_trainer.py` has been replaced by the
corrected trainer.
"""

import argparse
import copy
import json
import sys

import torch


def part1():
    from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX
    from llava.train.llava_trainer import expand_labels_for_image_tokens

    N_IMG = 576
    L = 10  # 1 <image> + 4 instruction tokens + 5 answer tokens
    B = 2
    SHIFT = N_IMG - 1      # 575
    ANS_SRC = 5            # answer starts at source position 5
    ANS_EXP = ANS_SRC + SHIFT  # 580 after expansion

    # token ids: answer tokens for KL-1 and KL-4 differ only in the digit
    ans1 = torch.tensor([101, 102, 103, 104, 301])  # ... Grade 1
    ans4 = torch.tensor([101, 102, 103, 104, 304])  # ... Grade 4

    input_ids = torch.zeros(B, L, dtype=torch.long)
    input_ids[:, 0] = IMAGE_TOKEN_INDEX          # <image> at position 0
    input_ids[:, 1:5] = 7                        # instruction tokens
    input_ids[0, 5:] = ans1
    input_ids[1, 5:] = ans4

    # LLaVA preprocessing masks <image> and instruction in labels
    labels = input_ids.clone()
    labels[:, :5] = IGNORE_INDEX                 # image + instruction masked

    T = L + (N_IMG - 1)
    expanded = expand_labels_for_image_tokens(input_ids, labels, T, N_IMG)

    ok = True

    def check(cond, msg):
        nonlocal ok
        status = "PASS" if cond else "FAIL"
        print(f"  [{status}] {msg}")
        ok = ok and cond

    check(expanded.shape == (B, T),
          f"expanded shape is [B, T] = [{B}, {T}] (got {tuple(expanded.shape)})")

    # image patch region [0, 576) must be entirely IGNORE_INDEX in both rows
    check((expanded[:, :N_IMG] == IGNORE_INDEX).all(),
          "all patch positions are IGNORE_INDEX in both rows")

    # answer tokens shifted right by 575: row 0 restores the KL-1 answer
    check(torch.equal(expanded[0, ANS_EXP : ANS_EXP + 5], ans1),
          f"row 0 restores the KL-1 answer at [{ANS_EXP}, {ANS_EXP + 5}) after the shift")
    check(torch.equal(expanded[1, ANS_EXP : ANS_EXP + 5], ans4),
          f"row 1 restores the KL-4 answer at [{ANS_EXP}, {ANS_EXP + 5}) after the shift")

    # no cross-row mixing: row 0's answer digits differ from row 1's
    check(not torch.equal(expanded[0, ANS_EXP : ANS_EXP + 5], expanded[1, ANS_EXP : ANS_EXP + 5]),
          "row 0 and row 1 keep their own labels (no cross-row mixing)")

    n_valid_0 = int((expanded[0] != IGNORE_INDEX).sum())
    n_valid_1 = int((expanded[1] != IGNORE_INDEX).sum())
    check(n_valid_0 > 0 and n_valid_1 > 0,
          f"both rows have supervised tokens (row0={n_valid_0}, row1={n_valid_1})")

    # instruction tokens stay masked after the shift
    check((expanded[:, N_IMG:ANS_EXP] == IGNORE_INDEX).all(),
          f"instruction span [{N_IMG}, {ANS_EXP}) remains IGNORE_INDEX in both rows")

    # sanity: nothing beyond the answer span (padding region)
    tail_0 = expanded[0, ANS_EXP + 5:]
    tail_1 = expanded[1, ANS_EXP + 5:]
    check((tail_0 == IGNORE_INDEX).all() and (tail_1 == IGNORE_INDEX).all(),
          "no stray labels beyond the answer span")

    print("Part 1 result:", "ALL PASS" if ok else "FAILED")
    return ok


def part2(args):
    from llava import conversation as conversation_lib
    from llava.constants import IGNORE_INDEX
    from llava.model import LlavaMistralForCausalLM
    from llava.train.llava_trainer import LLaVATrainer, expand_labels_for_image_tokens
    from transformers import AutoTokenizer, CLIPImageProcessor, TrainingArguments
    from PIL import Image

    conversation_lib.default_conversation = conversation_lib.conv_templates["v1"]

    print(f"Loading model from {args.model_name_or_path} ...")
    model = LlavaMistralForCausalLM.from_pretrained(
        args.model_name_or_path, torch_dtype=torch.float32, low_cpu_mem_usage=True
    )
    if args.vision_tower is not None:
        # replace the vision tower, matching the training pipeline
        from llava.model.llava_arch import ModelArguments
        model_args = ModelArguments(vision_tower=args.vision_tower)
        model.get_model().initialize_vision_modules(model_args=model_args, fsdp=None)
        print(f"Vision tower replaced with {args.vision_tower}")
    model.to(args.device)
    model.eval()

    # explicitly load the delay-loaded vision tower and move it to the device
    # (this LLaVA fork delays the tower, so it must be loaded like the
    # training pipeline does via initialize_vision_modules)
    vision_tower = model.get_vision_tower()
    if not getattr(vision_tower, 'is_loaded', False):
        vision_tower.load_model()
    vision_tower.to(device=args.device, dtype=torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=False)

    # Find one KL-1 and one KL-4 sample in the dataset JSON.
    with open(args.data_json, encoding="utf-8-sig") as f:
        data = json.load(f)
    samples = {}
    for item in data:
        grade = int(item["image"].split("/")[0])
        if grade in (1, 4) and grade not in samples:
            samples[grade] = item
        if len(samples) == 2:
            break
    if len(samples) != 2:
        raise RuntimeError("Could not find KL-1 and KL-4 samples in the dataset JSON")

    # --- preprocess one sample exactly as the training pipeline does ---
    from llava.train.train import preprocess

    def build_sample(item, image_folder):
        conv = item["conversations"]
        sources = [[{"from": conv[0]["from"], "value": conv[0]["value"]},
                    {"from": conv[1]["from"], "value": conv[1]["value"]}]]
        data_dict = preprocess(sources, tokenizer, has_image=True)
        input_ids = data_dict["input_ids"][0]
        target = data_dict["labels"][0]

        img_path = args.image_folder.rstrip("/") + "/" + item["image"]
        image = Image.open(img_path).convert("RGB")
        # the tower is delay-loaded in this LLaVA fork, so build the
        # processor directly from the tower path in the config
        processor = CLIPImageProcessor.from_pretrained(model.config.mm_vision_tower)
        if getattr(model.config, "image_aspect_ratio", None) == "pad":
            # expand to square, matching the training pipeline
            w, h = image.size
            if w != h:
                side = max(w, h)
                bg = tuple(int(x * 255) for x in processor.image_mean)
                canvas = Image.new(image.mode, (side, side), bg)
                canvas.paste(image, ((side - w) // 2, (side - h) // 2))
                image = canvas
        pixel = processor.preprocess(image, return_tensors="pt")["pixel_values"][0]
        return {"input_ids": input_ids, "labels": target, "pixel": pixel}

    s1 = build_sample(samples[1], args.image_folder)
    s4 = build_sample(samples[4], args.image_folder)
    print(f"KL-1 sample: {samples[1]['image']}")
    print(f"KL-4 sample: {samples[4]['image']}")

    # --- assemble a two-image batch ---
    L = max(len(s1["input_ids"]), len(s4["input_ids"]))
    input_ids = torch.full((2, L), tokenizer.pad_token_id, dtype=torch.long)
    labels = torch.full((2, L), IGNORE_INDEX, dtype=torch.long)
    input_ids[0, : len(s1["input_ids"])] = s1["input_ids"]
    input_ids[1, : len(s4["input_ids"])] = s4["input_ids"]
    labels[0, : len(s1["labels"])] = s1["labels"]
    labels[1, : len(s4["labels"])] = s4["labels"]
    attention_mask = input_ids.ne(tokenizer.pad_token_id)
    images = torch.stack([s1["pixel"], s4["pixel"]]).to(args.device)

    batch = dict(
        input_ids=input_ids.to(args.device),
        labels=labels.to(args.device),
        attention_mask=attention_mask.to(args.device),
        images=images,
    )

    # --- built-in standard loss (reference) ---
    with torch.no_grad():
        outputs = model(**batch)
    std_loss = outputs.loss.item()
    print(f"Model built-in loss (reference): {std_loss:.8f}")

    # --- manual recomputation of the corrected loss with w=1 ---
    with torch.no_grad():
        expanded = expand_labels_for_image_tokens(
            input_ids.to(args.device), labels.to(args.device),
            outputs.logits.size(1), num_img_tokens=576,
        )
        shift_logits = outputs.logits[..., :-1, :].contiguous()
        shift_labels = expanded[..., 1:].contiguous()
        ce = torch.nn.CrossEntropyLoss(reduction="none")(
            shift_logits.view(-1, shift_logits.size(-1)).float(),
            shift_labels.view(-1),
        ).view(shift_labels.shape)
        mask = (shift_labels != IGNORE_INDEX).float()
        manual_loss = (ce * mask).sum() / mask.sum().clamp(min=1)
    manual_loss = manual_loss.item()
    print(f"Manual recomputation (w=1):     {manual_loss:.8f}")

    rel_err = abs(manual_loss - std_loss) / abs(std_loss)
    print(f"Relative error: {rel_err:.3e} (tolerance {args.tolerance})")
    if rel_err >= args.tolerance:
        print("FAIL: manual recomputation does not reproduce the standard loss")
        return False

    # --- corrected trainer end-to-end check (w=1) ---
    trainer = LLaVATrainer(
        model=model,
        args=TrainingArguments(output_dir="/tmp/verify_loss_tmp", report_to=[]),
        class_weights=[1.0] * 5,
    )
    inputs_with_labels = dict(batch)
    inputs_with_labels["class_labels"] = torch.tensor([1, 4], device=args.device)
    trainer_loss = trainer.compute_loss(model, copy.deepcopy(inputs_with_labels))
    trainer_loss = trainer_loss.item()
    print(f"Corrected trainer loss (w=1):   {trainer_loss:.8f}")

    rel_err2 = abs(trainer_loss - std_loss) / abs(std_loss)
    print(f"Relative error: {rel_err2:.3e} (tolerance {args.tolerance})")
    if rel_err2 >= args.tolerance:
        print("FAIL: corrected trainer does not reproduce the standard loss at w=1")
        return False

    # --- quick sanity: weighted mean differs from per-sample mean, and class
    #     weights actually change the loss ---
    trainer.class_weights = [0.506, 1.105, 0.762, 1.527, 6.680]
    wl = trainer.compute_loss(model, copy.deepcopy(inputs_with_labels)).item()
    print(f"Corrected trainer loss (w=paper): {wl:.8f}")
    if abs(wl - std_loss) < 1e-8:
        print("FAIL: class weights had no effect on the loss")
        return False

    print("Part 2 result: ALL PASS")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part1", action="store_true", help="run the pure-tensor unit test")
    parser.add_argument("--part2", action="store_true", help="run the model regression check")
    parser.add_argument("--model_name_or_path", type=str, default=None)
    parser.add_argument("--data_json", type=str, default=None)
    parser.add_argument("--image_folder", type=str, default=None)
    parser.add_argument("--vision_tower", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args()

    results = []
    if args.part1 or (not args.part1 and not args.part2):
        results.append(part1())
    if args.part2:
        required = ["model_name_or_path", "data_json", "image_folder"]
        missing = [k for k in required if getattr(args, k) is None]
        if missing:
            print("Part 2 requires: " + ", ".join("--" + m for m in missing))
            sys.exit(2)
        results.append(part2(args))

    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
