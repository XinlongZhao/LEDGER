"""
Full-parameter SFT training for efficiency audit model.

Base model: Qwen3-8B (configurable)
Data format: JSONL with {input, output, ...} or {messages: [...]}
Framework: Hugging Face Transformers + DeepSpeed

Usage from the LEDGER directory:
    deepspeed --num_gpus 8 train/train_sft.py \
        --model MODEL_ID --train-file outputs/train_sft.jsonl \
        --output-dir outputs/model --deepspeed train/ds_config_zero3.json \
        --batch-size 1 --grad-accum 16 --epochs 2 --lr 1e-5 \
        --max-length 12288

Add --loss-weighting for the report-weighted training configuration.
"""

import argparse
import json
import logging
import os

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

REPORT_WEIGHT = 2.0


def find_assistant_content_range(input_ids, tokenizer):
    """Find token range of assistant content (what the model should learn).

    Returns (start, end) where:
      - start: first token of assistant content (after <|im_start|>assistant\n)
      - end: the <|im_end|> token at the end of assistant turn (inclusive)

    Returns (0, 0) if assistant turn is not found (e.g., truncated away),
    which causes all labels to be -100 (no loss for this sample).

    For Qwen3, the template produces:
      ... <|im_start|>assistant\n <think>\n\n</think>\n\n CONTENT <|im_end|>\n
    We include <think>...</think> and content in the loss, but NOT the
    <|im_start|>assistant\n prefix or the trailing \n after <|im_end|>.
    """
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assistant_token_id = tokenizer.encode("assistant", add_special_tokens=False)[0]

    ids = input_ids.tolist() if isinstance(input_ids, torch.Tensor) else input_ids

    # Find <|im_start|> followed by "assistant" — this is the assistant turn header
    assistant_header_pos = None
    for i in range(len(ids) - 1):
        if ids[i] == im_start_id and ids[i + 1] == assistant_token_id:
            assistant_header_pos = i
            break  # take the first (and normally only) assistant turn

    if assistant_header_pos is None:
        # Assistant turn was truncated away — skip this sample
        return 0, 0

    # Header is: <|im_start|>(pos) assistant(pos+1) \n(pos+2)
    # Content starts at pos+3. But the newline token may be \n (198) or \n\n (271),
    # so we skip exactly: im_start, assistant, then one whitespace token.
    content_start = assistant_header_pos + 2  # skip <|im_start|> and "assistant"
    if content_start < len(ids):
        content_start += 1  # skip the newline token (whatever form)
    if content_start >= len(ids):
        return 0, 0

    # Find the <|im_end|> that closes the assistant turn
    content_end = len(ids)  # default: truncated, include everything to end
    for i in range(len(ids) - 1, assistant_header_pos, -1):
        if ids[i] == im_end_id:
            content_end = i + 1  # include <|im_end|> in loss
            break

    return content_start, content_end


def _find_report_tag(ids, tokenizer, tag_suffix, start, end):
    """Find <report> or </report> by locating the 'report' token whose
    predecessor decodes to a string ending with ``tag_suffix`` ('``<``' or
    '``</``').

    Tokenizers merge punctuation with angle brackets unpredictably
    (e.g. ``。</`` → single token), so a fixed-prefix match is fragile.
    Matching on the decoded text of the preceding token is robust.

    Returns (tag_start, tag_close) — tag_start is the index of the
    predecessor token, tag_close is one past the '>' / '>\\n' token that
    closes the tag.  Returns (-1, -1) if not found.
    """
    report_id = tokenizer.encode("report", add_special_tokens=False)[0]
    for i in range(start + 1, end):
        if ids[i] != report_id:
            continue
        prev_decoded = tokenizer.decode([ids[i - 1]])
        if not prev_decoded.endswith(tag_suffix):
            continue
        gt_pos = i + 1
        tag_close = gt_pos + 1 if gt_pos < end else end
        return i - 1, tag_close
    return -1, -1


def build_loss_weights(input_ids, tokenizer, content_start, content_end):
    """Build per-token loss weights: 1.0 for analysis, REPORT_WEIGHT for report region."""
    ids = input_ids.tolist() if isinstance(input_ids, torch.Tensor) else input_ids
    weights = torch.ones(len(ids), dtype=torch.float32)

    r_start, _ = _find_report_tag(ids, tokenizer, "<", content_start, content_end)
    r_end_start, r_end_close = _find_report_tag(ids, tokenizer, "</", content_start, content_end)

    if r_start != -1:
        region_end = min(r_end_close, content_end) if r_end_start != -1 else content_end
        weights[r_start:region_end] = REPORT_WEIGHT

    return weights


class AuditSFTDataset(Dataset):
    """SFT dataset with correct label masking and optional loss weighting.

    Supports two data formats:
      1. {messages: [{role, content}, ...]}  — used directly
      2. {input, output, ...}               — converted to messages using system_prompt
    """

    def __init__(self, data_path, tokenizer, max_length=12288,
                 system_prompt=None, loss_weighting=False):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.system_prompt = system_prompt
        self.loss_weighting = loss_weighting
        self.records = []

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.records.append(json.loads(line))

        logger.info("Loaded %d training records (max_length=%d, loss_weighting=%s)",
                     len(self.records), max_length, loss_weighting)

    def _to_messages(self, record):
        if "messages" in record:
            return record["messages"]
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": record["input"]})
        messages.append({"role": "assistant", "content": record["output"]})
        return messages

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        messages = self._to_messages(record)

        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

        tokenized = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = tokenized["input_ids"].squeeze(0)
        attention_mask = tokenized["attention_mask"].squeeze(0)

        # Build labels: only compute loss on assistant content
        labels = torch.full_like(input_ids, -100)
        content_start, content_end = find_assistant_content_range(input_ids, self.tokenizer)
        labels[content_start:content_end] = input_ids[content_start:content_end]

        result = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

        if self.loss_weighting:
            loss_weights = build_loss_weights(
                input_ids, self.tokenizer, content_start, content_end
            )
            result["loss_weights"] = loss_weights

        return result


class WeightedLossDataCollator(DataCollatorForSeq2Seq):
    """Extends DataCollatorForSeq2Seq to handle loss_weights field."""

    def __call__(self, features, return_tensors=None):
        has_weights = "loss_weights" in features[0]
        loss_weights_list = None
        if has_weights:
            loss_weights_list = [f.pop("loss_weights") for f in features]

        batch = super().__call__(features, return_tensors=return_tensors)

        if has_weights and loss_weights_list is not None:
            max_len = batch["input_ids"].shape[1]
            padded_weights = torch.zeros(len(loss_weights_list), max_len)
            for i, w in enumerate(loss_weights_list):
                padded_weights[i, :len(w)] = w
            batch["loss_weights"] = padded_weights

        return batch


class WeightedSFTTrainer(Trainer):
    """Trainer with per-token loss weighting for <report> region emphasis."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        loss_weights = inputs.pop("loss_weights", None)

        outputs = model(**inputs)

        if loss_weights is None:
            loss = outputs.loss
        else:
            logits = outputs.logits
            labels = inputs["labels"]

            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            shift_weights = loss_weights[..., 1:].contiguous().to(shift_logits.device)

            loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
            flat_logits = shift_logits.view(-1, shift_logits.size(-1))
            flat_labels = shift_labels.view(-1)
            flat_loss = loss_fct(flat_logits, flat_labels)

            mask = (shift_labels != -100).float().to(flat_loss.device)
            flat_mask = mask.view(-1)
            flat_weights = shift_weights.view(-1)

            weighted_loss = flat_loss * flat_mask * flat_weights
            loss = weighted_loss.sum() / (flat_mask * flat_weights).sum().clamp(min=1.0)

        return (loss, outputs) if return_outputs else loss


def main():
    parser = argparse.ArgumentParser(description="Full-param SFT training")
    parser.add_argument("--model", required=True, help="Base model ID or local directory")
    parser.add_argument("--train-file", required=True, help="Path to training JSONL")
    parser.add_argument("--output-dir", default="./checkpoints/full_sft")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device batch size")
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=12288)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--deepspeed", default=None, help="DeepSpeed config file")
    parser.add_argument("--loss-weighting", action="store_true", default=False,
                        help="Enable per-token loss weighting (report region 2x)")
    parser.add_argument("--system-prompt", default=None,
                        help="Path to .py file containing system prompt variable")
    parser.add_argument("--local_rank", type=int, default=-1)
    args = parser.parse_args()

    # Load system prompt if specified
    system_prompt = None
    if args.system_prompt:
        import importlib.util
        spec = importlib.util.spec_from_file_location("prompt_module", args.system_prompt)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        system_prompt = mod.ENHANCED_SYSTEM_PROMPT
        logger.info("Loaded system prompt from %s (%d chars)", args.system_prompt, len(system_prompt))

    logger.info("Loading tokenizer: %s", args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    logger.info("Loading model: %s", args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    logger.info("Gradient checkpointing enabled")

    logger.info("Loading dataset: %s", args.train_file)
    dataset = AuditSFTDataset(
        args.train_file, tokenizer,
        max_length=args.max_length,
        system_prompt=system_prompt,
        loss_weighting=args.loss_weighting,
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        bf16=args.bf16,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=3,
        gradient_checkpointing=True,
        dataloader_num_workers=4,
        remove_unused_columns=False,
        deepspeed=args.deepspeed,
        report_to="none",
    )

    if args.loss_weighting:
        data_collator = WeightedLossDataCollator(
            tokenizer=tokenizer, padding=True, return_tensors="pt",
        )
        trainer_cls = WeightedSFTTrainer
    else:
        data_collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer, padding=True, return_tensors="pt",
        )
        trainer_cls = Trainer

    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    logger.info("Starting training (loss_weighting=%s)...", args.loss_weighting)
    trainer.train()

    logger.info("Saving final model to %s", args.output_dir)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    logger.info("Done!")


if __name__ == "__main__":
    main()
