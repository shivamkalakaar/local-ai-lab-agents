"""LoRA fine-tuning of Gemma 4 31B on the tokenized S8 set (Unsloth model, Hugging Face Trainer).

    python -m posttrain.train --model <unsloth bnb-4bit snapshot> --data <tokenized dir> --out <dir> \\
        [--max-steps 10] [--epochs 2] [--lr 1e-4] [--r 16] [--alpha 32] [--grad-accum 16] [--save-epochs]
        [--stop-after-seconds S] [--resume]

Settings from the S8 plan (S8-training-stack.md): LoRA on all language-model linear layers (vision frozen), r 16,
alpha 32, LR 1e-4, cosine schedule with 5% warmup, gradient clipping 1.0, one example per device step, loss on the
answer only (labels are -100 on the prompt), no packing. The untrained adapter is saved first (adapter-step0) as a
control: served on the base model it must reproduce the base model's outputs exactly. Metrics go to metrics.jsonl.

Long runs go in chunks: --stop-after-seconds saves a checkpoint and stops cleanly, and --resume continues from the
newest checkpoint (optimizer, schedule, data order and step restored). --save-epochs keeps a checkpoint at the end of
each epoch; these are the candidates for selection by dev F1. summary.json is written only when training is complete.
"""
import argparse
import inspect
import json
import os
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--save-steps", type=int, default=0, help="0: save only at the end")
    p.add_argument("--eval-steps", type=int, default=0, help="0: no validation loss")
    p.add_argument("--save-epochs", action="store_true", help="checkpoint and validation loss at each epoch end")
    p.add_argument("--stop-after-seconds", type=float, default=0, help="save and stop after this long (chunked runs)")
    p.add_argument("--resume", action="store_true", help="continue from the newest checkpoint in --out, if any")
    p.add_argument("--max-length", type=int, default=16384)
    p.add_argument("--longest-first", action="store_true", help="feasibility test: peak memory in the first steps")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    from unsloth import FastModel  # imported before transformers so its patches apply
    import torch
    from datasets import load_from_disk
    from transformers import Trainer, TrainerCallback, TrainingArguments

    args.out.mkdir(parents=True, exist_ok=True)
    world = int(os.environ.get("WORLD_SIZE", 1))  # >1 under torchrun: one full model copy per GPU (DDP)
    placement = dict(device_map={"": int(os.environ["LOCAL_RANK"])}) if world > 1 else {}
    model, processor = FastModel.from_pretrained(args.model, max_seq_length=args.max_length, load_in_4bit=True,
                                                 full_finetuning=False, **placement)
    model = FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True,
                                     finetune_attention_modules=True, finetune_mlp_modules=True, r=args.r,
                                     lora_alpha=args.alpha, lora_dropout=0, bias="none", random_state=args.seed,
                                     use_gradient_checkpointing="unsloth")
    if int(os.environ.get("RANK", 0)) == 0 and not (args.out / "adapter-step0").exists():
        model.save_pretrained(str(args.out / "adapter-step0"))
    tokenizer = getattr(processor, "tokenizer", processor)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    forward = inspect.signature(model.get_base_model().forward).parameters
    zero_types = [name for name in ("token_type_ids", "mm_token_type_ids") if name in forward]

    data = load_from_disk(str(args.data))
    keep = ["input_ids", "labels"]
    train = data["train"].remove_columns([c for c in data["train"].column_names if c not in keep])
    if args.longest_first:
        order = sorted(range(len(train)), key=lambda i: -len(train[i]["input_ids"]))
        train = train.select(order)
    val = data["val"].remove_columns([c for c in data["val"].column_names if c not in keep]) \
        if (args.eval_steps or args.save_epochs) and "val" in data else None

    def collate(batch):
        width = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), width), pad, dtype=torch.long)
        labels = torch.full((len(batch), width), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n], labels[i, :n], mask[i, :n] = torch.tensor(b["input_ids"]), torch.tensor(b["labels"]), 1
        out = dict(input_ids=ids, labels=labels, attention_mask=mask)
        for name in zero_types:
            out[name] = torch.zeros_like(ids)
        return out

    log = open(args.out / "metrics.jsonl", "a")

    class Metrics(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **kw):
            row = dict(step=state.global_step, epoch=state.epoch, time=time.time())
            row.update(logs or {})  # the trainer's logs carry their own epoch value
            row["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
            log.write(json.dumps(row) + "\n")
            log.flush()

    class Deadline(TrainerCallback):
        def __init__(self):
            self.start = time.time()

        def on_step_end(self, a, state, control, **kw):
            if args.stop_after_seconds and time.time() - self.start > args.stop_after_seconds:
                control.should_save = True
                control.should_training_stop = True

    targs = TrainingArguments(
        output_dir=str(args.out), per_device_train_batch_size=1, gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=0.05, max_grad_norm=1.0, optim="adamw_8bit", bf16=True, logging_steps=1,
        save_strategy="epoch" if args.save_epochs else ("steps" if args.save_steps else "no"),
        save_steps=args.save_steps or 500,
        eval_strategy="no" if val is None else ("epoch" if args.save_epochs else "steps"),
        eval_steps=args.eval_steps or None,
        per_device_eval_batch_size=1, report_to="none", seed=args.seed, remove_unused_columns=False,
        dataloader_num_workers=0, ddp_find_unused_parameters=False if world > 1 else None)
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=val, data_collator=collate,
                      callbacks=[Metrics(), Deadline()])
    if args.longest_first:
        trainer._get_train_sampler = lambda *a, **k: torch.utils.data.SequentialSampler(train)
    start = time.time()
    resume = args.resume and any(args.out.glob("checkpoint-*"))
    result = trainer.train(resume_from_checkpoint=True if resume else None)
    if not trainer.is_world_process_zero():
        return
    if trainer.state.global_step < trainer.state.max_steps:
        print(json.dumps(dict(stopped_at_step=trainer.state.global_step, max_steps=trainer.state.max_steps)))
        return
    model.save_pretrained(str(args.out / "adapter"))
    summary = dict(steps=result.global_step, train_loss=result.training_loss, seconds=time.time() - start,
                   peak_gb=torch.cuda.max_memory_allocated() / 2**30, examples=len(train),
                   dataset_tokens=sum(len(x) for x in train["input_ids"]), args={k: str(v) for k, v in vars(args).items()},
                   gpus=torch.cuda.device_count(), device=torch.cuda.get_device_name(0),
                   zero_type_inputs=zero_types, world_size=world)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
