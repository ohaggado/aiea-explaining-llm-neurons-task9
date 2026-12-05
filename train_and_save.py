"""
Step 1 of Task 9: rebuild the Task 8 classifier and SAVE it.

Task 8's finetune.py used save_strategy="no" and never called save_model(),
so the fine-tuned weights were not kept after that job ended. This script
uses the exact Task 8 recipe (Qwen3-0.6B, LoRA r=16, 100k SNLI pairs, 1 epoch,
seed 0), then merges LoRA into the base weights and saves a normal
Hugging Face model folder that extract_acts.py can load.

If the output folder already exists, it does nothing.
"""
import argparse
import json
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

MODEL = "Qwen/Qwen3-0.6B"
LABELS = ["entailment", "neutral", "contradiction"]  # SNLI label ids 0, 1, 2

parser = argparse.ArgumentParser()
parser.add_argument("--out_dir", default="/data/task9/qwen-snli-merged")
parser.add_argument("--train_size", type=int, default=100_000)
parser.add_argument("--epochs", type=float, default=1)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--model", default=MODEL)
args = parser.parse_args()

if os.path.exists(os.path.join(args.out_dir, "config.json")):
    print(f"Fine-tuned model already saved at {args.out_dir}, skipping training.")
    raise SystemExit(0)

snli = load_dataset("stanfordnlp/snli")
train = snli["train"].filter(lambda ex: ex["label"] != -1)
dev = snli["validation"].filter(lambda ex: ex["label"] != -1)
train = train.shuffle(seed=0).select(range(min(args.train_size, len(train))))
print(f"train {len(train)}  dev {len(dev)}")

tokenizer = AutoTokenizer.from_pretrained(args.model)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForSequenceClassification.from_pretrained(
    args.model,
    num_labels=3,
    id2label=dict(enumerate(LABELS)),
    label2id={l: i for i, l in enumerate(LABELS)},
    dtype=torch.float32,
    use_kernels=False,
)
model.config.pad_token_id = tokenizer.pad_token_id


def tokenize(batch):
    texts = [f"Premise: {p}\nHypothesis: {h}\nRelation:"
             for p, h in zip(batch["premise"], batch["hypothesis"])]
    enc = tokenizer(texts, truncation=True, max_length=128)
    enc["labels"] = batch["label"]
    return enc


cols = ["premise", "hypothesis", "label"]
train_tok = train.map(tokenize, batched=True, remove_columns=cols)
dev_tok = dev.map(tokenize, batched=True, remove_columns=cols)

lora = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    modules_to_save=["score"],
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()


def compute_metrics(ev):
    logits, y = ev
    return {"accuracy": float((logits.argmax(-1) == y).mean())}


use_gpu = torch.cuda.is_available()
training_args = TrainingArguments(
    output_dir="out",
    num_train_epochs=args.epochs,
    learning_rate=2e-4,
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size * 2,
    warmup_steps=100,
    lr_scheduler_type="cosine",
    bf16=use_gpu and torch.cuda.is_bf16_supported(),
    fp16=use_gpu and not torch.cuda.is_bf16_supported(),
    logging_steps=50,
    eval_strategy="steps",
    eval_steps=500,
    save_strategy="no",
    report_to="none",
    seed=0,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tok,
    eval_dataset=dev_tok.select(range(min(1000, len(dev_tok)))),
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
)
trainer.train()

dev_out = trainer.predict(dev_tok)
dev_acc = float((dev_out.predictions.argmax(-1) == dev_out.label_ids).mean())
print(f"dev accuracy: {dev_acc:.4f}")

# Fold the LoRA matrices into the base weights so the saved model is a plain
# Qwen classifier: model.model.layers[i].mlp.down_proj etc. are real modules again.
merged = model.merge_and_unload()
os.makedirs(args.out_dir, exist_ok=True)
merged.save_pretrained(args.out_dir)
tokenizer.save_pretrained(args.out_dir)
with open(os.path.join(args.out_dir, "train_results.json"), "w") as f:
    json.dump({"base_model": args.model, "method": "LoRA r=16 (merged)",
               "train_examples": len(train), "dev_accuracy": dev_acc,
               "gpu": torch.cuda.get_device_name(0) if use_gpu else "cpu"}, f, indent=2)
print(f"Saved merged model to {args.out_dir}")
