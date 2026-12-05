"""
Step 2 of Task 9: hook the penultimate MLP layer of the fine-tuned Qwen
classifier and record its neuron activations on SNLI dev.

Which layer?
  Qwen3-0.6B = 28 decoder layers -> final RMSNorm -> `score` (the 3-way head
  from Task 8). The last layer BEFORE the classification head is therefore the
  MLP of the last decoder layer: model.model.layers[-1].mlp.
  We do not touch the attention block (self_attn).

Which neurons?
  Qwen's MLP is SwiGLU:  down_proj( act(gate_proj(x)) * up_proj(x) ).
  The neurons are the 3072 values act(gate_proj(x)) * up_proj(x), i.e. the
  input to down_proj. A forward PRE-hook on down_proj gives exactly those.

Which token?
  The classification head reads the hidden state of the last real token, so
  we record the neurons at that same position: one 3072-dim vector per
  premise/hypothesis pair, just like Bowman's one 1024-dim vector per pair.

Outputs (in --out_dir):
  qwen_acts.npy      float32 (10000, 3072), row i = SNLI dev pair i
  qwen_weights.npy   float32 (3072, 3), neuron -> class weights (approx., see below)
  qwen_preds.csv     gt,pred,correct  (same format as compexp's Bowman preds)
  extract_info.json  shapes, layer name, accuracy, alignment checks
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["entailment", "neutral", "contradiction"]  # same order as compexp's LABEL_STOI

parser = argparse.ArgumentParser()
parser.add_argument("--model_dir", default="/data/task9/qwen-snli-merged")
parser.add_argument("--compexp_nli", default="/data/task9/compexp/nli",
                    help="compexp/nli folder (has data/analysis/snli_1.0_dev.tok and preds/)")
parser.add_argument("--out_dir", default="/data/task9/acts")
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--use_hf_text", type=int, default=1,
                    help="1 = feed the raw SNLI text the model was trained on (checked to line up "
                         "with compexp's rows); 0 = feed compexp's whitespace-tokenized text")
parser.add_argument("--limit", type=int, default=None, help="only the first N pairs (testing)")
args = parser.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

# ---- 1. Load SNLI dev in compexp's exact row order ----------------------
tok_path = os.path.join(args.compexp_nli, "data/analysis/snli_1.0_dev.tok")
with open(tok_path, encoding="utf-8") as f:
    lines = [l.rstrip("\n") for l in f]
assert len(lines) % 2 == 0
premises, hypotheses = lines[0::2], lines[1::2]
bowman = pd.read_csv(os.path.join(args.compexp_nli, "data/analysis/preds/6_snli_1.0_dev.csv"))
assert len(bowman) == len(premises), (len(bowman), len(premises))
gt = bowman["gt"].tolist()
n = len(premises) if args.limit is None else args.limit
print(f"{len(premises)} pairs in {tok_path}; using {n}")

info = {"n_pairs": n, "text_source": "compexp .tok"}
if args.use_hf_text:
    from datasets import load_dataset
    hf = load_dataset("stanfordnlp/snli", split="validation")
    assert len(hf) == len(premises)
    squash = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    text_match = np.mean([squash(hf[i]["premise"]) == squash(premises[i]) and
                          squash(hf[i]["hypothesis"]) == squash(hypotheses[i]) for i in range(n)])
    hf_lab = ["UNK" if l == -1 else LABELS[l] for l in hf["label"][:n]]
    label_match = np.mean([a == b for a, b in zip(hf_lab, gt[:n])])
    print(f"row alignment HF vs compexp: text {text_match:.4f}, labels {label_match:.4f}")
    info.update({"hf_text_match": float(text_match), "hf_label_match": float(label_match)})
    if label_match > 0.99 and text_match > 0.95:
        premises, hypotheses = hf["premise"], hf["hypothesis"]
        info["text_source"] = "HF stanfordnlp/snli validation (raw text, row-aligned)"
    else:
        print("WARNING: rows do not line up well, falling back to compexp's .tok text")

texts = [f"Premise: {premises[i]}\nHypothesis: {hypotheses[i]}\nRelation:" for i in range(n)]

# ---- 2. Load the merged fine-tuned classifier ----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"   # last position [-1] is always the last real token
model = AutoModelForSequenceClassification.from_pretrained(args.model_dir, dtype=torch.float32)
model.config.pad_token_id = tokenizer.pad_token_id
model.to(device).eval()

last_mlp = model.model.layers[-1].mlp
layer_name = f"model.layers.{len(model.model.layers) - 1}.mlp (input to down_proj)"
print("Hooking", layer_name, "->", last_mlp)

# ---- 3. The hook ------------------------------------------------------------
captured = []


def hook(module, inputs):
    x = inputs[0]                         # (batch, seq_len, intermediate_size)
    captured.append(x[:, -1, :].float().cpu())


handle = last_mlp.down_proj.register_forward_pre_hook(hook)

preds = []
with torch.no_grad():
    for s in tqdm(range(0, n, args.batch_size), desc="Extracting"):
        enc = tokenizer(texts[s:s + args.batch_size], return_tensors="pt",
                        padding=True, truncation=True, max_length=128).to(device)
        logits = model(**enc).logits
        preds.extend(logits.argmax(-1).tolist())
handle.remove()

acts = torch.cat(captured).numpy().astype(np.float32)
assert acts.shape[0] == n
np.save(os.path.join(args.out_dir, "qwen_acts.npy"), acts)

# ---- 4. Neuron -> class weights (used only for the compexp HTML report) -----
# logits = score( norm( h + down_proj(neurons) ) ). Ignoring the final RMSNorm and
# the residual, each neuron's effect on the 3 logits is score.W @ down_proj.W.
W = (model.score.weight @ last_mlp.down_proj.weight).T.detach().float().cpu().numpy()
np.save(os.path.join(args.out_dir, "qwen_weights.npy"), W)

# ---- 5. Predictions in compexp's preds format ------------------------------
pred_lab = [LABELS[p] for p in preds]
df = pd.DataFrame({"gt": gt[:n], "pred": pred_lab})
df["correct"] = df["gt"] == df["pred"]
df.to_csv(os.path.join(args.out_dir, "qwen_preds.csv"), index=False)
lab = df[df["gt"] != "UNK"]
acc = float(lab["correct"].mean())

info.update({
    "model_dir": args.model_dir,
    "layer": layer_name,
    "acts_shape": list(acts.shape),
    "weights_shape": list(W.shape),
    "dev_accuracy_labeled": acc,
    "n_labeled": int(len(lab)),
    "act_stats": {"mean": float(acts.mean()), "std": float(acts.std()),
                  "frac_positive": float((acts > 0).mean()),
                  "frac_exactly_zero": float((acts == 0).mean())},
})
with open(os.path.join(args.out_dir, "extract_info.json"), "w") as f:
    json.dump(info, f, indent=2)
print(json.dumps(info, indent=2))
