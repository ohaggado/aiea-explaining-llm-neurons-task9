"""
Step 3 of Task 9: run compexp's compositional-explanation search (the code
from Task 4) on Qwen's neurons instead of the Bowman LSTM's.

Everything except the activations comes from compexp unchanged: the SNLI dev
tokens, the concept features (words, POS tags, premise/hypothesis overlap),
the IoU score and the beam search over AND / OR / NOT formulas.

What changes for Qwen:
  states   = qwen_acts.npy instead of Bowman's get_final_reprs()
  weights  = qwen_weights.npy instead of Bowman's last Linear layer
  preds    = qwen_preds.csv instead of Bowman's preds file
  ALPHA    = 0.05 (top 5% of examples = "on") instead of "> 0": Bowman's units
             are ReLU, so 0 is a natural off/on line; SwiGLU units are not.

usage (run from anywhere):
  python run_compexp.py --which qwen   --acts_dir /data/task9/acts --out /data/task9/results/qwen
  python run_compexp.py --which bowman --out /data/task9/results/bowman_alpha0.05
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--which", choices=["qwen", "bowman"], default="qwen")
parser.add_argument("--compexp_nli", default="/data/task9/compexp/nli")
parser.add_argument("--acts_dir", default="/data/task9/acts")
parser.add_argument("--out", default=None, help="results folder (absolute path)")
parser.add_argument("--alpha", default="0.05",
                    help="fraction of examples counted as 'on' per unit, or 'none' for > 0")
parser.add_argument("--min_acts", type=int, default=100)
parser.add_argument("--n_units", type=int, default=30)
parser.add_argument("--units", default=None, help="comma-separated unit ids (overrides --n_units)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--parallel", type=int, default=2)
parser.add_argument("--beam", type=int, default=10)
parser.add_argument("--max_len", type=int, default=5)
parser.add_argument("--no_html", action="store_true")
args = parser.parse_args()

out = os.path.abspath(args.out or f"/data/task9/results/{args.which}")
acts_dir = os.path.abspath(args.acts_dir)
os.makedirs(out, exist_ok=True)

# compexp uses paths relative to nli/ and imports its modules from nli/code
os.chdir(args.compexp_nli)
sys.path.insert(0, os.path.join(os.getcwd(), "code"))
import settings  # noqa: E402

settings.ALPHA = None if args.alpha.lower() == "none" else float(args.alpha)
settings.MIN_ACTS = args.min_acts
settings.PARALLEL = args.parallel
settings.BEAM_SIZE = args.beam
settings.MAX_FORMULA_LENGTH = args.max_len
settings.RESULT = out

import analyze  # noqa: E402
import data.snli  # noqa: E402

print("Loading compexp dataset (and the Bowman model, which compexp needs for its vocab)")
bowman, dataset = data.snli.load_for_analysis(
    settings.MODEL, settings.DATA, model_type=settings.MODEL_TYPE, cuda=settings.CUDA)

print("Extracting tokens + concept features")
toks, bowman_states, feats, idxs = analyze.extract_features(bowman, dataset)

if args.which == "qwen":
    states = np.load(os.path.join(acts_dir, "qwen_acts.npy"))
    weights = np.load(os.path.join(acts_dir, "qwen_weights.npy"))
    preds = pd.read_csv(os.path.join(acts_dir, "qwen_preds.csv"))
    assert states.shape[0] == len(toks), (
        f"qwen_acts has {states.shape[0]} rows but compexp has {len(toks)} pairs")
else:
    states = np.stack(bowman_states)
    weights = bowman.mlp[-1].weight.t().detach().cpu().numpy()
    preds = pd.read_csv("data/analysis/preds/6_snli_1.0_dev.csv")

n_total = states.shape[1]
if args.units:
    units = [int(u) for u in args.units.split(",")]
else:
    rng = np.random.default_rng(args.seed)
    units = sorted(int(u) for u in rng.choice(n_total, size=args.n_units, replace=False))
settings.NEURONS = units
print(f"{args.which}: {states.shape[0]} examples x {n_total} units; explaining {len(units)} units: {units}")

print(f"Binarizing (ALPHA={settings.ALPHA})")
acts = analyze.quantile_features(states)
print("  mean fraction 'on' per unit:", float(acts[:, units].mean()))

with open(os.path.join(out, "run_config.json"), "w") as f:
    json.dump({"which": args.which, "alpha": settings.ALPHA, "min_acts": args.min_acts,
               "beam": args.beam, "max_formula_length": args.max_len,
               "n_examples": int(states.shape[0]), "n_units_total": int(n_total),
               "units": units, "frac_on": [float(acts[:, u].mean()) for u in units]},
              f, indent=2)

print("Extracting sentence token features")
tok_feats, tok_feats_vocab = analyze.to_sentence(toks, feats, dataset)

print("Beam search for the best formula per unit")
records = analyze.search_feats(acts, states, (tok_feats, tok_feats_vocab), weights, dataset)

analyze.save_with_acts(preds, acts, os.path.join(out, "preds_acts.csv"))

if not args.no_html:
    print("Writing HTML report")
    from vis import sentence_report
    sentence_report.make_html(records, toks, states, (tok_feats, tok_feats_vocab), idxs,
                              preds, weights, dataset, out)

df = pd.DataFrame(records).sort_values("iou", ascending=False)
print(df[["neuron", "iou", "feature"]].to_string(index=False))
print(f"Done. Results in {out}/result.csv")
