# Task 9: Explaining LLM Neurons

Compositional explanations (Mu & Andreas, `jayelm/compexp`) for neurons in the
penultimate MLP layer of the Task 8 classifier (Qwen3-0.6B + LoRA, fine-tuned on SNLI),
compared with the Bowman LSTM from Task 2/4.

| File | What it does |
|---|---|
| `train_and_save.py` | Task 8 recipe, but saves the merged model (Task 8 never saved it) |
| `extract_acts.py` | Hooks `model.layers[-1].mlp.down_proj` input (3072 SwiGLU neurons), last token, SNLI dev |
| `patch_compexp.py` | Task 4 fixes for compexp (onmt imports, np.bool, pyparsing, spacy, CUDA) |
| `run_compexp.py` | Runs compexp's beam search on Qwen (or Bowman) activations |
| `extract-job.yaml` | Nautilus GPU job: train + extract |
| `explain-job.yaml` | Nautilus CPU job: explanations for 30 Qwen + 30 Bowman units |
