"""
Apply the same fixes we needed in Task 4 to a fresh clone of jayelm/compexp,
so the NLI analysis code runs on a current Python/numpy/pyparsing.
Safe to run more than once.

usage: python patch_compexp.py /data/task9/compexp
"""
import re
import sys
from pathlib import Path

code = Path(sys.argv[1]) / "nli" / "code"


def patch(rel, subs):
    p = code / rel
    s = old = p.read_text()
    for pat, rep in subs:
        s = re.sub(pat, rep, s, flags=re.M)
    if s != old:
        p.write_text(s)
        print(f"patched {rel}")
    else:
        print(f"{rel}: already patched")


# 1. Unused OpenNMT imports (onmt isn't installable on modern Python)
# 2. np.bool was removed in numpy 1.24
patch("analyze.py", [
    (r"^import onmt\.opts as opts\n", ""),
    (r"^from onmt\.utils\.parse import ArgumentParser\n", ""),
    (r"dtype=np\.bool\b", "dtype=bool"),
])
# 3. pyparsing 3 renamed operatorPrecedence -> infixNotation
patch("formula.py", [(r"pp\.operatorPrecedence\(", "pp.infixNotation(")])
# 4. spacy is only used for training-time tokenization, not for analysis
patch("data/snli.py", [(r"^import spacy\n", "try:\n    import spacy\nexcept ImportError:\n    spacy = None\n")])
# 5. CUDA was hard-coded on; follow the machine instead
patch("settings.py", [(r"^CUDA = True$", "import torch\nCUDA = torch.cuda.is_available()")])
