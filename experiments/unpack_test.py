"""Weights unpacked on the graphics card must be exactly the numbers that gguf's own code gives.

Usage: .venv\\Scripts\\python.exe experiments\\unpack_test.py models\\Qwen3-0.6B-Q8_0.gguf [another.gguf ...]
Checks up to 12 tables of each fast format in each file. Needs an NVIDIA card.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "studio"))
import torch

from engine import FAST, LAZY, Weights

if not torch.cuda.is_available():
    sys.exit("No NVIDIA card, so nothing is unpacked on one. Nothing to test.")
bad = 0
for path in sys.argv[1:] or sys.exit(__doc__):
    w = Weights(path)
    for kind in FAST:
        names = [n for n, t in w.t.items() if t.tensor_type.name == kind and len(t.shape) == 2 and n != LAZY]
        names.sort(key=lambda n: w.t[n].n_bytes)
        names = names[:: max(1, len(names) // 12)][:12]
        wrong = [n for n in names if not torch.equal(w.load_fast(n).cpu(), w.load(n).half())]
        bad += len(wrong)
        if names:
            print(f"{Path(path).name}, {kind}: {len(names)} tables checked, {len(wrong)} different", *wrong)
print("FAILED" if bad else "PASSED")
sys.exit(bool(bad))
