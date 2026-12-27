"""Tries several thresholds on labelled question pairs.  Run: .venv\\Scripts\\python.exe -m scripts.evaluate_threshold

Wrong hits return a wrong answer. Missed hits only cost one extra provider call.

threshold_pairs.json was used to choose the threshold and the safety rules. holdout_pairs.json was
not, so its results are the honest ones:   ... -m scripts.evaluate_threshold holdout
"""
import json
import sys
from pathlib import Path

import numpy as np

from app.cache.safety import same_details
from scripts.common import load_embedder


DATA = Path(__file__).parents[1] / "data"

if __name__ == "__main__":
    name = "holdout_pairs.json" if "holdout" in sys.argv else "threshold_pairs.json"
    pairs = json.loads((DATA / name).read_text(encoding="utf-8"))
    embedder = load_embedder()
    for pair in pairs:
        a, b = np.array(embedder.embed(pair["a"])), np.array(embedder.embed(pair["b"]))
        pair["score"] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        pair["safe"] = same_details(pair["a"], pair["b"])
    same = [pair for pair in pairs if pair["same"]]
    different = [pair for pair in pairs if not pair["same"]]

    print(f"\n{len(same)} pairs with the same answer, {len(different)} with different answers\n")
    print("            | threshold only          | with safety checks")
    print("threshold   | right hits  wrong hits  | right hits  wrong hits")
    for step in range(70, 100, 5):
        threshold = step / 100
        cells = []
        for checks in (False, True):
            for group in (same, different):
                cells.append(sum(p["score"] >= threshold and (p["safe"] or not checks) for p in group))
        print(f"{threshold:<11} | {cells[0]:>10}  {cells[1]:>10}  | {cells[2]:>10}  {cells[3]:>10}")

    print("\nDifferent answers that pass the safety checks, highest score first:")
    for pair in sorted((p for p in different if p["safe"]), key=lambda p: -p["score"])[:8]:
        print(f"  {pair['score']:.3f}  {pair['a']}  |  {pair['b']}")
    print("\nSame answer, lowest score first:")
    for pair in sorted(same, key=lambda p: p["score"])[:8]:
        print(f"  {pair['score']:.3f}  {pair['a']}  |  {pair['b']}")
