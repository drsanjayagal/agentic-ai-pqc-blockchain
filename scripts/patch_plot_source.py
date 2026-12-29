p = r"generate_new_manuscript_figures.py"
old = r"results/metrics/model_evaluation.json"   # <-- paste actual path inside script
new = r"results/metrics/manuscript_metrics.json"
s = open(p, encoding="utf-8").read()
assert old in s, f"path {old!r} not found in {p}"
s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s)
print("patched:", old, "->", new)
