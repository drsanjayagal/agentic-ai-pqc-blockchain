p = "generate_new_manuscript_figures.py"
old = r"results/metrics/manuscript_metrics.json"
new = r"results/metrics/model_evaluation.json"
s = open(p, encoding="utf-8").read()
s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s)
print("reverted")
