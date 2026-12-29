import json, sys

files = ["results/metrics/manuscript_metrics.json",
         "results/metrics/model_evaluation.json"]

def walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                print(f"{path}.{k} = {v!r}")
            walk(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, it in enumerate(o[:8]):
            walk(it, f"{path}[{i}]")

for f in files:
    print("=" * 78)
    print("FILE:", f)
    print("=" * 78)
    try:
        d = json.load(open(f))
    except Exception as e:
        print("  ERROR:", e); continue
    print("top-level keys:", list(d.keys()) if isinstance(d, dict) else f"list len={len(d)}")
    walk(d)
