import json, os, time
for f in ["results/metrics/model_evaluation.json", "results/metrics/manuscript_metrics.json"]:
    st = os.stat(f)
    print(f, "mtime:", time.ctime(st.st_mtime), "size:", st.st_size)
    d = json.load(open(f))
    print("  keys:", list(d.keys())[:20] if isinstance(d, dict) else "list")
