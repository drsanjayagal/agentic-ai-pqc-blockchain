import json, glob, os
for f in sorted(glob.glob("results/**/*.json", recursive=True) + glob.glob("manuscript_figures/**/*.json", recursive=True), key=os.path.getmtime, reverse=True):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    txt = json.dumps(d)
    if "0.897" in txt or "0.622" in txt or "0.936" in txt or "93.6" in txt:
        print(f, "| mtime:", os.path.getmtime(f), "| has 897:", "0.897" in txt, "| has 622:", "0.622" in txt, "| has 936:", ("0.936" in txt or "93.6" in txt))
