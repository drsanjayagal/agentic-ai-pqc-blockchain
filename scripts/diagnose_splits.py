import pandas as pd, glob, json, os

hits = []
for pat in ["data/**/agent_profiles.*", "zenodo/**/agent_profiles.*", "zenodo_release/**/agent_profiles.*"]:
    hits += glob.glob(pat, recursive=True)

for f in sorted(hits):
    print("=" * 70)
    print("FILE:", f)
    try:
        df = pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f)
    except Exception as e:
        print("  READ ERROR:", e); continue
    print("SHAPE:", df.shape)
    print("COLUMNS:", df.columns.tolist())
    for col in ["scenario_id", "scenario", "split", "agent_id", "experiment_id"]:
        if col in df.columns:
            u = df[col].unique()
            print(f"  {col:14s} n_unique={len(u):5d}  sample={u[:5]}")
    print()
