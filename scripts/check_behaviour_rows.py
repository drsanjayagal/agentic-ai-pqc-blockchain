import pandas as pd
b = pd.read_csv("data/raw/agent_behaviour.csv")
print("behaviour rows:", len(b), "unique agents:", b["agent_id"].nunique())
print("mean rows per agent:", len(b)/b["agent_id"].nunique())
print("columns:", b.columns.tolist())
