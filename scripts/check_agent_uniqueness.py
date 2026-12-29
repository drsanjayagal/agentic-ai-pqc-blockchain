import pandas as pd
df = pd.read_csv("data/raw/agent_profiles.csv")
print("rows:", len(df), "unique agents:", df["agent_id"].nunique())
print("any duplicate agent_id:", df["agent_id"].duplicated().any())
print("any duplicate experiment_id:", df["experiment_id"].duplicated().any())
print("scenario_id values:", df["scenario_id"].unique().tolist())
