import pandas as pd

df = pd.read_csv("data/raw/agent_profiles.csv")
n_rows = len(df)
n_agents = df["agent_id"].nunique()
scen = df["scenario_id"].unique().tolist()
exp = df["experiment_id"].unique().tolist()
dup_agent = df["agent_id"].duplicated().any()

print("rows=" + str(n_rows) + " unique_agent_id=" + str(n_agents) + " scenario_ids=" + str(scen) + " n_experiment_ids=" + str(len(exp)))
print("any duplicate agent_id:", dup_agent)

assert n_rows == n_agents, "FAIL: rows != unique agents"
assert not dup_agent, "FAIL: duplicate agent_id"
print("PASS: one row per agent - row-wise split of agent_profiles is agent-disjoint by construction")
print("NOTE: scenario_ids=" + str(scen) + " - holdout is agent-disjoint within " + str(scen[0]))
print("NOTE: experiment_id has " + str(len(exp)) + " values, is not a scenario identifier")
print("NOTE: group-aware split path requires >2 distinct groups; single scenario falls back to stratified train_test_split")
