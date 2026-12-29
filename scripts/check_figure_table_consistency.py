import json, sys

CANON = "results/metrics/model_evaluation.json"
TOL = 0.005
d = json.load(open(CANON))

expected = {
    "random_forest": {"accuracy": 0.936, "f1": 0.622},
    "gradient_boosting": {"accuracy": 0.946, "f1": 0.581},
    "svm": {"accuracy": 0.950, "f1": 0.557},
    "decision_tree": {"accuracy": 0.885, "f1": 0.468},
    "logistic_regression": {"accuracy": 0.839, "f1": 0.443},
    "isolation_forest": {"accuracy": 0.878, "f1": 0.432},
    "lof": {"accuracy": 0.824, "f1": 0.247},
    "one_class_svm": {"accuracy": 0.807, "f1": 0.126},
}

ok = True
print("Canonical file:", CANON)
for model, cols in expected.items():
    if model not in d:
        print("  MISSING model:", model)
        ok = False
        continue
    for col, exp in cols.items():
        got = d[model].get(col)
        if got is None:
            print("  MISSING", model, col)
            ok = False
            continue
        match = abs(got - exp) <= TOL
        flag = "OK" if match else "MISMATCH"
        print("  " + model.ljust(20), col.ljust(9), "json=" + str(round(got, 4)), "table=" + str(exp), flag)
        ok = ok and match

print("CONSISTENCY:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
