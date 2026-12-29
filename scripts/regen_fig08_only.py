import importlib.util, sys
spec = importlib.util.spec_from_file_location("gmf", "generate_manuscript_figures.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.fig08_ml_f1_comparison()
print("fig08 regenerated")
