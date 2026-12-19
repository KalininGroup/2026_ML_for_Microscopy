import importlib, os, sys
for m in ["numpy", "pandas", "scipy", "sklearn", "matplotlib", "hdbscan", "umap",
          "statsmodels", "seaborn", "joblib", "threadpoolctl", "pyarrow"]:
    try:
        mod = importlib.import_module(m)
        print(f"{m:15s} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        print(f"{m:15s} MISSING ({type(e).__name__})")
import sklearn.cluster as c
print("sklearn.cluster.HDBSCAN available:", hasattr(c, "HDBSCAN"))
print("CPUs:", os.cpu_count())
print(sys.version)
