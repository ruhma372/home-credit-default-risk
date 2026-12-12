"""Write requirements.txt with the EXACT versions installed on this machine.
Run it from the project root after everything works:   py pin_requirements.py"""
from importlib.metadata import version, PackageNotFoundError

PKGS = ["pandas", "numpy", "scikit-learn", "scipy", "imbalanced-learn", "statsmodels",
        "matplotlib", "seaborn", "joblib", "reportlab", "jupyter"]
lines = []
for p in PKGS:
    try:
        lines.append(f"{p}=={version(p)}")
    except PackageNotFoundError:
        print("NOT INSTALLED (skipped):", p)
with open("requirements.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
