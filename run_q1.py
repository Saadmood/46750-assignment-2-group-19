from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    src = Path(__file__).resolve().parent / "src"
    for filename in ["q1_model.py", "q1_model_sensitivity_analysis.py",
                     "q1_settlement.py", "q1_figures.py"]:
        subprocess.run([sys.executable, str(src / filename)], check=True)
