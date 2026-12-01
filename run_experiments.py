"""Tüm deneyleri sırayla çalıştırır; sonuçlar results/ klasörüne yazılır."""
import runpy
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent / "experiments"
sys.path.insert(0, str(EXP))

for name in ("exp_wildcard", "exp_spelling", "exp_autocomplete"):
    print(f"\n===== {name} =====")
    runpy.run_path(str(EXP / f"{name}.py"), run_name="__main__")
