# run_improved.py
import subprocess
import sys

print("Running Base System...")
subprocess.run([sys.executable, "main_base.py"])

print("\n" + "="*70)
print("Running Improved System...")
print("="*70)
subprocess.run([sys.executable, "main_improved.py"])