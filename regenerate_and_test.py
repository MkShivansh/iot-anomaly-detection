"""
Quick script to regenerate data and test.
"""
import subprocess
import sys

print("="*60)
print("REGENERATING DATA WITH UPDATED PARAMETERS")
print("="*60)

# Step 1: Regenerate data
print("\n1. Regenerating sensor data...")
subprocess.run([sys.executable, "generate_sensor_data.py"])

# Step 2: Run main analysis
print("\n2. Running main analysis with updated parameters...")
print("="*60)
subprocess.run([sys.executable, "main.py"])