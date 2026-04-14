import subprocess
import sys

print("="*60)
print("TESTING WITH SUBTLE ANOMALIES")
print("="*60)

# 1. Generate data with subtle anomalies
print("\n1. Generating data with SUBTLE anomalies...")
exec(open('generate_sensor_data.py').read())

# 2. Run analysis
print("\n2. Running analysis...")
print("="*60)
exec(open('main.py').read())