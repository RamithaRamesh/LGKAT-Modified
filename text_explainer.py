import subprocess
import sys

cmd = [
    sys.executable, "-u", "main.py",
    "--dataset", "book",
    "--model_type", "KGCN_LightGCN",
    "--alg_type", "lightgcn",
    "--att", "u_r",
    "--agg_type", "weighted_avg",
    "--alpha", "0.5",
    "--runs", "1",
    "--tag", "explain_test",
    "--explain", "1"
]

print("===== RECOMMENDATION EXPLANATION TEST =====\n")

process = subprocess.Popen(
    cmd,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1
)

for line in process.stdout:
    print(line, end="", flush=True)

process.wait()

if process.returncode == 0:
    print("\nModel execution completed.")
else:
    print(f"\nModel failed with exit code {process.returncode}.")