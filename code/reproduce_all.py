"""Rerun every experiment of the paper from scratch, then the figures and the number checks.

Usage (from the code/ folder):  python reproduce_all.py
This overwrites ../results and ../figures. See ../README.md for run times and hardware.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
os.makedirs(RES, exist_ok=True)

steps = [
    ("e1_exactness.py", "e1_log.txt"),
    ("e2_ensemble_size.py", "e2_log.txt"),
    ("e3_rates.py", "e3_log.txt"),
    ("e4_poisson_dirichlet.py", "e4_log.txt"),
    ("e5_quantized.py", "e5_log.txt"),
    ("e5b_mlp.py", "e5b_log.txt"),
    ("e6_realdata.py", "e6_log.txt"),
    ("e7_realdesign.py", "e7_log.txt"),
    ("e8_rates_doa_lepski.py", "e8_log.txt"),
    ("e9_pd_general_noise.py", "e9_log.txt"),
]
t0 = time.time()
for script, log in steps:
    print(f"running {script} ...", flush=True)
    with open(os.path.join(RES, log), "w") as fh:
        r = subprocess.run([sys.executable, os.path.join(HERE, script)], stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
    if r.returncode != 0:
        sys.exit(f"{script} failed (see results/{log})")
    print(f"  done after {time.time() - t0:.0f} s", flush=True)

subprocess.run([sys.executable, os.path.join(HERE, "make_table2.py")], check=True, cwd=HERE)
subprocess.run([sys.executable, os.path.join(HERE, "make_figures.py")], check=True, cwd=HERE)
r = subprocess.run([sys.executable, os.path.join(HERE, "check_paper_numbers.py")], cwd=HERE)
print("all experiments rerun; number checks", "passed" if r.returncode == 0 else "reported differences (see above)")
