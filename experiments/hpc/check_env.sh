#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python_bin="${DCCF_PYTHON:-python}"
data_root="${DCCF_DATA_ROOT:-$root/ReChorus/data}"

if command -v sbatch >/dev/null; then
    printf 'Scheduler: Slurm\n'
    sbatch --version
    if command -v sinfo >/dev/null; then
        sinfo -h -o '%P | limit %l | resources %G' || true
    fi
elif command -v qsub >/dev/null; then
    printf 'Scheduler command: qsub\n'
    if command -v qstat >/dev/null; then
        qstat -Q || true
    fi
else
    printf 'No sbatch or qsub command on PATH. Verify any web queue separately.\n'
fi
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
fi

"$python_bin" - "$data_root" "$@" <<'PY'
import argparse
from hashlib import sha256
from pathlib import Path
import sys
from urllib.request import urlopen

parser = argparse.ArgumentParser()
parser.add_argument("data", type=Path)
parser.add_argument("--verify-data", action="store_true")
parser.add_argument("--require-cuda", action="store_true")
parser.add_argument("--probe-network", action="store_true")
args = parser.parse_args()

import numpy
import pandas
import scipy
import sklearn
import torch
import tqdm
import yaml

print(f"Python {sys.version.split()[0]}, NumPy {numpy.__version__}, pandas {pandas.__version__}")
print(f"SciPy {scipy.__version__}, scikit-learn {sklearn.__version__}, tqdm {tqdm.__version__}, PyYAML {yaml.__version__}")
print(f"PyTorch {torch.__version__}, CUDA runtime {torch.version.cuda}, CUDA available {torch.cuda.is_available()}")
for index in range(torch.cuda.device_count()):
    device = torch.cuda.get_device_properties(index)
    print(f"Visible GPU {index}: {device.name}, {device.total_memory / 2**30:.1f} GiB")
if args.require_cuda and not torch.cuda.is_available():
    sys.exit("This job requires a visible CUDA GPU")

if args.probe_network:
    try:
        with urlopen("https://pypi.org/simple/", timeout=5) as connection:
            print(f"PyPI HTTPS probe: {connection.status}")
    except OSError as error:
        print(f"PyPI HTTPS probe failed on this node: {error}")
        print("An offline wheelhouse can supply dependencies.")

if args.verify_data:
    expected = {
        "dev.csv": "26e3875f21c741b56d31b2a65e19b99cfef3bc440aee50fda9ddc5264d3670b6",
        "test.csv": "84c5abab8a11a2c181f4806d380eada1bfbed8aa333a8b5212ba8b2fd4c6c328",
    }
    for name, digest in expected.items():
        filename = args.data / "ML_1MTOPK" / name
        hasher = sha256()
        with filename.open("rb") as data:
            for block in iter(lambda: data.read(1024 * 1024), b""):
                hasher.update(block)
        actual = hasher.hexdigest()
        print(f"{filename.name} SHA-256 {actual}")
        if actual != digest:
            sys.exit(f"MovieLens split hash mismatch: {filename}")
PY
