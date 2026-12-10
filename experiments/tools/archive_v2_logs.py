"""Archive completed v2 native logs and verify the archived bytes."""

import argparse
from hashlib import sha256
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from collect_results import ROOT


V2_LOG_DIR = re.compile(r"(?:smoke-)?E[1-9]v2(?:-[A-Za-z0-9_-]+)?$")


def completed_logs(log_root):
    for stage in sorted(log_root.iterdir()):
        if not stage.is_dir() or not V2_LOG_DIR.fullmatch(stage.name):
            continue
        for log in sorted(stage.glob("*.txt")):
            if ".attempt" in log.name:
                continue
            lines = log.read_text(encoding="utf-8").rstrip().splitlines()
            if not lines or " END: " not in lines[-1]:
                print(f"Incomplete, pending archive: {stage.name}/{log.name}")
                continue
            yield log
            args = log.with_suffix(".args.json")
            if args.is_file():
                yield args


def archive(log_root, output):
    paths = {path.relative_to(log_root).as_posix(): path for path in completed_logs(log_root)}
    if not paths:
        raise ValueError(f"No completed v2 logs in {log_root}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        scratch = Path(handle.name)
    try:
        with ZipFile(scratch, "w", compression=ZIP_DEFLATED) as destination:
            for name, path in paths.items():
                destination.write(path, arcname=name)
        with ZipFile(scratch) as check:
            if sorted(check.namelist()) != sorted(paths.keys()):
                raise ValueError("The archive entries differ from the completed log manifest")
            for name, path in paths.items():
                if sha256(check.read(name)).digest() != sha256(path.read_bytes()).digest():
                    raise ValueError(f"The archived log changed while packaging: {name}")
        scratch.replace(output)
    finally:
        scratch.unlink(missing_ok=True)
    return len(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/v2/native_logs_v2.zip")
    args = parser.parse_args()
    entries = archive(ROOT / "ReChorus/log", args.output)
    print(f"Verified {entries} log and argument entries in {args.output}")


if __name__ == "__main__":
    main()
