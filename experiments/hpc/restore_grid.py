"""Restore v2 task archives and stage each job's CSV for validation selection."""

import argparse
from pathlib import Path, PurePosixPath
import re
from shutil import copyfileobj
import sys
from tarfile import open as open_tar
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_main import ROOT, run_lock


V2_STAGE = re.compile(r"(?:smoke-)?E[13457]v2(?:-[A-Za-z0-9_-]+)?$")


def destination(name, tables_dir):
    member = PurePosixPath(name)
    if member.is_absolute() or ".." in member.parts or ":" in name or "\\" in name:
        raise ValueError(f"Unsafe path in grid archive: {name}")
    parts = member.parts
    if (len(parts) >= 4 and parts[0] == "ReChorus" and parts[1] in ("log", "model")
            and V2_STAGE.fullmatch(parts[2])):
        return ROOT.joinpath(*parts)
    if len(parts) == 3 and parts[:2] == ("results", "v2") and member.suffix == ".csv":
        return tables_dir / parts[2]
    raise ValueError(f"Grid archive may only restore v2 files: {name}")


def restore_file(target, source):
    if target.exists():
        with target.open("rb") as original:
            while True:
                block = source.read(1 << 20)
                if block != original.read(1 << 20):
                    raise ValueError(f"Conflicting grid artifact: {target}")
                if not block:
                    return False
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
        scratch = Path(handle.name)
        copyfileobj(source, handle)
    try:
        scratch.replace(target)
    finally:
        scratch.unlink(missing_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--tables-dir", required=True, type=Path)
    args = parser.parse_args()
    added, archive_files = 0, 0
    with run_lock(ROOT / ".hpc-runs/restore.lock"):
        for archive in args.archives:
            with open_tar(archive, "r:gz") as bundle:
                for member in bundle.getmembers():
                    if member.isdir():
                        continue
                    if not member.isfile():
                        raise ValueError(f"Expected a regular file in {archive}: {member.name}")
                    target = destination(member.name, args.tables_dir)
                    with bundle.extractfile(member) as source:
                        added += restore_file(target, source)
                    archive_files += 1
    print(f"Verified {archive_files} v2 files across {len(args.archives)} archives. Added {added}.")


if __name__ == "__main__":
    main()
