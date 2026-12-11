"""Build and verify the hand-in ZIP using the committed repository tree."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from audit_submission import CODE, SUBMISSION, extract_submission, verify


ROOT = Path(__file__).resolve().parents[2]


def package(report, output, tag, seed_count, benchmark_tag):
    if report.suffix.lower() != ".docx" or not report.is_file():
        raise ValueError(f"Expected a completed Word file: {report}")
    if output.name != SUBMISSION:
        raise ValueError(f"Expected the course filename {SUBMISSION}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix="dccf-package-") as folder:
        temporary = Path(folder)
        staged = temporary / SUBMISSION
        subprocess.run(["git", "archive", "--format=zip", f"--prefix={CODE}/", "-o", str(staged), "HEAD"],
                       cwd=ROOT, check=True)
        with ZipFile(staged, "a", compression=ZIP_DEFLATED) as archive:
            archive.write(report, arcname=report.name)
        with ZipFile(staged) as archive:
            damaged = archive.testzip()
            if damaged is not None:
                raise ValueError(f"Corrupt ZIP entry: {damaged}")
        repo, extracted_report = extract_submission(staged, temporary / "clean")
        verify(repo, extracted_report, tag, seed_count, benchmark_tag)
        staged.replace(output)
    print(f"Verified and wrote {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--seed-count", type=int, choices=(3, 5), default=5)
    parser.add_argument("--benchmark-tag", default="rtx4060")
    args = parser.parse_args()
    package(args.report.resolve(), args.output.resolve(), args.tag, args.seed_count, args.benchmark_tag)


if __name__ == "__main__":
    main()
