"""Extract the course submission and reproduce its reported result tables."""

import argparse
from pathlib import Path, PurePosixPath
from stat import S_ISLNK
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


SUBMISSION = "期末作业-小组编号(41)-吴腾岳-武正阳.zip"
CODE = "DCCF-ReChorus"
IGNORED_SUFFIXES = {".pt", ".pth", ".pkl", ".pyc", ".lock"}
V2 = Path("results/v2")


def checked_names(archive):
    names = set()
    for entry in archive.infolist():
        name = entry.filename
        member = PurePosixPath(name)
        portable = member.as_posix().casefold()
        if (not member.parts or member.is_absolute() or member.as_posix() != name.rstrip("/") or
                ":" in name or "\\" in name or
                any(part == ".." or part != part.rstrip(" .") for part in member.parts) or
                S_ISLNK(entry.external_attr >> 16) or portable in names):
            raise ValueError(f"Unexpected or ambiguous ZIP entry: {name}")
        names.add(portable)
        yield member, entry


def extract_submission(source, target):
    with ZipFile(source) as archive:
        members = list(checked_names(archive))
        reports = [path for path, entry in members if not entry.is_dir() and len(path.parts) == 1
                   and path.suffix.lower() == ".docx"]
        if len(reports) != 1:
            raise ValueError("Expected one Word report at the archive root")
        for path, entry in members:
            if path == reports[0]:
                continue
            if path.parts[0] != CODE:
                raise ValueError(f"Unexpected file outside the code directory: {path}")
            parts = path.parts[1:]
            if (path.suffix.lower() in IGNORED_SUFFIXES or path.name.lower() == "ml-1m.zip" or
                    any(part in (".git", ".hpc-runs", "__pycache__") for part in parts) or
                    parts[:2] in (("ReChorus", "log"), ("ReChorus", "model"))):
                raise ValueError(f"Training state or raw archive included in submission: {path}")
        archive.extractall(target)
    repo = target / CODE
    if not (repo / "README.md").is_file():
        raise ValueError("The code directory is missing its README")
    return repo, target / reports[0]


def restore_logs(repo):
    with ZipFile(repo / V2 / "native_logs_v2.zip") as archive:
        for path, entry in checked_names(archive):
            if (entry.is_dir() or len(path.parts) != 2 or "v2" not in path.parts[0] or
                    not (path.name.endswith(".txt") or path.name.endswith(".args.json"))):
                raise ValueError(f"Unexpected native log entry: {path}")
        archive.extractall(repo / "ReChorus/log")


def verify(repo, report, tag, seed_count, benchmark_tag):
    def python(*args):
        subprocess.run([sys.executable, *args], cwd=repo, check=True)

    report_audit = "experiments/tools/audit_course_report.py"
    python(report_audit, str(report), str(V2 / "report_cells.json"), "--results-dir", str(V2), "--final")
    restore_logs(repo)
    python("-m", "unittest", "discover", "-s", "experiments/tests")
    python("experiments/audit_formal.py", "--tag", tag, "--seed-count", str(seed_count))
    python("experiments/benchmark_models.py", "--datasets", "Grocery_and_Gourmet_Food", "ML_1MTOPK",
           "--tag", benchmark_tag, "--gpu", "0", "--verify-only")
    summary_flag = ("--version", "v2", "--tag", tag)
    tools = "experiments/tools/"
    recipes = {
        "local_runs.csv": (tools + "collect_results.py", "--version", "v2"),
        "main_test_summary.csv": (tools + "summarize_main.py", *summary_flag),
        "protocol_comparison.csv": (tools + "compare_protocols.py", *summary_flag),
        "checkpoint_selection.csv": (tools + "compare_protocols.py", *summary_flag, "--selection-comparison"),
        "ablation_summary.csv": (tools + "summarize_ablations.py", *summary_flag),
        "sensitivity_summary.csv": ("experiments/summarize_sensitivity.py", "--tag", tag),
        "activity_popularity_gains.csv": (tools + "group_comparison.py", *summary_flag, "--seed-count",
                                          str(seed_count), "--from-archived-groups"),
        "noise_robustness.csv": (tools + "noise_summary.py", *summary_flag, "--time-tags", f"{tag}-aug", f"{tag}-both"),
    }
    for filename, (program, *flags) in recipes.items():
        output = repo / V2 / filename
        expected = output.read_text(encoding="utf-8")
        python(program, *flags)
        if output.read_text(encoding="utf-8") != expected:
            raise ValueError(f"The packaged {filename} differs from the regenerated table")
    print(f"All {len(recipes)} summary tables reproduce from the packaged CSVs and native logs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--tag", required=True, help="Tag used for the frozen formal experiments")
    parser.add_argument("--benchmark-tag", default="rtx4060", help="Tag of the packaged same-GPU benchmark")
    parser.add_argument("--seed-count", type=int, choices=(3, 5), default=5)
    args = parser.parse_args()
    if args.package.name != SUBMISSION:
        parser.error(f"Expected the course filename {SUBMISSION}")
    with TemporaryDirectory(prefix="dccf-submission-audit-") as folder:
        repo, report = extract_submission(args.package, Path(folder))
        verify(repo, report, args.tag, args.seed_count, args.benchmark_tag)


if __name__ == "__main__":
    main()
