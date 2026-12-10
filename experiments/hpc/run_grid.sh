#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python_bin="${DCCF_PYTHON:-python}"
grid="${1:?Usage: run_grid.sh GRID.tsv [ROW]}"
index="${2:-${SLURM_ARRAY_TASK_ID:-${PBS_ARRAY_INDEX:-}}}"
if [[ ! "$index" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Expected a positive 1-based grid row.\n' >&2
    exit 2
fi
line="$(sed -n "${index}p" "$grid")"
IFS=$'\t' read -r -a fields <<< "${line%$'\r'}"
case "${fields[0]:-}" in
    tune) entry=experiments/tune_dccf.py ;;
    main)
        entry=experiments/run_main.py
        if [[ "$line" != *$'\t--tag\t'* && "$line" != *$'\t--tag='* ]]; then
            printf 'Formal grid rows require a v2 --tag.\n' >&2
            exit 2
        fi
        ;;
    *) printf 'Grid row %s must begin with tune or main.\n' "$index" >&2; exit 2 ;;
esac

grid_id="$(sha256sum < "$grid")"
code_id="$(cd "$root" && find experiments ReChorus/src -name '*.py' -type f -print0 |
    LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum)"
run_root="${DCCF_HPC_RUN_ROOT:-$root/.hpc-runs}"
mkdir -p "$run_root"
run_root="$(cd "$run_root" && pwd)"
tag="${grid_id:0:16}-${code_id:0:16}-row-${index}"
work="$run_root/$tag"
mkdir -p "$work/ReChorus"
if command -v flock >/dev/null; then
    exec 9>"$work/.task.lock"
    flock -n 9 || { printf 'Grid row %s is already running.\n' "$index" >&2; exit 1; }
fi
if [[ ! -f "$work/.prepared" ]]; then
    cp -R "$root/experiments" "$work/"
    cp -R "$root/ReChorus/src" "$work/ReChorus/"
    data_root="$(cd "${DCCF_DATA_ROOT:-$root/ReChorus/data}" && pwd)"
    [[ -L "$work/ReChorus/data" ]] || ln -s "$data_root" "$work/ReChorus/data"
    touch "$work/.prepared"
fi

cd "$work"
mkdir -p results/v2
"$python_bin" -u "$entry" "${fields[@]:1}"
if [[ "${fields[0]}" == main ]]; then
    mapfile -d '' training_logs < <(find ReChorus/log -maxdepth 2 -type f -name '*.txt' ! -name '*.attempt*.txt' -print0 | sort -z)
    "$python_bin" -u experiments/tools/full_rank.py "${training_logs[@]}" --output "results/v2/full_rank_${grid_id:0:16}_${index}.csv"
fi
entries=(ReChorus/log results/v2)
[[ ! -d ReChorus/model ]] || entries+=(ReChorus/model)
archive="$run_root/$tag.tar.gz"
tar --exclude='*.lock' -czf "$archive.tmp" "${entries[@]}"
mv -f "$archive.tmp" "$archive"
printf 'Grid result archive: %s\n' "$archive"
