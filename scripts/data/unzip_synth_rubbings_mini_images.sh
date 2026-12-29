#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-data/synth-rubbings-mini}"
OVERWRITE=0

usage() {
  cat <<'USAGE'
Usage: scripts/data/unzip_synth_rubbings_mini_images.sh [--overwrite]

Unzip every images.zip file found under data/synth-rubbings-mini.

Options:
  --overwrite  Replace existing extracted files.
  -h, --help   Show this help text.

Environment:
  DATA_DIR     Root directory to search. Defaults to data/synth-rubbings-mini.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --overwrite)
      OVERWRITE=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

if [[ ! -d "$DATA_DIR" ]]; then
  echo "Data directory not found: $DATA_DIR" >&2
  exit 1
fi

if ! command -v unzip >/dev/null 2>&1; then
  echo "Required command not found: unzip" >&2
  exit 1
fi

mapfile -d '' archives < <(find "$DATA_DIR" -type f -name images.zip -print0 | sort -z)

if [[ ${#archives[@]} -eq 0 ]]; then
  echo "No images.zip files found under $DATA_DIR"
  exit 0
fi

unzip_flag="-n"
if [[ "$OVERWRITE" -eq 1 ]]; then
  unzip_flag="-o"
fi

for archive in "${archives[@]}"; do
  target_dir="$(dirname "$archive")"
  echo "Unzipping $archive -> $target_dir"
  unzip -q "$unzip_flag" "$archive" -d "$target_dir"
done

echo "Done."
