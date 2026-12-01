#!/usr/bin/env bash
# Start a British English language-engine session.
#
# With no arguments this shows a menu: the normal session built from data/, or
# one of the portable .gwm model files in models/.  Any arguments are passed
# straight to main.py, so scripted use is unchanged:
#     ./chat.sh "What is a compiler?"
#     ./chat.sh --model models/genesis-experimental.gwm
set -euo pipefail

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "error: $PYTHON was not found" >&2
    exit 1
fi

if [ "$#" -gt 0 ]; then
    exec "$PYTHON" main.py "$@"
fi

models=()
if [ -d models ]; then
    while IFS= read -r file; do
        models+=("$file")
    done < <(find models -maxdepth 1 -type f -name '*.gwm' | sort)
fi

echo "============================================================"
echo " Genesis-SPT-7.0 - British English engine"
echo "============================================================"
echo " 1) Normal session       project data/ with the cached counts"
index=1
for model in "${models[@]}"; do
    index=$((index + 1))
    size=$(du -h "$model" | cut -f1)
    printf " %d) Experimental model   %s (%s)\n" "$index" "$(basename "$model")" "$size"
done
if [ "${#models[@]}" -eq 0 ]; then
    echo "    No portable model yet. Build one with:"
    echo "      python3 build_model.py"
fi
echo " q) Quit"
echo
read -r -p "Choose [1]: " choice || choice=1
choice="${choice:-1}"

case "$choice" in
    1)
        exec "$PYTHON" main.py
        ;;
    q|Q|quit|exit)
        exit 0
        ;;
    *)
        if [[ "$choice" =~ ^[0-9]+$ ]] && [ "$choice" -ge 2 ] && [ "$choice" -le "$index" ]; then
            model="${models[$((choice - 2))]}"
            echo "Loading portable model: $model"
            exec "$PYTHON" main.py --model "$model"
        fi
        echo "Unknown choice: $choice" >&2
        exit 2
        ;;
esac
