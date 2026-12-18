#!/usr/bin/env bash
# Usage: scripts/evaluate.sh WEIGHTS OUTPUT_DIR [OVERRIDES...]   (WEIGHTS=null: base model)
source "$(dirname "$0")/env.sh"

[ -d "$DATA/suites" ] || python -m comfa.data.prepare "$DATA"
python -m comfa.evaluate comfa.suite="$DATA/suites/evaluation.json" \
  comfa.output_dir="$2" runner.ckpt_path="$1" "${@:3}"
python -m comfa.summarize "$2"
