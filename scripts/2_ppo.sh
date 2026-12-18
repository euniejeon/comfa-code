#!/usr/bin/env bash
# PPO with a curriculum over constructed handoffs and the SFT anchor.
source "$(dirname "$0")/env.sh"

python -m comfa.data.replay "$COLLECT/relabeled/episodes" --output "$OUT/ppo/replay"
python -m comfa.train_rl --config-name ppo comfa.suite="$DATA/suites/ppo.json" \
  comfa.run_dir="$OUT/ppo" runner.ckpt_path="$RELABELED_SFT"
