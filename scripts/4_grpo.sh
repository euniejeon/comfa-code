#!/usr/bin/env bash
# GRPO over handoff states with success-prefix guidance for bottleneck transitions.
source "$(dirname "$0")/env.sh"

collect transitions "$COLLECT/transitions_sft" "$SELF_COLLECTED_SFT" comfa.save_episodes=True
python -m comfa.data.filter "$COLLECT/transitions_sft" --output "$COLLECT/transitions_sft/kept"

SEARCH=$COLLECT/prefix_search
for round in 1 2 3; do
  python -m comfa.data.collection prefix_search "$DATA" "$SEARCH" "$round"
  collect "prefix_search_round$round" "$SEARCH/round$round" "$SELF_COLLECTED_SFT" \
    comfa.save_snapshots=True
done
python -m comfa.data.prefix_bank "$DATA" "$SEARCH"

python -m comfa.data.replay "$COLLECT/relabeled/episodes" "$COLLECT/transitions_ppo/kept" \
  "$COLLECT/transitions_sft/kept" --output "$OUT/grpo/replay"
python -m comfa.train_rl --config-name grpo comfa.suite="$DATA/suites/grpo.json" \
  comfa.run_dir="$OUT/grpo" runner.ckpt_path="$SELF_COLLECTED_SFT" \
  env.train.comfa.prefix.bank="$SEARCH/bank.json"
