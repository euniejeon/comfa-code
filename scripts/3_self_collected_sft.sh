#!/usr/bin/env bash
# Consolidates successful transitions from executed handoffs.
source "$(dirname "$0")/env.sh"

python -m comfa.data.collection transitions "$DATA"
collect transitions "$COLLECT/transitions_ppo" "$PPO" comfa.save_episodes=True
python -m comfa.data.filter "$COLLECT/transitions_ppo" --output "$COLLECT/transitions_ppo/kept"
sft "$OUT/self_collected_sft" --init "$PPO" --data "$COLLECT/relabeled/episodes" \
  "$COLLECT/transitions_ppo/kept" "$COLLECT/transitions_ppo/kept"
