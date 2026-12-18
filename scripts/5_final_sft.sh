#!/usr/bin/env bash
# Final SFT on two-task and three-task transitions of the GRPO policy.
source "$(dirname "$0")/env.sh"

collect transitions "$COLLECT/transitions_grpo" "$GRPO" comfa.save_episodes=True
python -m comfa.data.filter "$COLLECT/transitions_grpo" --output "$COLLECT/transitions_grpo/kept"

python -m comfa.data.collection triple_second "$DATA"
collect triple_second "$COLLECT/triple_second" "$GRPO" comfa.save_episodes=True \
  comfa.save_success_states=True
python -m comfa.data.collection triple_third "$DATA" "$COLLECT/triple_second"
collect triple_third "$COLLECT/triple_third" "$GRPO" comfa.save_episodes=True
python -m comfa.data.filter "$COLLECT/triple_second" "$COLLECT/triple_third" \
  --output "$COLLECT/triples_kept"

sft "$OUT/final_sft" --init "$GRPO" --triple-share 0.3 \
  --data "$COLLECT/relabeled/episodes" "$COLLECT/transitions_grpo/kept" \
  "$COLLECT/transitions_grpo/kept" "$COLLECT/triples_kept"
