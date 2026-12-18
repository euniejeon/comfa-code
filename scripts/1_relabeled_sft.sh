#!/usr/bin/env bash
# Atomic rollouts of the base policy, relabeled with composite instructions.
source "$(dirname "$0")/env.sh"

python -m comfa.data.collection relabeled "$DATA"
collect relabeled "$COLLECT/relabeled" null comfa.save_episodes=True
sft "$OUT/relabeled_sft" --data "$COLLECT/relabeled/episodes"
