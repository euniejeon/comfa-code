#!/usr/bin/env bash
# Runs all stages in order; the final policy is outputs/final_sft/full_weights.pt.
set -euo pipefail
cd "$(dirname "$0")"
for stage in 0_prepare 1_relabeled_sft 2_ppo 3_self_collected_sft 4_grpo 5_final_sft; do
  bash "$stage.sh"
done
