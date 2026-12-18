#!/usr/bin/env bash
# Task definitions, states reached by executing each atomic task, and handoff states.
source "$(dirname "$0")/env.sh"

python -m comfa.data.prepare "$DATA"
python -m comfa.evaluate comfa.suite="$DATA/suites/captures.json" \
  comfa.output_dir="$COLLECT/captures" env.eval.max_episode_steps=320 \
  comfa.save_success_states=True
python -m comfa.data.handoffs "$DATA" "$COLLECT/captures"
