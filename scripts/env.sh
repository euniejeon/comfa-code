# Environment and helpers shared by all stages. Sourced by the other scripts.
set -euo pipefail

export COMFA_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export COMFA_BASE_MODEL=${COMFA_BASE_MODEL:-$COMFA_ROOT/checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT}
OUT=${COMFA_OUTPUTS:-$COMFA_ROOT/outputs}
DATA=$OUT/data
COLLECT=$OUT/collect
NUM_GPUS=${NUM_GPUS:-$(nvidia-smi --list-gpus | wc -l)}

export PYTHONPATH=${PYTHONPATH:-}
source "$COMFA_ROOT/third_party/RLinf/.venv/bin/activate"
export EMBODIED_PATH=$COMFA_ROOT/third_party/RLinf/examples/embodiment
export PYTHONPATH=$COMFA_ROOT:$COMFA_ROOT/third_party/RLinf:$PYTHONPATH
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl RAY_ADDRESS=local
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RELABELED_SFT=$OUT/relabeled_sft/full_weights.pt
PPO=$OUT/ppo/train/checkpoints/global_step_20/actor/model_state_dict/full_weights.pt
SELF_COLLECTED_SFT=$OUT/self_collected_sft/full_weights.pt
GRPO=$OUT/grpo/train/checkpoints/global_step_10/actor/model_state_dict/full_weights.pt
FINAL=$OUT/final_sft/full_weights.pt

# collect SUITE OUTPUT_DIR WEIGHTS [OVERRIDES...]: atomic-length rollouts with exploration
collect() {
  python -m comfa.evaluate comfa.suite="$DATA/suites/$1.json" comfa.output_dir="$2" \
    runner.ckpt_path="$3" env.eval.max_episode_steps=320 rollout.stochastic_eval=True "${@:4}"
}

# sft OUTPUT_DIR [ARGS...]
sft() {
  torchrun --standalone --nproc_per_node="$NUM_GPUS" -m comfa.sft.train --output "$1" "${@:2}"
}
