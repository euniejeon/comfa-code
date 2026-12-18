# Composing from Atoms: Interleaved SFT-RL with Atomic-Length Rollouts for Compositional VLA Manipulation

<!--
[Ji Ha Jang](https://jeeit17.github.io/)\*<sup>1</sup>,
[Suh Yoon Jeon](https://euniejeon.github.io/)\*<sup>1</sup>,
Hyunjin Cho<sup>1</sup>,
Chaeeun Lee<sup>1</sup>,
YongHyeok Seo<sup>2,3</sup>,
Yuhyeon Hwang<sup>3</sup>,
Dongin Shin<sup>3</sup>,
[Se Young Chun](https://icl.snu.ac.kr/pi)<sup>1</sup>  
<sup>1</sup>Seoul National University, <sup>2</sup>Korea University,
<sup>3</sup>Korea Electronics Technology Institute (KETI)  
\*denotes equal contribution
-->

### [Project Page](https://euniejeon.github.io/comfa) <sub>(coming soon)</sub> | [Paper](https://arxiv.org/abs/XXXX.XXXXX) <sub>(coming soon)</sub>

<p align="center">
  <img src="assets/method.png" width="100%"/>
</p>

**Motivation.** Vision-language-action (VLA) policies perform individual atomic skills
reliably, yet **often fail when these skills must be chained into ordered composite tasks.**

**ComFa** teaches a VLA to chain its atomic skills using only atomic-length rollouts and no
composite demonstrations, in two parts:

- **Relabeled SFT.** Successful atomic rollouts relabeled with composite instructions teach
  the policy to switch to the next subtask once the previous one is visibly complete.
- **SFT-anchored RL.** RL explores the handoff states between subtasks, and SFT on the
  policy's own rollouts consolidates the discovered successes (PPO, then GRPO).

## Installation

Requirements: Linux, NVIDIA GPUs with EGL rendering (4 GPUs with 96 GB for training),
[uv](https://docs.astral.sh/uv/) and git.

```bash
git clone https://github.com/euniejeon/comfa-code.git && cd comfa-code
bash install.sh
source third_party/RLinf/.venv/bin/activate
hf download RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT \
  --local-dir checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT
```

The code builds on π0.5 and [RLinf](https://github.com/RLinf/RLinf). `install.sh` clones
RLinf at the tested commit into `third_party/`, applies `third_party/rlinf.patch` and
installs the package versions in `requirements.txt`.

## Usage

This repository contains the LIBERO-Goal setup. All outputs go to `outputs/` (set
`COMFA_OUTPUTS` to change it).

```bash
bash scripts/train.sh                                                       # all stages (4 GPUs)
bash scripts/evaluate.sh outputs/final_sft/full_weights.pt outputs/evaluation
bash scripts/evaluate.sh null outputs/evaluation_base                       # base policy
```

**Training.** `scripts/train.sh` runs the stages `scripts/0_prepare.sh` to
`scripts/5_final_sft.sh` in order; each can also be run on its own. The settings of the paper
are in `configs/`. With less GPU memory, reduce `actor.micro_batch_size`.

**Evaluation.** The protocol follows the paper, on held-out initial states. If memory is
insufficient, append e.g. `comfa.max_envs=96`.

**Released model.** The ComFa policy trained on LIBERO-Goal is available at
[Hugging Face](https://huggingface.co/euniejeon/comfa):

```bash
hf download euniejeon/comfa --local-dir checkpoints/comfa
bash scripts/evaluate.sh checkpoints/comfa/full_weights.pt outputs/evaluation_comfa
```

## Results

Success rates (%) on RoboLab-Blocks and LIBERO-Goal, for six two-task compositions and on
average over two-task, three-task and atomic tasks. By extending atomic skills to challenging
handoff states through interleaved SFT-RL, ComFa achieves the highest average compositional
success while preserving atomic-task performance.

<p align="center">
  <img src="assets/results_main.png" width="100%"/>
</p>

Success rates (%) on four additional suites: Suite 1 from RoboLab-Objects, Suites 2–3 from
LIBERO-90 and Suite 4 from RoboCasa365. ComFa consistently improves compositional success
across these suites, across diverse manipulation tasks and environments.

<p align="center">
  <img src="assets/results_suites.png" width="100%"/>
</p>

## Code structure

```
comfa/
  tasks.py, suite.py  atomic and composite tasks, start conditions
  envs/               environment, curriculum, success criterion
  rl/                 SFT anchor, advantages, actor and rollout workers
  sft/                relabeling and SFT training
  data/               start states, collection, filtering, prefix bank
  train_rl.py         PPO and GRPO
  evaluate.py         evaluation and data collection
configs/              training and evaluation settings
data/                 evaluation start states, curriculum initialization
assets/               figures
```
