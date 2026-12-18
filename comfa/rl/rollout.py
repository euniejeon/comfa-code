"""Rollout worker shared by training, data collection and evaluation."""

from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


class ComfaRolloutWorker(MultiStepRolloutWorker):
    """Optionally keeps the exploration noise of training during evaluation."""

    def predict(self, env_obs, mode="train"):
        if self.cfg.rollout.get("stochastic_eval", False):
            mode = "train"
        actions, result = super().predict(env_obs, mode=mode)
        if "group_key" in env_obs:
            result["forward_inputs"]["group_key"] = env_obs["group_key"]
        return actions, result
