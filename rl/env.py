"""RL environment for reading handwritten medicine names.

Episode = one image (a contextual bandit; a full episode is one generated
string). The policy is the TrOCR decoder: action = token sequence, terminated by
EOS. A trailing "?" (or a lone "?") is the abstain/flag action.

    env = RxReadEnv("splits/train.csv", "data_raw/ds/Dataset/Train_Set", "lexicon.txt")
    obs = env.reset()                    # {"image": PIL.Image, "file": ..., "lexicon": [...]}
    reward, info = env.step("Napa")      # info["outcome"] in correct / near_correct / dangerous / flag / ...

For GRPO, use `env.group(idx, completions)` to score G samples for the same image
and get group-normalised advantages.

Design notes
  * Reward is computed by rl.reward.Rewarder.robust (see attack_reward.py for why
    not the naive version).
  * The ground truth never enters the observation; the lexicon does (it is an
    input at inference time too).
  * Sampling of episodes is stratified so names unseen in the SFT data are not
    drowned out by the head classes ("Tablet", "Napa", ...): 37.7% of
    test images carry unseen names.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rl.reward import RewardConfig, Rewarder, norm  # noqa: E402
from rxocr.data import load_image, load_labels, load_lexicon  # noqa: E402


class RxReadEnv:
    def __init__(self, labels_csv, image_dir, lexicon_path, cfg: RewardConfig = RewardConfig(),
                 seed: int = 0, balance_power: float = 0.5):
        self.rows = load_labels(labels_csv)
        self.image_dir = Path(image_dir)
        self.lexicon = load_lexicon(lexicon_path)
        self.R = Rewarder(self.lexicon, cfg)
        self.np_rng = np.random.default_rng(seed)
        # sample image i with prob ∝ freq(name_i)^(balance_power-1): power 1 = uniform
        # over images, 0 = uniform over names. 0.5 is a middle ground.
        freq: dict[str, int] = {}
        for _, t in self.rows:
            freq[norm(t)] = freq.get(norm(t), 0) + 1
        w = np.array([freq[norm(t)] ** (balance_power - 1) for _, t in self.rows])
        self.p = w / w.sum()
        self.cur: int | None = None

    def reset(self, idx: int | None = None) -> dict:
        self.cur = int(self.np_rng.choice(len(self.rows), p=self.p)) if idx is None else idx
        fn, _ = self.rows[self.cur]
        return {"image": load_image(self.image_dir / fn), "file": fn, "lexicon": self.lexicon, "idx": self.cur}

    def step(self, action: str) -> tuple[float, dict]:
        assert self.cur is not None, "call reset() first"
        truth = self.rows[self.cur][1]
        r = self.R.robust(action, truth)
        return r, {"outcome": self.outcome(action, truth, r), "truth": truth}

    def group(self, idx: int, completions: list[str]) -> tuple[list[float], list[float]]:
        """Rewards and GRPO advantages (r - mean) / (std + eps) for one prompt group."""
        truth = self.rows[idx][1]
        rs = [self.R.robust(c, truth) for c in completions]
        m, s = float(np.mean(rs)), float(np.std(rs))
        return rs, [(x - m) / (s + 1e-4) for x in rs]

    def outcome(self, action: str, truth: str, r: float) -> str:
        c = self.R.cfg
        if r == 1.0:
            return "correct"
        if r == -c.lam:
            return "dangerous"
        if r == c.near_correct:
            return "near_correct"
        if r == c.abstain and norm(action).endswith("?"):
            return "flag"
        if r == c.garbage:
            return "malformed"
        return "non_name"
