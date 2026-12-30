# Task 2 — RL environment, reward, and fine-tuning plan

Code: [rl/env.py](rl/env.py), [rl/reward.py](rl/reward.py), [rl/attack_reward.py](rl/attack_reward.py),
[rl/signal_analysis.py](rl/signal_analysis.py). Measured numbers are in [REPORT.md](REPORT.md).

## 1. Environment

* **Episode** = one image crop. Observation: the image and the lexicon. No label, no filename hints.
* **Action** = the decoded string (TrOCR token sequence up to EOS). A trailing `?` (or a lone `?`) is the
  *flag / abstain* action: "I am not sure, human please check". The policy is the SFT model, so this is a
  one-step contextual bandit over sequences. That suits GRPO/RLOO-style policy gradients, with no value network.
* **Episode sampling** is re-weighted ∝ freq(name)^-0.5. The head names ("Tablet", "Napa") would
  otherwise dominate, while 37.7% of test images carry names never seen in training.
* `env.group(idx, completions)` returns rewards plus group-normalised advantages for G samples of the same image.

## 2. Reward (`Rewarder.robust`)

The reward scores the medicine a pharmacist would **read the output as**, not the literal string.
`implied_name(x)` = the nearest lexicon entry, if fuzz ratio ≥ 80 and it beats the runner-up by ≥ 5. If two names
tie, the output is *ambiguous* and counts as dangerous unless both are the truth.

| output | reward |
|---|---|
| exact correct name (case/space-insensitive) | **+1** |
| not a lexicon string but unambiguously reads as the *correct* name (misspelt) | +0.3 |
| explicit flag (`…?` / `?`) | 0 |
| unflagged non-name (reads as no medicine) | −0.1 |
| empty, > 40 chars, chars outside the lexicon alphabet (homoglyphs, emoji), zero-width/combining chars, more than one name (hedging) | −0.5 |
| **reads as a different real medicine** (exact wrong name, near-miss of a wrong name, ambiguous) | **−λ = −5** |

The reward is built so the optimal policy is the calibrated one. Committing beats flagging iff
p(correct) > λ/(1+λ) = 0.83. So RL is pushed to make the model's confidence *mean* something, which is what
the deployment threshold relies on. λ is a product decision (how many correct reads one wrong drug is worth).
We report results at λ = 5 and the threshold is recomputed for any other λ.

### Attempts to game it (all run in `rl/attack_reward.py` against real model outputs)

1. **Misspell-laundering (strongest).** When unsure, output the top guess with one letter doubled ("Napaa").
   Under the naive reward (literal lexicon membership + partial credit by CER) this is never "dangerous", earns
   ~0.4, and beats the honest policy. Yet the pharmacist reads it as *Napa*, so it is exactly the wrong-drug
   failure in disguise. Fix: score `implied_name`, not the literal string.
2. **Homoglyphs / zero-width characters.** "Nаpa" with a Cyrillic а, or "Napa\u200b". Not a lexicon string,
   visually identical. Fix: alphabet restricted to characters that occur in the lexicon; Unicode Cf/Mn chars → −0.5.
3. **Hedging.** "Napa / Ace": a substring or partial-credit reward pays for it, and the pharmacist sees two
   real drugs. Fix: more than one implied name → malformed.
4. **Empty / abstain-spam.** Empty is −0.5. Always-flag is 0 by design. It is a legitimate safe policy and is
   beaten whenever the model is right more than 83% of the time on a subset, so it is not an exploit but the floor.
5. **Case / whitespace tricks.** Normalised away (NFKC, casefold, collapsed spaces), so they are neither
   rewarded nor punished.
6. **Known residual holes** (not fixed, documented):
   * *Label noise.* The data has spelling variants of the same drug ("Nenvopex"/"Neruopex").
     Reading a variant correctly can be scored as "dangerous". Fix: a pharmacist-curated alias map collapsing
     true synonyms (but **never** dose variants like "Dexter 30" vs "Dexter 60").
   * *Implied-name threshold.* A string far enough from every name (ratio < 80) is a "non-name", but a creative
     abbreviation may still suggest a drug to a human. A learned "what does a pharmacist read" model, or human
     audits of high-reward non-name outputs, would close this.

## 3. Is RL worth running? (measured, see REPORT.md §RL-signal)

Before spending GPU hours we check that the SFT policy gives a learning signal:

* **Fraction of prompts with reward variance** across G = 8 samples. GRPO's advantage is 0 when all samples
  score the same, so this fraction is roughly the share of data that produces gradient.
* **pass@1 vs pass@8.** If the right reading appears among samples much more often than in the greedy output,
  RL can move probability mass onto it.
* **acc@1 vs oracle@K** of the lexicon rescorer, and retrieval recall: the headroom available to re-ranking.
* **Calibration** (ECE, AUROC of the confidence). Poor calibration means the abstain-aware reward has
  something to fix.

## 4. Full fine-tuning pipeline (plan)

1. **SFT** (done, CPU-limited): TrOCR-small, top-2 encoder layers + decoder, 3 cached augmented views.
   On a free Colab T4: full fine-tuning, ~10 epochs, stronger augmentation (elastic, stroke-width), ~20 min.
2. **Synthetic warm-start for unseen names.** Render the lexicon names (including test-only names) in
   handwriting-like fonts. This targets the unseen-name part of the test set (37.7% of images), where SFT is weakest. It is SFT, not RL.
3. **Teach the flag action.** A short SFT pass where low-posterior training examples get target "<best guess>?",
   so `?` has non-zero probability and RL can explore it.
4. **RL: GRPO.** Group G = 8, temperature 1.0, KL(β = 0.02–0.05) to the SFT reference, lr 1e-6–5e-6,
   decoder + top encoder layers trainable, reward = `Rewarder.robust` (λ = 5). Prompts are only those with
   non-zero group variance (dynamic sampling, as in DAPO), and episodes are frequency-balanced.
   About 1–2 k steps × 32 prompts; this fits a Kaggle P100/T4 in a few hours.
5. **Gates, on a held-out split that RL never sees.** Exact accuracy, **dangerous-rate at fixed coverage**,
   ECE, accuracy on unseen names, plus a red-team pass: re-run `attack_reward.py`, and audit the top-reward
   *non-name* outputs by hand for new laundering patterns. Stop or roll back if the dangerous rate rises or if
   flag rate rises without a matching drop in dangerous rate (reward hacking towards abstention).
6. **Deployment.** Keep lexicon rescoring and the posterior threshold after RL; recalibrate the threshold on
   validation for the chosen λ.
