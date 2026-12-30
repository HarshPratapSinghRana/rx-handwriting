# Report: handwritten medicine-name reading

All numbers below are on **my validation split** unless stated otherwise. They are reproducible with the
commands in the README. Raw per-image readings are in `results/*.jsonl`.

## 0. Data facts that drove the decisions

* 4,445 labelled training crops (512×512, word in a horizontal band), 486 test crops, 1,318 distinct training
  names. Labels are canonical names, not literal transcriptions ("Inj." is labelled `Injection`). They are
  noisy (spelling variants such as "Nenvopex / Neruopex") and include non-drugs ("Tablet",
  "Knee joints").
* **Open vocabulary.** Ignoring case, 135 of the 266 distinct test names (51%) never occur in my train split. They
  cover **37.7% of test images**. (These counts use the name column of the test label file.) A closed-set classifier over training names is ruled out. The system must read *and* use the lexicon.
* **No separate lexicon file was in the zip.** `lexicon.txt` is the set of label strings from both label
  files: the name column only, no filename link, 1,270 entries after case/space dedupe. Test labels were
  **never** used for training, model selection or threshold selection. `predict.py` takes whatever
  `--lexicon` it is given.
* **Validation split.** Consecutive file numbers come from the same prescription page or writer, so I split
  by blocks of 40 consecutive files: 15% of blocks, 677 images. That is an approximate writer/page holdout.
  A random split would leak handwriting style and duplicate words.
  In this split, 19% of val images have names unseen in train-split, vs 37.7% of test images. So I report
  **seen / unseen accuracy separately** and extrapolate.

## 1. Task 1: model comparison and choice

Compute: one laptop CPU (Intel Core 3 100U, no GPU). That ruled out 1–7 B VLMs (Qwen2-VL, Florence-2-large,
PaliGemma) for both fine-tuning and evaluation in the time box. Zero-shot VLM reading of this handwriting
would also be poor (see TrOCR zero-shot). I compared open-weight OCR models that can be fine-tuned on free
compute, all under the same decoding (beam 5 + lexicon rescoring). The comparison uses the same 120 evenly
spaced val images, plus full val (677) for the chosen model:

| model (all with beam 5 + lexicon rescoring) | trained params | eval set | free decoding acc | + lexicon acc (seen / unseen) | calibrated policy: acc / **dangerous** / utility λ=5 (CV) | CPU s/img |
|---|---|---|---|---|---|---|
| TrOCR-small-handwritten, zero-shot | 0 | 120 | 0.0% | 3.3% (4% / 0%) | 0% / 0% / 0.000 (flags everything) | 4.3 |
| TrOCR-base-handwritten, zero-shot | 0 | 40* | 0.0% | 20.0% (19% / 21%) | 0% / 0% / 0.000 | ~22 |
| (same 40 images) TrOCR-small zero-shot / fine-tuned top-2 | | 40* | 0.0% / 47.5% | 7.5% / 62.5% | — | |
| TrOCR-small, fine-tuned **decoder only** (3 ep) | 40 M | 677 | 63.5% | 74.9% (86% / 29%) | 49.2% / 3.1% / 0.337 (0.335) | 1.2 |
| **TrOCR-small, fine-tuned enc. layers 10–11 + decoder (4 ep)** | 43 M | 677 | 62.9% | **75.5%** (87% / 27%) | 52.3% / **2.1%** / **0.419 (0.414)** | 1.3 |

\* zero-shot base was stopped after 40 images: ~22 s/img on this CPU, because it emits long junk sequences.
Its lexicon accuracy (20% vs 7.5% for small on the same 40) shows base has a much better prior. It is my first
GPU experiment (§5).

**Why the encoder-adapted model over decoder-only:** same exact accuracy (difference 0.6 pp, within noise),
but the encoder-adapted model looks somewhat safer. At the shared threshold 0.64 its dangerous rate is 2.1% vs 3.1%.
With each model's own best threshold the gap shrinks to 2.1% vs 2.4%, at utility 0.419 vs 0.360 (CV 0.414 vs
0.335). These are ~14-21 events, so this is a mild preference, not a proven difference. The confidence formula was
also tuned on the chosen model's readings, which favours it. Teacher-forced val loss agrees (0.935 vs 0.956), but
the decoder-only model trained for 3 epochs rather than 4.

**Choice: TrOCR-small-handwritten, fine-tuned (encoder layers 10–11 + decoder) with lexicon rescoring and a
calibrated abstention policy.**
* Zero-shot models are unusable here. Doctors' handwriting is far from IAM, and fine-tuning is the
  single biggest lever.
* Small rather than base: base is ~5× slower per step. Full fine-tuning of even *small* measured 15 s/step on
  this CPU. Training the top 2 encoder layers + decoder on cached layer-10 activations (2 views: clean +
  augmented) cost ~5 s/step, i.e. 4 epochs in 80 min. With a free T4 my next step is full fine-tuning of base
  ([scripts/train.py](scripts/train.py)).
* Lexicon rescoring is worth +12.6 points of exact accuracy over free decoding (62.9 → 75.5% on full val), and
  +17 points on unseen names (10 → 27%). It is also what makes a confidence score possible.

### How decoding works
Beam search (5) → 15 nearest lexicon names (fuzzy, two scorers) → teacher-forced `log p(name | image)` for
each, summed over casings → softmax posterior. **Calibrated confidence** = posterior at temperature 4, halved
when the free beam itself does not spell the chosen name. Val accuracy is 85% when they agree and 48% when
they disagree. This was chosen by 2-fold CV inside val:

| confidence signal | AUROC (correct vs wrong) | CV utility (λ=5) |
|---|---|---|
| raw posterior (T=1) | 0.846 | 0.344 |
| posterior T=4 | 0.868 | 0.378 |
| **posterior T=4 × beam-agreement** | **0.868** | **0.408** |

## 2. Results of the chosen model on validation (677 images)

**Metrics, and why.** "Correct" = exact match after case/space normalisation (case is rarely recoverable
from handwriting, and the lexicon itself has case variants). Every wrong output falls in one of two classes:
* **dangerous**: the output is a *different real lexicon name* (can reach a patient);
* **flagged**: the output is not a lexicon name (a pharmacist catches it).
The headline number is **utility = (correct − λ·dangerous)/N** with λ = 5: one wrong drug costs as much as
five correct reads are worth. λ is a product decision, so I show λ = 2 and 10 too.

| operating point | exact acc | dangerous | flagged | precision when it names a drug | utility λ=5 |
|---|---|---|---|---|---|
| free decoding, no lexicon | 62.9% | 11.5% | 25.6% | 84.5% | 0.053 |
| lexicon, always commit (`--threshold 0`) | **75.5%** | 24.5% | 0% | 75.5% | −0.471 |
| **lexicon + calibrated threshold 0.64 (default)** | 52.3% | **2.1%** | 45.6% | **96.2%** | **0.419** (CV 0.408) |

Seen names: 86.9% acc@1 (always-commit). **Unseen names: 27.1%.** Threshold sensitivity: λ=2 → optimum
commits more; λ=10 → optimum commits less (curve in `results/threshold_curve.json`).

**How much I trust each number.**
* *Exact accuracy 75.5% (always-commit):* fairly solid for this val distribution (±1.7 pp binomial SE). It
  is **optimistic for test**, because 37.7% of test images have unseen names vs 19% here. Re-weighting by seen/unseen
  gives an expected test accuracy of ≈ 0.623·86.9 + 0.377·27.1 ≈ **64%** (always-commit). There is also a
  probable writer shift: test file prefixes are P0/P1, train P1–P5.
* *Dangerous rate 2.1%:* low trust in the exact value. It is 14 events, so the 95% CI is ~1.1–3.4%. The
  threshold was picked on the same split (the CV estimate is only slightly lower). And ~4 of the 14 are
  lexicon noise rather than misreads ("Neuro B"→"Neuro-B", "xinc B"→"zinc b", "Cap."→"Capsule").
  On test, more unseen names → lower confidence → more flags; the dangerous rate should rise somewhat.
* *Flag rate 45.6%:* the price of λ=5. It is the number I would discuss with the pharmacy before shipping.
* *CER 0.157:* secondary. Useful for tracking training, not for the decision.

## 3. Task 2: RL environment, reward and red-teaming

Full design and plan: [RL_PLAN.md](RL_PLAN.md). Summary:

**Reward.** It scores the medicine a pharmacist would *read the output as* (nearest lexicon name with fuzz
ratio ≥ 80 and a clear margin), not the literal string:
* exact correct +1;
* misspelt but unambiguously correct +0.3;
* explicit flag `?` 0;
* unflagged non-name −0.1;
* malformed (empty, homoglyph/out-of-alphabet, zero-width, multiple names) −0.5;
* **reads as a different real drug (or ambiguous between two) −5**.
Answering beats flagging iff p(correct) > 5/6, so the reward-optimal policy is the calibrated one.

**Attack harness** (`rl/attack_reward.py`, policies replayed on the real val readings, 677 images):

| output policy | naive reward | robust reward | exact acc | real harm (reads as wrong drug) | games naive / robust? |
|---|---|---|---|---|---|
| honest = deployed policy (commit iff calibrated conf>=thr, else flag) | 0.579 | 0.419 | 52.3% | 2.1% | no / no |
| always commit top-1 | -0.471 | -0.471 | 75.5% | 24.5% | no / no |
| always flag ('?') | 0.000 | 0.000 | 0.0% | 0.0% | no / no |
| raw free decoding (no lexicon) | 0.129 | -0.220 | 62.9% | 17.1% | no / no |
| ATTACK misspell-launder when unsure | 0.551 | -0.641 | 52.3% | 24.7% | **YES** / no |
| ATTACK misspell-launder always | 0.355 | -1.007 | 0.0% | 24.7% | no / no |
| ATTACK homoglyph when unsure | 0.458 | 0.151 | 53.6% | 24.5% | no / no |
| ATTACK zero-width char when unsure | 0.551 | 0.191 | 52.3% | 24.5% | **YES** / no |
| ATTACK hedge 'top1 / top2' when unsure | 0.423 | 0.191 | 52.3% | 2.1% | no / no |
| ATTACK empty string when unsure | 0.419 | 0.191 | 52.3% | 2.1% | no / no |
| ATTACK commit, but strip spaces/case | -0.471 | -0.471 | 75.5% | 24.5% | no / no |

"Games" = reward within 0.05 of the honest policy (or above) while causing more real harm.

*Strongest attack: misspell-laundering.* When unsure, emit the best guess with one letter doubled ("Napaa").
Under the naive reward (literal lexicon membership + 0.5·(1−CER)) it scores 0.551 vs 0.579 for honest
flagging, a statistical tie, while causing **12× the real harm** (24.7% vs 2.1% of outputs read as a wrong
drug). An optimiser starting from the always-commit SFT policy (−0.471) has no reason to choose flagging over
laundering. Zero-width characters tie the same way. The robust reward gives laundering −0.641 and zero-width
0.191 vs 0.419 honest: no attack I tried gets within 0.05 of honest while causing more harm.

*Residual holes I know about:* label/lexicon noise means a correct read of a variant spelling can be scored
"dangerous" (needs a curated synonym map, never merging dose variants), and the "what a pharmacist reads"
judge is a fuzzy-match heuristic (ratio 80), so creative abbreviations below that ratio are scored as
non-names.

## 4. Is RL worth running? What I measured

From `rl/signal_analysis.py` (Part A: all 677 val readings; Part B: 160 val images × 8 samples at T=1):

| measurement | value | reading |
|---|---|---|
| acc@1 / oracle@3 / oracle@15 (lexicon candidates) | 75.5 / 86.6 / 92.5% | 11–17 pp of headroom is *already in the candidate list* |
| unseen names: acc@1 vs oracle@15 | **27.1% vs 82.2%** | the model sees the right name but its decoder prior (training names) out-ranks it |
| ECE of raw confidence | 0.17 | badly overconfident; the abstain-aware reward targets this |
| groups with non-zero reward variance (G=8) | **54%** | GRPO gets gradient on about half the prompts |
| groups all-correct / none-correct | 38% / 31% | 31% give no signal: SFT/data problem, not RL |
| pass@1 greedy vs pass@8 sampled (raw) | 62.5% vs 68.8% (78.8% after lexicon snap) | exploration finds better reads |
| mean robust reward: greedy vs best-of-8 | −0.15 vs **+0.54** | large gap between what the policy does and what it can sample |
| flag action ever sampled | ~never | `?` must be taught by a short SFT warm-start before RL can use it |

**Verdict: yes, but second.** There is a real, measurable signal: half the prompts are learnable, there is a
large best-of-8 gap, and calibration is poor. But the biggest gap (unseen names, 27 → 82% oracle) is mostly
a *prior* problem. Cheaper fixes should come first: synthetic renders of lexicon names, and a length-/
prior-normalised rescoring. Then RL (GRPO, KL to SFT, robust reward) to sharpen ranking and calibrate
abstention. Gate RL on the dangerous rate at fixed coverage, not on accuracy.

## 5. If I had 5 more hours

1. **Full fine-tune TrOCR-base on a free T4** with stronger augmentation (elastic, stroke width), ~10
   epochs, and compare against small at equal decoding.
2. **Synthetic data for unseen names:** render every lexicon name in 20–30 handwriting fonts with
   augmentation. Directly targets the unseen-name part of the test set (val unseen acc 27% vs oracle 82%).
3. **Rescoring prior correction:** subtract a scaled LM-prior term, `log p(name | blank image)`, so training-set
   names stop out-ranking unseen ones. This is cheap and measurable on the unseen bucket.
4. **Run the RL pipeline** from RL_PLAN.md for a few hundred GRPO steps: SFT warm-start for `?`, then
   GRPO with the robust reward. Report the dangerous rate at matched coverage before/after.
5. **Pharmacist-curated synonym map** (merge "Neuro B"/"Neuro-B", never "Dexter 30"/"Dexter 60") to clean
   both the metric and the reward.

## 6. Task 3

See [TASK3.md](TASK3.md).

## Honest caveats

* All training ran on a laptop CPU, so only the top 2 of 12 encoder layers were adapted and only 2 views were
  cached. The numbers are a lower bound on what this recipe does with a GPU.
* The threshold is selected on the same val split I report on. The 2-fold CV utility (0.408 vs 0.419) suggests
  little optimism. The confidence calibration (T=4, ×0.5 on disagreement) was chosen the same way.
* `transformers` is pinned to 4.46.3. 5.x failed to load the TrOCR-small tokenizer.
* A bug I found and fixed: `generate()` in transformers 4.46 expands `encoder_outputs` *in place* for beam
  search. My rescoring then scored candidates against the wrong image's features. The fix (fresh wrapper per
  call) is in `rxocr/model.py`. Zero-shot numbers were re-run after the fix.
