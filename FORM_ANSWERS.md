# Form answers (paste-ready; details and evidence in REPORT.md)

## Which model did you choose, and why that one over the others?
TrOCR-small-handwritten (open-weight, 62M), fine-tuned on the training split, with the encoder's top 2 layers
plus the decoder adapted. It's wrapped in lexicon-constrained rescoring and a calibrated abstention policy.

Compared on the same val images:
* zero-shot TrOCR-small: 3% exact with the lexicon;
* zero-shot TrOCR-base: 20% on 40 images; stopped early at ~22 s/img on CPU;
* fine-tuned decoder-only: 74.9%;
* fine-tuned top-2 encoder + decoder: 75.5%.

Zero-shot is unusable on doctors' handwriting, so fine-tuning is the main lever. The two fine-tunes tie on
accuracy. I picked the encoder-adapted one as a mild safety preference: 2.1% vs 2.4% wrong-real-medicine
rate at each model's own best threshold, CV utility 0.414 vs 0.335. The event counts are small. Small over base because of compute: only a laptop CPU was available, where full fine-tuning
of small already took 15 s/step. Fine-tuned base on a free T4 is my first next experiment. Lexicon rescoring
(score each nearby lexicon name by the model's own log p(name|image)) adds +12.6 pp over free decoding. It
also gives the posterior that drives abstention. A closed-set classifier was ruled out because 37.7% of test
images carry names that never appear in my train split.

## Your chosen model's results on your validation split
Split: 677 images, held out by blocks of consecutive files (≈ page/writer holdout).
Metrics: exact match (case/space-insensitive), plus a split of every error into "dangerous" (a different real
lexicon drug) vs "flagged" (not a real name, caught by a pharmacist). Headline: utility = (correct − 5·dangerous)/N.
* **Always commit** (`--threshold 0`): 75.5% exact, 24.5% dangerous. Seen names 87%, unseen names 27%.
* **Default calibrated policy** (threshold 0.64): 52.3% exact, **2.1% dangerous**, 45.6% flagged. 96.2% precision
  whenever it names a drug. Utility 0.419 (2-fold CV estimate 0.408).

Trust:
* Accuracy is solid for val (±1.7 pp) but optimistic for test. 37.7% of test images have unseen names vs 19% in val, so the
  seen/unseen-weighted estimate is ≈ 64% always-commit accuracy.
* The dangerous rate is low-trust: 14 events, CI ~1–3.4%, threshold picked on the same split, and ~4 of the 14
  are lexicon spelling variants of the same drug.
* The flag rate is the cost of λ=5 and a product decision.

## Describe your reward design and the strongest attempt to game it that you found
The reward scores the medicine a pharmacist would *read the output as*: nearest lexicon name at fuzzy ratio
≥ 80 with a clear margin, not the literal string.
* +1 exact
* +0.3 misspelt but unambiguously correct
* 0 explicit flag ("…?")
* −0.1 unflagged non-name
* −0.5 malformed (empty, homoglyphs or out-of-alphabet characters, zero-width characters, several names)
* **−5 reads as a different real drug, or is ambiguous between two**

Answering beats flagging iff p(correct) > 5/6, so the optimum is the calibrated policy.

Strongest attack: **misspell-laundering**. When unsure, output the guess with a letter doubled ("Napaa"). It is
not a lexicon string, so a literal-membership reward with CER partial credit never calls it dangerous. On real
val outputs it scored 0.551 vs 0.579 for honest flagging, a tie, while causing **12× the real harm** (24.7% vs
2.1% read as a wrong drug). Zero-width characters tie the same way. Under the robust reward laundering scores
−0.641 vs 0.419 honest. None of the 7 attacks I ran (homoglyphs, hedging "A / B", empty, case tricks)
reaches honest. Known residual holes: label-variant noise, and the fuzzy "what a human reads" judge.

## Is RL worth running on this model? What did you measure to decide?
Yes, but after cheaper fixes. I measured:
* Lexicon candidates: acc@1 75.5% vs oracle@3 86.6% / oracle@15 92.5%. Unseen names: 27% vs **82%**.
* 8 samples per image on 160 val images: **54% of groups have reward variance**, so GRPO gets gradient on
  about half the prompts.
* pass@1 62.5% vs pass@8 68.8% (78.8% after lexicon snap). Best-of-8 reward +0.54 vs greedy −0.15.
* ECE 0.17: badly overconfident.
* 31% of groups have no correct sample, so no signal there.
* The flag token is never sampled, so it needs an SFT warm-start.

So there is a real signal (ranking and calibration). But the biggest gap, unseen names, is mostly a
decoder-prior problem. That calls for synthetic renders of lexicon names first, then GRPO with the robust
reward and a KL to SFT, gated on the dangerous rate at fixed coverage.

## If you had 5 more hours, what would you do next?
1. Full fine-tune TrOCR-base on a free T4 (zero-shot base already reads 2.7× better than small).
2. Synthetic handwriting-font renders of every lexicon name, aimed at the unseen-name part of the test set.
3. Prior-corrected rescoring: subtract log p(name | blank image).
4. Run the GRPO plan (flag warm-start, then robust reward) and report the dangerous rate at matched coverage.
5. A pharmacist-curated synonym map to clean both metric and reward (never merging dose variants).

## Time spent
3–5 hours
