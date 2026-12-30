# Reading handwritten medicine names safely

Each image is a crop of one handwritten medicine name from a prescription. The system reads it and returns a
lexicon name, **or flags it** when unsure. A misspelt non-name is caught by a pharmacist; a confident
*wrong real medicine* can reach a patient. The whole design is built around that asymmetry.

* **Answers to the form questions, all numbers and the reasoning: [REPORT.md](REPORT.md)**
* RL environment, reward, red-teaming and fine-tuning plan: [RL_PLAN.md](RL_PLAN.md)

## Reproduce the predictions

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
git lfs install && git lfs pull                                           # model/model.safetensors (~250 MB) is stored with Git LFS
python predict.py --images <DIR> --lexicon <FILE> --out preds.csv
```

* CPU is enough (~1–2 s/image on a laptop CPU); a GPU is used automatically if present.
* `preds.csv` has columns `filename,prediction`.
* Default decision threshold comes from `model/decision.json` (selected on validation, λ = 5).
  `--threshold 0` always commits to a lexicon name (max exact-match, no flags).
* A flagged prediction is the best guess followed by `?` (e.g. `Napa?`). It is never a lexicon entry, so it
  cannot be mistaken for a confident read.
* The lexicon may be a plain text file (one name per line) or a CSV with a `name`/`Text` column.

The submitted [preds.csv](preds.csv) was produced by:

```bash
python predict.py --images data_raw/ds/Dataset/Test_Set_500 --lexicon lexicon.txt --out preds.csv
```

## How it works

1. **Preprocess.** Crop the 512×512 canvas to the ink bounding box and pad to aspect ≥ 2. TrOCR squashes
   every input to 384×384, so this keeps far more resolution on the strokes.
2. **Model.** `microsoft/trocr-small-handwritten` (62 M params, MIT licence), fine-tuned on the training split.
3. **Lexicon-constrained decoding.** Beam search (5 beams) gives free readings. The 15 nearest lexicon names
   to any beam (two fuzzy scorers) are each scored by the model's own teacher-forced
   `log p(name | image)` (summed over casings). A softmax over those scores gives a posterior.
4. **Safety policy.** Emit the top name iff posterior ≥ threshold; otherwise emit `best guess + "?"`.

## Retrain from scratch

The dataset is not in this repo (assessment rule). Unzip it to `data_raw/ds/Dataset/`, then:

```bash
pip install -r requirements-train.txt
python scripts/make_split.py                  # splits/train.csv, splits/val.csv, lexicon.txt
python scripts/cache_features.py --views 2    # DeiT layer-10 activations, clean + 1 augmented view
python scripts/train_cached.py --train_top 2 --views 2 --epochs 4 --lr 1e-4 --out runs/top2
python scripts/eval_model.py --model runs/top2/best --tag sft_top2_val
python scripts/select_threshold.py --readings results/sft_top2_val.jsonl --write runs/top2/best
python rl/attack_reward.py --readings results/sft_top2_val.jsonl
python rl/signal_analysis.py --model runs/top2/best --readings results/sft_top2_val.jsonl
```

Training only encoder layers 10–11 plus the decoder on cached activations was a compute decision.
Full fine-tuning measured 15 s/step on the CPU available, versus ~5 s/step for this setup.
[scripts/train.py](scripts/train.py) does full fine-tuning with on-the-fly augmentation for a GPU (Colab/Kaggle).

## Layout

```
predict.py              required entry point
rxocr/                  preprocessing, lexicon, TrOCR + lexicon rescoring, metrics
scripts/                split, caching, training, evaluation, threshold selection
rl/                     env.py, reward.py, attack_reward.py, signal_analysis.py
model/                  fine-tuned weights + decision.json
results/                cached readings and metric summaries
splits/, lexicon.txt    the validation split and lexicon used
```
