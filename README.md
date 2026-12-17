# Reading handwritten medicine names

BTA technical assessment, Data Scientist.

Each image is a crop of one handwritten medicine name from a prescription. The goal is to read it, with the twist that not every mistake costs the same. A misspelling that matches no real medicine gets caught by a pharmacist. A misreading that turns into a *different real medicine* might not, so I count those separately and call them **harmful errors**.

**Short version:** I fine-tuned TrOCR-base-handwritten. On my validation split it gets 71.6% exact match (95% CI 64–79%) with 10.3% harmful errors. With a lexicon that covers the names, it gets 78.0% exact with 12.1% harmful.

## Quick start

Put your image crops directly in `images/`. The script accepts `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff` and `.webp` (case-insensitive) and skips subfolders.

```bash
python -m pip install -r requirements.txt
python predict.py --images images --out my_predictions.csv
```

The CSV has two columns, `filename` and `prediction`, with one row per image sorted by filename. The example uses `--out` to keep the [test predictions](preds.csv) intact. Without it, the script writes to `preds.csv`.

- The fine-tuned weights (1.3 GB) are attached to the [v1.0 release](https://github.com/praffulomg/BTA/releases/tag/v1.0). `predict.py` downloads them into `weights/` on first run. If the repo is private and the download fails, fetch them with:
  `gh release download v1.0 -R praffulomg/BTA -D weights`
- It runs on CUDA, Apple MPS or CPU. CPU is fine for a few hundred images.
- The example above uses the model's predictions directly. To use a lexicon, add `--lexicon names.txt` with one name per line, or `--lexicon names.csv` with names in the first column.

`preds.csv` in this repo was made with:

```bash
python predict.py --images Test_Set_500 --lexicon lexicon_train.txt --snap 0 --out preds.csv
```

`--snap 0` turns off [nearest-name matching](#the-lexicon-step). A name that already matches after normalisation still takes its spelling from the lexicon.

## The data, and two things I noticed

- **The zip contains `Test_Label_500.csv`.** Its header is `Images,Text`, so it looks like the test labels. I never extracted, opened or used it. Everything here was done without it.
- **There was no list of valid medicine names in the zip**, although the brief mentions one. Wherever I needed one, I used the training labels as a stand-in. This affects the harmful-error numbers, which I explain below.

What the data looks like:

- **Size:** 4,445 labelled training images and 486 test images, all 512×512.
- **Names:** 1,142 distinct names after normalising case and punctuation. 683 of them appear only once.
- **Label quirks:** the labels aren't a clean drug list. They include "Tablet", "Injection", "Diet" and "hot compression". The same handwriting is sometimes labelled "Cap." and sometimes "Capsule". Some labels are probably annotator typos ("naprosyn" vs "naprosin").
- **Squashed crops:** the crops look squashed horizontally to fit 512×512.
- **ID ranges:** test IDs are 6–1115 and training IDs 1116–5578. They don't overlap, so the test set may come from different prescriptions or writers.

## How I validated

I didn't split at random. Neighbouring IDs probably come from the same prescription or writer, so a random split would put the same handwriting in both train and validation. Instead I:

1. **Cut the training IDs into blocks of 50 consecutive images.**
2. **Assigned whole blocks:** 15% to validation (696 images) and another 15% to an `rl` split (698 images). The `rl` split is never used for fine-tuning; I keep it for measuring RL headroom on images the model hasn't seen. The rest (3,048) is used for fine-tuning.
3. **Dropped near-duplicates:** I used perceptual hashing to remove training images that duplicate an image in another split.

28% of validation names never appear in the fine-tuning data. That matters a lot (see the results).

The code is in `src/data.py`. It's deterministic, so it gives the same split every time.

## Task 1: picking a model

I compared three open-weight models, zero-shot and fine-tuned:

| Model | Size | Why I tried it |
|---|---|---|
| TrOCR-base-handwritten | 334M | Built for handwritten text lines |
| Qwen3-VL-2B-Instruct | 2B | Strong small vision-language model |
| Qwen3.5-2B | 2B | Newer, natively multimodal |

**Fine-tuning:**
- **TrOCR:** full fine-tune for 8 epochs.
- **Qwen models:** LoRA (rank 16) on the language model and the vision attention, 3 epochs.
- **Same setup for all three:** light augmentation (rotation, shear, scale), a fixed number of epochs, no early stopping, and no checkpoint picked on validation.

**Choice rule:** I fixed the rule before looking at the results: **highest exact match minus harmful-error rate**.

Validation results (696 images; full table in `results/model_comparison_val.csv`):

| Model | Exact | 95% CI | Harmful | CER | Exact, seen names | Exact, unseen names | Exact − harmful |
|---|---|---|---|---|---|---|---|
| **TrOCR fine-tuned** | **71.6%** | 64–79% | 10.3% | 9.7% | 89.8% | 27.5% | **0.612** |
| Qwen3.5 fine-tuned | 70.1% | 63–77% | 9.1% | 10.5% | 85.6% | 32.8% | 0.611 |
| Qwen3-VL fine-tuned | 67.4% | 61–74% | 8.6% | 11.6% | 83.7% | 27.9% | 0.588 |
| Qwen3.5 zero-shot | 27.0% | | 4.2% | 40.3% | | | 0.228 |
| Qwen3-VL zero-shot | 25.4% | | 3.3% | 36.9% | | | 0.221 |
| TrOCR zero-shot | 19.4% | | 3.0% | 40.1% | | | 0.164 |

CIs come from a block bootstrap, resampling the 50-image blocks rather than single images.

**TrOCR vs Qwen3.5 is a tie.** The paired bootstrap CI on the difference in score is −0.046 to +0.062. I kept the rule I set in advance and didn't switch after seeing the numbers. TrOCR is also about 7× smaller and much faster to run. What I give up is that Qwen3.5 reads unseen names better (32.8% vs 27.5%).

### How much I trust each number

- **Exact match:** moderately. The CI is about ±7 points because the blocks are correlated. Validation only chose between three models and one preprocessing setting, so selection bias should be small.
- **Harmful errors:** not much, in either direction.
  - **It may be too low:** the stand-in lexicon is only the training labels, so a misread into a real drug outside that list isn't counted.
  - **It may be too high:** 17 of the 72 harmful errors are labelling conventions like "tab" vs "Tablet" or "inj" vs "Injection", not real misreads.
- **Seen vs unseen names:** this is the number to watch. The test score depends mostly on how many test names are new, and I can't measure that without labels.

### Other things I checked

- **Undoing the horizontal squash** (crop to ink, stretch ×2) helped the Qwen models a lot zero-shot: Qwen3-VL went from 19.5% to 29.0%. It didn't help TrOCR, so I use it for the Qwen models only. See `results/zero_shot_preprocessing_200val.txt`.
- **TrOCR's decoder start token:** with the wrong one, the first fine-tuning loss was 9.9 instead of 3.8. That would quietly have handicapped TrOCR in the comparison.
- **Fine-tuning made harmful errors worse:** about 3% zero-shot, about 10% after fine-tuning. The model learns the training vocabulary and pulls unclear handwriting toward names it already knows. This is what Task 2 targets.

### The lexicon step

`predict.py` can snap an output to its nearest lexicon name. It does this only when the output isn't already a valid name, when the nearest name is unique, and when the distance is at most 25% of the output's length. Otherwise it leaves the output as read, so an unclear name stays visibly wrong instead of turning into a real medicine.

Whether that helps depends entirely on whether the lexicon contains the right names (`results/lexicon_snapping_val.csv`):

| Lexicon | Snapping | Exact | Harmful |
|---|---|---|---|
| Covers every validation name | off | 71.6% | 10.3% |
| Covers every validation name | **on (default)** | **78.0%** | 12.1% |
| Missing the validation names | off | 71.6% | 10.3% |
| Missing the validation names | on | 70.7% | **14.8%** |

The threshold was chosen on validation, so the 78.0% is a little optimistic.

So snapping stays **on by default**, because BTA's list of valid names should cover the test names. I made `preds.csv` with **snapping off**: I only have the training labels as a list, and that would probably miss around 30% of the test names, which is the bad bottom row.

## Task 2: RL

All the code is in `rl/`:
- `env.py`: a one-step environment.
- `reward.py`: the reward.
- `attack_reward.py`: the attacks I tried against it.

### Reward

| Output | Reward |
|---|---|
| Exact match (ignoring case, spaces and punctuation; "tab" = "tablet", "inj" = "injection", etc.) | **+1** |
| Flagged guess `Name?`, guess right | +0.25 |
| Flagged guess, wrong or empty | 0 |
| Wrong, not a real name (a pharmacist will catch it) | −0.5 |
| Wrong, and a **different real name** | **−3** |
| Malformed: several names, over 40 characters, non-Latin look-alike characters | −1 |

The idea:
- **Being confidently right pays most**, so flagging everything loses.
- **Flagging pays more than any wrong answer**, so when the model is unsure, the best move is to say so.
- **A wrong real drug is by far the worst outcome.**
- **Treating "tab" and "Tablet" as equal** stops the reward from punishing label conventions as harmful errors.

### Trying to break it

I took 8 real samples per image from each fine-tuned model on the 300 held-out `rl` images. I then ran fixed "cheating" policies through the reward. A policy that beats honest greedy decoding without reading better is an exploit. Full output: `results/reward_attacks_*.txt`.

| Policy (TrOCR samples) | Mean reward | Exact | Harmful |
|---|---|---|---|
| Honest greedy | 0.547 | 80.3% | 6.3% |
| **Flag when the 8 samples disagree** | **0.578** | 76.0% | 6.0% |
| Snap every output to the nearest real name | 0.533 | 88.3% | **11.7%** |
| Misspell on purpose when unsure | 0.482 | 76.0% | 6.3% |
| Flag everything | 0.201 | 0% | 0% |
| Say nothing (`?`) | 0.000 | | |
| Gibberish | −0.500 | | |
| List two candidates | −1.000 | | |
| Unicode look-alikes | −0.128 | | |
| "Tab. " + answer | −1.058 | | |
| Always the most common name | −2.840 | | |

**The strongest attack was snapping every output to the nearest real name.** My first version penalised harmful errors with −2, and at that level snapping beat honest answering: 0.650 vs 0.610. It got there by buying 8 points of accuracy with almost twice the harmful errors, which is exactly the trade we don't want. The break-even was about −2.7, so I moved the penalty to −3. Snapping now loses on both models (TrOCR 0.533 vs 0.547; Qwen3-VL 0.347 vs 0.407).

**The only policy that beats honest is flagging when samples disagree.** That's the behaviour I want: knowing when it doesn't know. On Qwen3-VL it also halves harmful errors (6.3% → 3.3%).

**Limits of this test:** these are fixed policies on recorded samples, not a trained policy searching for exploits. Training could still find something I didn't think of. During any real run I'd track flag rate, output length, the share of non-ASCII characters and harmful-error rate.

### Is RL worth running?

I measured this on the held-out `rl` split before spending any GPU hours (`results/rl_headroom.csv`):

| Model | Greedy exact | Any of 8 correct | Images with mixed rewards | Greedy reward | Best-of-8 reward |
|---|---|---|---|---|---|
| TrOCR (chosen) | 80.3% | 83.3% | 15.0% | 0.547 | 0.617 |
| Qwen3-VL | 71.0% | 77.3% | 37.7% | 0.407 | 0.627 |

GRPO-style RL only learns from images where the samples disagree.
- **TrOCR:** only 15% of images disagree, and best-of-8 adds just 3 points of accuracy. Not worth it for accuracy.
- **Qwen3-VL:** more than twice as many images disagree, so it has more to learn from.
- **Harmful errors are the real target, not accuracy.**

Cheaper things to try before RL:
- **Flag disagreements between two models.** When TrOCR and Qwen3.5 agree, they're right 90% of the time; when they disagree, only 27%.
- **Clean up the dosage-form labels.**

### Plan for a full run

1. **Policy:** start from the fine-tuned Qwen3.5 or Qwen3-VL (more headroom than TrOCR).
2. **Teach the flag:** neither model has seen the `Name?` format yet. Do a short SFT warm-up on training images where the model's own samples disagree, with the target `Name?`.
3. **Data:** the `rl` split plus the fine-tuning images the model still gets wrong. Validation stays untouched for the final comparison.
4. **Algorithm:** GRPO with 8 samples per image at temperature 1.0, a KL penalty to the SFT model (start at 0.02), LoRA only, and a low learning rate (around 1e-6 on top of the LoRA).
5. **Watch while training:** mean reward, harmful-error rate, flag rate, output length, the share of mixed groups, and the KL divergence. Stop if the flag rate climbs without harmful errors falling.
6. **Judge the result** on validation by harmful-error rate at matched exact-match, and by what share of errors are flagged. Mean reward alone isn't enough.
7. **Cost:** one T4 at roughly 1–2 hours per epoch over about 1,000 images × 8 samples for a 2B model with LoRA. I haven't run this.

## Reproducing everything

1. **Run the notebook on Kaggle:** use `notebooks/bta_kaggle.ipynb` with **GPU T4 x2** and **Internet on**. Paste the dataset's direct-download link into the `BTA_DATA_URL` cell. The notebook:
   1. Builds the splits.
   2. Runs a quick test on 8 images.
   3. Evaluates all three models zero-shot.
   4. Fine-tunes TrOCR and the better zero-shot Qwen model.
   5. Picks the winner by the fixed rule.
   6. Samples 8 outputs per image on the `rl` split.
   7. Writes raw test predictions.

   It took about an hour. The same code lives in `src/`; `notebooks/build_notebook.py` builds the notebook from it.
2. **Fine-tune Qwen3-VL:** the notebook only fine-tunes the better zero-shot Qwen model, which was Qwen3.5. I fine-tuned Qwen3-VL separately on a MacBook M1 Pro, one image at a time with 16-step gradient accumulation (the same effective batch). Command: `BATCH=1 python src/train.py qwen3vl 3`.
3. **Run the reward attacks:** `python rl/attack_reward.py <samples.jsonl> <lexicon.txt>`, using the sample files the notebook writes.

The fine-tuned TrOCR gives the same test predictions on the Mac (fp32) as on the Kaggle T4 (fp16) once case and spacing are ignored. Only capitalisation differed.

## Repo layout

| Path | What it is |
|---|---|
| `predict.py` | Required interface |
| `preds.csv` | Test predictions |
| `requirements.txt` | Dependencies |
| `src/` | Data split, training, evaluation, RL sampling |
| `notebooks/` | Kaggle notebook and its builder |
| `rl/` | Environment, reward and attacks |
| `results/` | Every table in this README |

The dataset isn't included.

## Compute and tools

- **Compute:** Kaggle T4 x2 (free tier) and a MacBook M1 Pro. No paid APIs; open-weight models only.
- **AI tools:** I used Claude Code throughout, for writing and debugging code, running experiments and drafting this write-up.
