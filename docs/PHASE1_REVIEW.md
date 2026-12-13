# Milestone 1 review against the brief (written while starting Milestone 2)

## What is in place
EDA with plots and stats, caption cleaning, stratified saved split, augmentation strategy, scratch CNN (49.6% test
acc) vs ImageNet ResNet-50 (82.4% test acc), grid + random search with a comparison, Grad-CAM (correct + wrong),
full metric suite, CLI, tests. The code structure matches Section 5.2.

## Gaps and bugs, most important first

GPU runs for everything still open are in `notebooks/Milestone2_Colab.ipynb`.
1. **Single committer.** Every commit is by one account. Section 4 grades individual, verifiable contributions:
   each member must commit their own part of Milestone 2 from their own account.
2. **Typo map changes real words.** `outputs/eda/typo_map.json` (applied to the cleaned captions) contains wrong
   "fixes" such as `bald->band`, `grab->gray`, `alone->along`, `bread->broad`, `lover->lower`, `true->tree`,
   `golf->gold`, `talon->talons`, `crowd->crown`, `pick->pink`. Captioning therefore uses `data.fix_typos: false`
   **Fixed:** the detector now skips real English words (NLTK `words` corpus) and inflections
   (talon/talons); on the existing map this drops 474 -> 309 entries and removes all the examples above.
   Captioning re-checks the map on load. Re-run EDA (notebook step 1a) to regenerate the cleaned captions,
   and still describe the original failure in the report as a "what did not work".
3. **No experiment tracker was actually used.** All real runs have `tracking.backend: none` (W&B was switched off
   in the notebook). Only local JSONL exists. Section 5.7/report item 6 asks for tracker screenshots.
   **Fixed:** an MLflow backend was added and is now the default in every config (local `./mlruns`, no login).
4. **Tuning comparison is thin and uneven.** 4 trials x 3 epochs per method; the grid searched 2 parameters
   (lr, weight decay) while random search also searched dropout, so the comparison is not like-for-like.
   **To run:** notebook step 1d (same 3 parameters, 8 trials each, 4-epoch budget).
5. **Missing pieces the README promises:** Grad-CAM for the scratch model, the ResNet-50 random-init control run,
   `compare` output (`outputs/comparison/`), and the results table (still TODO). Note: the runs were trained with
   `final_test=False`, so `summary.json` has no `test` block; `compare` then shows NaN. Re-run
   `python -m src.cli evaluate` (writes `test_metrics.json`) and fill the table from those files, or patch the
   summaries.
6. **Train/test near-duplicates.** EDA found 2 test images that also appear in train; mention it (negligible effect).
7. **Benchmarking (Section 5.11) is not done yet** for classification: compare with published CUB ResNet-50
   fine-tuning results (check their protocol: crops, bounding boxes, resolution).
8. Google Drive link for checkpoints is still TODO.
