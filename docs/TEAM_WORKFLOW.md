# Team workflow (5 members)

Grades are individual and checked on GitHub, so everyone needs their own meaningful commits.

## Rules
1. Each member commits from their **own GitHub account** (`git config user.name/email` set to their own).
2. `main` is protected: nobody pushes to it directly. Work on a branch, open a Pull Request, another member reviews and merges.
3. Branch names: `feat/<area>-<name>` (e.g. `feat/colorization-unet-sara`), `fix/...`, `docs/...`.
4. Small commits, imperative messages: `Add U-Net decoder with skip connections`, not `update` or `final`.
5. Never commit data, checkpoints (`*.pt`), `wandb/` or secrets (`.gitignore` covers them). Checkpoints go to Google Drive.
6. Every PR: what changed, how it was tested (`pytest`, a short run), and a figure/metric if it is an experiment.
7. Everyone must be able to explain the WHOLE project at the discussion: review each other's PRs for real, and rotate
   who explains which module in a team meeting before 19 Dec.

## One-time setup for the owner (Milestone 1 author)
```bash
git remote add origin https://github.com/<owner>/pixels-to-language.git
git push -u origin main
```
Then GitHub -> Settings -> Collaborators: add the 4 teammates. Settings -> Branches -> add a rule for `main`
(require a pull request). Each teammate: fork or clone, create their branch, push, open PR.

## Suggested Milestone 2 split
| Member | Owns | Also reviews |
|---|---|---|
| A | Colorization model + training (`src/models/unet.py`, `src/tasks/colorization.py`) | B |
| B | Colorization evaluation (PSNR/MAE/SSIM), figures, Lab-space data pipeline | A |
| C | Captioning model (decoder, vocab, beam search) | D |
| D | Captioning data pipeline (use `outputs/eda/captions_clean_*.jsonl`) + metrics (BLEU, ROUGE-L, CIDEr) | C |
| E | Benchmarking (published CUB results + open-source baselines), CLI integration, README, report assembly, demo video | all |

Milestone 1 results (the trained encoder) are the shared starting point: everyone should first run
`docs/MILESTONE1_RUNBOOK.md` steps 0-4 once so they understand the pipeline.
