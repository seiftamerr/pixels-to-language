# AI usage log (brief section 10)

The brief wants you to steer the AI (Think -> Plan -> Challenge -> Refine -> Define -> Build incrementally -> Review -> Validate).
Keep this short log current: it is evidence for the discussion that YOU made the decisions and understand the code.

| Date | Who | Task | My plan before asking | What AI produced | What I reviewed / changed / rejected | How I validated |
|---|---|---|---|---|---|---|
| 2026-10-29 | boda | Milestone 1 skeleton | split EDA / models / trainer / tuning / Grad-CAM / CLI; chose W&B, YAML, ResNet-50 | repo, code, tests, docs | TODO: write what you read, changed, questioned | pytest + real run on Kaggle |

## Before the discussion, be able to explain (without looking)
* Why the validation split is stratified and why the test set is untouched.
* Why captions are split by image, and what every cleaning step in `src/data/captions.py` does.
* The Encoder interface and why the registry exists.
* How the trainer's two-phase transfer learning works (frozen BN, backbone LR multiplier).
* Grad-CAM: the formula and why we hook the last conv stage.
* Why grid and random search were given the same budget, and what the comparison shows.
