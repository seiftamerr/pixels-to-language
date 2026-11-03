# EDA findings (auto-generated; copy the interpretation into the report)

## Images
- 5994 train / 5794 test images, 200 classes.
- Images per train class: min 29, max 30, mean 30.0 (max/min = 1.03) -> nearly balanced; only ~30 images per class, so over-fitting is the main risk (strong augmentation + transfer learning).
- Image sizes vary: width 121-500 px, height 120-500 px -> must resize/crop to a fixed size.
- Colour modes: {'RGB': 11780, 'L': 8}; non-RGB (e.g. grayscale) images: 8 -> converted to RGB when loading.
- Corrupt files: 0.
- Duplicates (dHash): 2 duplicate groups in train, 2 test images also appear in train (possible leakage).
- Pixel mean RGB [0.486, 0.499, 0.432], std [0.216, 0.211, 0.251] (close to ImageNet statistics, so ImageNet normalisation is used for all models).

## Captions
- Captions per image (train): {10: 5994} (expected 10).
- Raw caption length (words): mean 15.2, p5 10.0, p95 24.0, max 65.
- Vocabulary (train): 4784 raw -> 4279 after cleaning; 2377 words appear only once (typos + rare words).
- Probable typos found: 474 (typo fix applied: True); review typo_map.json.
- Noisy captions (counts): {'empty_or_too_short': 27, 'too_long': 21, 'non_ascii': 27, 'contains_digits': 65, 'mentions_no_bird_word': 116}.
- Cleaning removed 675 captions (too short/long or exact duplicates within an image).

## Decisions
- Cleaning: split on newline, lowercase, strip accents/non-ASCII, drop punctuation, collapse spaces, fix conservative typos, drop captions with <3 or >50 words, de-duplicate per image.
- Split: stratified 85/15 train/validation from the official train split (seeded, saved to outputs/splits); the official test split is used only for the final evaluation.
- Captions are split by IMAGE (never by caption) so the 10 captions of one image never straddle train/val.
- Augmentation: horizontal flip, mild random-resized-crop (scale>=0.6), small rotation, mild colour jitter (hue almost untouched because colour identifies species), random erasing. No vertical flip.

## Sample of detected typos
- `winspan` -> `wingspan`
- `grab` -> `gray`
- `alone` -> `along`
- `loarge` -> `large`
- `makings` -> `markings`
- `mediums` -> `medium`
- `bire` -> `bird`
- `ligt` -> `light`
- `premaries` -> `primaries`
- `bread` -> `broad`