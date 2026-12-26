# Trained model weights (`models/`)

All weight files in this directory are **binary artifacts tracked with Git LFS**
(patterns `models/*.pt`, `models/*.pth` in `.gitattributes`). They are never
modified by the application at runtime.

After cloning, make sure Git LFS fetched the binaries:

```bash
git lfs install
git lfs pull
```

Without LFS the files exist as tiny pointer stubs and the app will log
"model file not found" for the affected component.

## Render deployments

Render's clone of this repository does **not** resolve Git LFS objects,
so on Render the weights are fetched by the build command in
`render.yaml`: each file is downloaded from GitHub's LFS media endpoint
(`media.githubusercontent.com/media/tola24234/SecureVision/main/...`) and
verified against the SHA-256 digests in the manifest above. A failed or
truncated download aborts the build rather than silently disabling a
model at startup. The app itself never writes to these files.

## Manifest

| File | Size | SHA-256 | Architecture | Classes | Loaded by |
|---|---|---|---|---|---|
| `best.pt` | ~5.5 MB | `6871f39a7c467b2c26fe2e1ac18021423dd76f0a6c02293ced8e43d2ca64e58a` | YOLO11n (detect) | 11 | `core/detector.py` — optional base detector (`USE_CUSTOM_MODEL=true`) |
| `best (3).pt` | ~5.5 MB | `c9e2625bdda048260b5fda0a6671bc1a5fecf410483fa656e5811f229286d8dc` | YOLO11n (detect) | 22 | `core/study_detector.py` — study-object detector |
| `resnet18_behavior_classifier.pth` | ~44.8 MB | `32978ca970fffa609768b1807937a691c4dd12e4f32a58f6f7828443086ecd3e` | torchvision ResNet18, `fc` → 2 outputs | 2 | `core/behavior_classifier.py` — EXPERIMENTAL classifier |
| `best (1).pt` | — | identical to `best.pt` (see below) | duplicate | 11 | **not loaded by the application** |

`best (1).pt` is a byte-for-byte duplicate of `best.pt` (identical SHA-256),
kept locally for reference only. It is intentionally **not** committed and
**not** referenced by any configuration key, so the application never loads
duplicate weights. Delete it locally if you want to reclaim ~5.5 MB.

## Class lists

### `best.pt` — 11 classes (security / person / vehicles)

`person`, `car`, `motorcycle`, `bus`, `truck`, `bicycle`, `train`, `boat`,
`backpack`, `handbag`, `suitcase`

Includes `person`, so person counting and restricted-zone alerts work with
this model selected as the base detector.

### `best (3).pt` — 22 study-object classes

`Apple-Pencil`, `Bag`, `Calculator`, `Charging-cable`, `Earphones`,
`Glasses`, `Keyboard`, `Keys`, `Laptop`, `Lecture-notes`, `Markers`,
`Mobile phone`, `Mouse`, `PC`, `Pen`, `Screen`, `StudentID_card`, `Wallet`,
`Watch`, `Water bottle`, `iPad-Air`, `iPad-Pro`

**This model has no `person` class.** Person/vehicle detection always stays
with the base detector; this model only adds study-object boxes, tagged with
`source_model = "study"` in detection payloads and the detection history.

### `resnet18_behavior_classifier.pth` — 2 classes (EXPERIMENTAL)

Checkpoint keys: `model_state_dict`, `class_mapping`, `model_name`,
`num_classes`. Class mapping read from the checkpoint:
`aggressive = 0`, `non_aggressive = 1`.

Preprocessing: BGR frame → RGB → resize 224×224 → scale 1/255 → ImageNet
normalization (mean 0.485/0.456/0.406, std 0.229/0.224/0.225).

Trained on only **11 videos** — display-only and always labelled
EXPERIMENTAL. It never triggers alerts, events or recordings; a predicted
`aggressive` label is not confirmed aggression.
