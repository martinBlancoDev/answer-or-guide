# Downloading VizWiz-VQA and VizWiz-QualityIssues

Data lives **outside the repo**, under `C:/data/vizwiz`. Override this with the env var `VIZWIZ_ROOT`;
the layout comes from `configs/paths.yaml`. Images are never committed (see the ethics notes in
`docs/dataset_card.md`).

Automated, resumable path (recommended):

```bash
uv run python scripts/download_data.py --status            # what is present / complete / in progress
uv run python scripts/download_data.py                     # annotations (~16.5 MB): download + verify + extract
uv run python scripts/download_data.py --what images-val   # 3.49 GB, then extract to images/val/
uv run python scripts/download_data.py --what images-train # 11.3 GB, then extract to images/train/
uv run python scripts/download_data.py --verify            # print sha256 of every complete file
```

How the script stays safe:
- A file whose size already equals the server size is skipped. Small files are also sha256-checked.
- Its own downloads go to `<name>.part`, protected by `<name>.lock`. An interrupted `.part` is resumed
  with an HTTP `Range` request and renamed only when complete.
- An incomplete file under the final name, for example one another tool is still writing, is never
  touched. If it was modified in the last 300 s, it is reported as `in_progress_elsewhere`. An older
  incomplete file is resumed only when `--resume-partial` is passed.
- Extraction runs only on complete archives. It rejects members whose paths escape the target folder
  and skips files that already exist with the right size. It also skips a target folder that received
  files in the last 300 s, since another extraction is probably running there.
- The log goes to `logs/download_data.log` (git-ignored).

## Sources

The file server is `https://vizwiz.cs.colorado.edu/` (valid TLS). The task pages
https://vizwiz.org/tasks-and-datasets/vqa/ and https://vizwiz.org/tasks-and-datasets/image-quality-issues/
list these links. On 2026-12-13 the vizwiz.org TLS certificate had **expired**, so the links were read
from Wayback Machine snapshots (`web.archive.org/web/20261206114530/...vqa/` and
`web.archive.org/web/20261118082347/...image-quality-issues/`). Sizes come from the server's
`Content-Length` on 2026-12-13.

| Local file (`<root>/raw/`) | URL | Bytes | sha256 |
|---|---|---|---|
| `Annotations.zip` | https://vizwiz.cs.colorado.edu/VizWiz_final/vqa_data/Annotations.zip | 1,711,273 | `dbc32fc1e3f1b1039aea906030d569d6c238b4ddb2eea5e3453a6a565c829ec9` |
| `quality_annotations.zip` (server name `annotations.zip`) | https://vizwiz.cs.colorado.edu/VizWiz_final/image_quality/annotations.zip | 303,584 | `98565ce98b24da332d054eafbf877ac6aae50a8e486d033a0ea6f81b315a4875` |
| `VizWiz_quality_issues_train_val_test.csv` | https://vizwiz.cs.colorado.edu/VizWiz_all_answers/VizWiz_quality_issues_train_val_test.csv | 14,484,874 | `523e4caa80aabd15889a340b7faca965d568ec0388b61bae7983bb5710436d44` |
| `val.zip` | https://vizwiz.cs.colorado.edu/VizWiz_final/images/val.zip | 3,488,913,457 | not computed (run `--verify`) |
| `train.zip` | https://vizwiz.cs.colorado.edu/VizWiz_final/images/train.zip | 11,298,421,598 | not computed (run `--verify`) |
| `test.zip` (not used) | https://vizwiz.cs.colorado.edu/VizWiz_final/images/test.zip | 3,975,272,799 | — |

On 2026-12-13, `val.zip` and `train.zip` finished downloading with sizes equal to the server's
`Content-Length`: 3,488,913,457 B and 11,298,421,598 B, matching `download_data.py --status`. The
orchestrator extracted them to `images/val/` (7,750 jpgs, checked: every VQA-val and split
`question_id` has its file) and `images/train/` (23,954 jpgs expected; extraction was still running
during Track A).

The quality zip is saved as `quality_annotations.zip` because its server name, `annotations.zip`,
collides with `Annotations.zip` on case-insensitive file systems such as Windows and macOS.

Not downloaded or used:
- `.../VizWiz_final/vqa_data/API.zip` (example code)
- `.../VizWiz_all_answers/VQA_test.json` (VQA test answers, released in April 2026 after the EvalAI
  servers were retired)

Archive contents (checked with `unzip -l`):
- `Annotations.zip` holds `train.json` (21,117,996 B), `val.json` (4,476,209 B) and `test.json`
  (805,564 B) at the zip root, all dated 2023-01-10.
- `quality_annotations.zip` holds `train.json` (3,561,512 B), `val.json` (1,162,500 B) and `test.json`
  (312,000 B) at the zip root.

sha256 of the extracted JSON files:

| File | sha256 |
|---|---|
| `annotations/vqa/train.json` | `f0725d0dfa790c48ee27fc3884a2a5d39dd79594da7b40a3a02e0612614ab351` |
| `annotations/vqa/val.json` | `f96a6a42da56fa067d023ec25a841df840d6c5989b1b0e7b0e6f0d269c617ab7` |
| `annotations/vqa/test.json` | `df7bea3ac452e0d5d482518fc999e69b7120c971473434f1768c5242d071271c` |
| `annotations/quality/train.json` | `921e3c7fa91af8811f88111d771c40950d8f33593df34519059aa0a4e75eb70f` |
| `annotations/quality/val.json` | `19eb67fd0ac34595261abc6f027333fc94561e16518ca85e276c983ec63451bc` |
| `annotations/quality/test.json` | `ab9f13ad5f9c008cd16965827f2022d36a288f1139457575986963a57e958b7b` |

## Target layout (`configs/paths.yaml`)

```
C:/data/vizwiz/                      (VIZWIZ_ROOT)
  raw/                               downloaded zips + CSV (never modified after download)
  annotations/vqa/                   train.json  val.json  test.json        (VizWiz-VQA)
  annotations/quality/               train.json  val.json  test.json        (VizWiz-QualityIssues)
                                     VizWiz_quality_issues_train_val_test.csv (per-worker, legacy names)
  images/val/                        VizWiz_val_XXXXXXXX.jpg   (7,750 files: 4,319 VQA + caption-only)
  images/train/                      VizWiz_train_XXXXXXXX.jpg (23,954 files)
  preprocessed/1024/                 created by src/images.py (Track B)
```

`src.data.image_path("VizWiz_val_00000123")` resolves to
`<root>/images/val/VizWiz_val_00000123.jpg`.

## Manual equivalent (Git Bash)

```bash
ROOT=/c/data/vizwiz
mkdir -p $ROOT/raw && cd $ROOT/raw
curl -fL -C - -o Annotations.zip              https://vizwiz.cs.colorado.edu/VizWiz_final/vqa_data/Annotations.zip
curl -fL -C - -o quality_annotations.zip      https://vizwiz.cs.colorado.edu/VizWiz_final/image_quality/annotations.zip
curl -fL -C - -o VizWiz_quality_issues_train_val_test.csv \
                                              https://vizwiz.cs.colorado.edu/VizWiz_all_answers/VizWiz_quality_issues_train_val_test.csv
curl -fL -C - -o val.zip                      https://vizwiz.cs.colorado.edu/VizWiz_final/images/val.zip
curl -fL -C - -o train.zip                    https://vizwiz.cs.colorado.edu/VizWiz_final/images/train.zip
sha256sum Annotations.zip quality_annotations.zip VizWiz_quality_issues_train_val_test.csv   # compare with the table

mkdir -p $ROOT/annotations/vqa $ROOT/annotations/quality
unzip -n Annotations.zip         -d $ROOT/annotations/vqa
unzip -n quality_annotations.zip -d $ROOT/annotations/quality
cp -n VizWiz_quality_issues_train_val_test.csv $ROOT/annotations/quality/

# Images: look first. If the members sit under a top-level val/ (train/) folder, extract into images/;
# otherwise extract into images/val (images/train).
unzip -l val.zip | head
unzip -n val.zip   -d $ROOT/images/        # when members are val/VizWiz_val_*.jpg
unzip -n train.zip -d $ROOT/images/        # when members are train/VizWiz_train_*.jpg
```

## Checks after extraction

```bash
uv run python -m src.data --stats          # join coverage: 4,319 / 4,319 VQA-val items have quality labels
uv run python scripts/make_splits.py --check
uv run pytest tests/test_data.py
```
