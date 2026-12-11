# TrashNet waste sorting

A single-file Streamlit app. Upload a photo of one piece of waste and it sorts it into
one of six classes: **cardboard, glass, metal, paper, plastic, trash**. It shows the top
class with its confidence and the full six-class probability bars.

The whole thing is one Python file and one process: the model loads in the app, there is
no API, no second server, nothing to run in parallel. That is what Streamlit Community
Cloud can host.

## What the model is

- `torchvision.models.mobilenet_v3_large`, ImageNet weights loaded, every parameter
  frozen, the last linear layer replaced with `Linear(1280, 6)`.
- Training: head only for 5 epochs (Adam, lr 1e-3), then `features[12:]` plus the head
  for 8 epochs (Adam, lr 1e-4), mixed precision, batch 32.
- Input pipeline at inference: resize to 256, center crop 224, ImageNet normalisation.
  This is the same eval transform the notebook used.

## What it was trained on, and how well it does

- Dataset: [TrashNet](https://github.com/garythung/trashnet), 2,527 photos of single
  pieces of waste, 512x384, each shot on a plain white background. Six classes:
  cardboard 403, glass 501, metal 410, paper 594, plastic 482, trash 137.
- The notebook loaded it from the Hugging Face mirror
  [`kuchidareo/small_trashnet`](https://huggingface.co/datasets/kuchidareo/small_trashnet),
  which holds the same 2,527 images as one `train` split.
- Split: 80/10/10 stratified, seed 0, so 2,021 train / 253 validation / 253 test.
- **Test accuracy: 0.9249** on those 253 held-out photos. Per class recall: cardboard
  1.000, glass 0.900, metal 0.902, paper 0.867, plastic 0.979, trash 0.923.

Read that number with the caveats attached to it:

- 253 test photos is small. One photo is 0.4 points of accuracy.
- The `trash` class has 13 photos in the test split. Its 0.923 is 12 out of 13.
- Every photo has one object, centered, on a plain background. Kitchen-bin photos with
  several objects, clutter, or bad light will score lower than 92.5%.
- The split is random over one small dataset, so this is not a cross-dataset result.
  For scale: the original CS229 report that introduced TrashNet reported around 75%
  test accuracy on a 70/13/17 split with a from-scratch CNN. Different splits, different
  models, so the two numbers are not a like-for-like comparison.

The app repeats the short version of this in its "About this model" panel.

## Run it locally

```bash
git clone <your-repo-url>
cd trashnet-streamlit
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

It opens on http://localhost:8501. The first run takes a minute: torch is a large
download, and the checkpoint is about 17 MB.

## Put the weights in `models/`

The app looks for `*.pth` (or `*.pt`) inside `models/` next to `app.py`, and uses the
most recently modified one. Drop the trained file in and reload the page.

Two shapes are accepted, detected automatically:

1. A plain `state_dict`, which is what `torch.save(model.state_dict(), path)` writes.
   This is the recommended one: it is a small dict of tensors and it loads into a model
   the app builds itself.
2. A whole pickled model, which is what `torch.save(model, path)` writes. The app uses it
   directly. It needs the same torchvision version family to unpickle.

A leading `module.` on the keys (from `nn.DataParallel`) is stripped. Anything else, a
corrupt file, a checkpoint for a different number of classes, or a shape that does not
fit MobileNetV3, produces a plain message in the app instead of a traceback.

If you still need to export the weights, `export_weights_cell.py` holds the cell to paste
at the end of the Kaggle notebook. It prints the file size and the head so you can
confirm it before uploading.

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repo. Commit `models/mobilenet_trashnet_best.pth` too:
   at about 17 MB it is well under GitHub's 100 MB per-file limit, so no Git LFS is needed.
2. Go to https://share.streamlit.io, click **New app**, pick the repo and branch, and set
   **Main file path** to `app.py`.
3. Deploy. No secrets, no API keys, no environment variables.
4. The first build takes a few minutes (installing CPU torch is the slow part). After
   that it starts in seconds.

`requirements.txt` points pip at the CPU-only torch wheel index, so the build does not
pull in the ~2 GB of CUDA libraries that the default PyPI wheel brings.

## Files and where they go

| File | Path in the repo | What it is |
| --- | --- | --- |
| `app.py` | `app.py` (repo root) | The whole app: model build, checkpoint loading, UI. |
| `requirements.txt` | `requirements.txt` | Pinned packages for Community Cloud. |
| `README.md` | `README.md` | This file. |
| `mobilenet_trashnet_best.pth` | `models/mobilenet_trashnet_best.pth` | The trained weights, about 17 MB. Commit it. |
| `export_weights_cell.py` | `notebooks/export_weights_cell.py` | Not used at runtime. The cell that exports the weights from the Kaggle notebook. |
| `.gitignore` | `.gitignore` | Python and venv noise. |
| `models/.gitkeep` | `models/.gitkeep` | Keeps the empty `models/` folder in git until the weights land. |

The app resolves `models/` relative to `app.py`, so the two must stay next to each other.

## Limits

- Six classes of household waste. It is not a general image classifier and it will give
  a confident answer to a photo of anything.
- It is not recycling advice. "plastic" here is the TrashNet plastic class, not a
  statement that your local service accepts the item.
- The class order in `app.py` (`CLASS_NAMES`) must match the order the model was trained
  on: cardboard, glass, metal, paper, plastic, trash. That is the dataset's label order.
  Reordering the list silently mislabels every prediction.

## Data and licence

- TrashNet was made by Gary Thung and Mindy Yang for Stanford's CS229 course, 2016. The
  dataset repo is MIT licensed (https://github.com/garythung/trashnet), and so is its
  Hugging Face dataset card (https://huggingface.co/datasets/garythung/trashnet).
- The authors ask for a citation rather than a fee: "If you are using the dataset, please
  give a citation of this repository." Cite it as:

  > Thung, G. and Yang, M. (2016). *Classification of Trash for Recyclability Status.*
  > CS229 Project Report, Stanford University. Dataset: https://github.com/garythung/trashnet

- The copy the model was trained on is the `kuchidareo/small_trashnet` mirror. It is the
  same 2,527 images, re-uploaded, and it carries no licence field of its own. The source
  dataset's MIT terms are the ones to follow.
- The starting weights are torchvision's MobileNetV3-Large, BSD-3-Clause. The fine-tuned
  weights are yours.

There is no non-commercial clause to worry about here.

## If something goes wrong

- **"No checkpoint found in `models/`"**: the folder is empty or the file is not a
  `.pth`/`.pt`. Drop the file in and reload.
- **"This checkpoint outputs N classes"**: the head is not the 6-class head. Re-export
  from the notebook that trained it.
- **"does not fit the MobileNetV3 architecture"**: usually a state_dict from a different
  backbone, or a checkpoint saved mid-training with a wrapper. The message names the
  first mismatched key.
- **First page load is slow**: the container is installing torch on a cold start.
