# Car Damage Classification with ResNet-50

`resnetcardd.ipynb` fine-tunes an ImageNet-pretrained ResNet-50 on CarDD to predict which damage types appear in a photo. This is multi-label classification: it says what damage is present, not where it is.

**Classes:** dent, scratch, crack, glass shatter, lamp broken, tire flat

## Data

| Split | Images |
|---|---|
| Train | 2816 |
| Validation | 810 |
| Test | 374 |

The dataset is not included. Follow the CarDD authors' terms of use.

## Method

- **Input:** images resized to 288 × 288 and normalized with ImageNet statistics
- **Augmentation:** horizontal flip, small rotation, shift and scale, color jitter
- **Loss:** binary cross-entropy with higher weights for rarer classes
- **Training:** 15 epochs, batch size 32, AdamW with a one-cycle schedule (backbone LR 1e-4, head LR 1e-3)
- **Model selection:** the checkpoint with the best validation mAP
- **Thresholds:** tuned per class on the validation set

## Results (test set)

Best validation mAP was 0.913.

| Class | AP | F1 at 0.5 | Threshold | F1 tuned | Test images |
|---|---|---|---|---|---|
| dent | 0.948 | 0.865 | 0.15 | 0.840 | 157 |
| scratch | 0.961 | 0.886 | 0.35 | 0.874 | 183 |
| crack | 0.717 | 0.644 | 0.55 | 0.621 | 48 |
| glass shatter | 0.988 | 0.949 | 0.85 | 0.956 | 71 |
| lamp broken | 0.889 | 0.832 | 0.25 | 0.803 | 65 |
| tire flat | 0.974 | 0.938 | 0.95 | 0.915 | 31 |
| **Mean** | **0.913** | **0.852** | | **0.835** | |

On the test set, the tuned thresholds gave a lower mean F1 (0.835) than a fixed threshold of 0.5 (0.852). The dashboard uses the tuned thresholds by default, and you can switch to a fixed one.

Crack is the weakest class by both AP and F1.

## How to run on Kaggle

1. Add the CarDD dataset with **Add Input**.
2. Select a GPU accelerator.
3. Turn on **Internet** to download the pretrained weights.
4. Run the cells in order, up to and including the dashboard launch cell.
5. Run the stop cell only when you have finished with the dashboard. **Run All** would stop it immediately.

## Outputs

| File | Description |
|---|---|
| `best_resnet50_cardd.pt` | Model weights |
| `meta.json` | Class names, thresholds, training history, test metrics |
| `test_predictions.csv` | Per-image test predictions |
| `app.py` | Streamlit app |

The first three are in `cardd_artifacts/` and in `cardd_artifacts.zip`.

## Dashboard

The app has four tabs: predict on an uploaded photo (with a Grad-CAM heat map), model performance, test predictions and about.

On Kaggle, it is published through a temporary Cloudflare tunnel. Anyone with the link can use it.

To run it locally, unzip the artifacts into a folder named `cardd_artifacts/` next to `app.py`, then:

```bash
pip install streamlit torch torchvision numpy pandas pillow matplotlib
streamlit run app.py
```

The dataset exploration notebook also creates a file called `app.py`, so keep the two projects in separate folders.

## Tips

- **Slow or out of memory:** set `IMG_SIZE = 224` or `BATCH = 16`, or use ResNet-18 or ResNet-34 (change the weights name too). A different model also needs the same change in `app.py`.
- **Small damage:** set `IMG_SIZE` to 384 or 448 and lower `BATCH` to fit.
