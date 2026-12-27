# Car Damage Classification with EfficientNet-B2

`efficientnetcardd.ipynb` fine-tunes an ImageNet-pretrained EfficientNet-B2 on CarDD to predict which damage types appear in a photo. This is multi-label classification: it says what damage is present, not where it is.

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
| dent | 0.944 | 0.853 | 0.25 | 0.839 | 157 |
| scratch | 0.950 | 0.859 | 0.55 | 0.862 | 183 |
| crack | 0.744 | 0.635 | 0.70 | 0.659 | 48 |
| glass shatter | 0.979 | 0.930 | 0.80 | 0.941 | 71 |
| lamp broken | 0.805 | 0.682 | 0.40 | 0.710 | 65 |
| tire flat | 0.938 | 0.933 | 0.50 | 0.933 | 31 |
| **Mean** | **0.893** | **0.815** | | **0.824** | |

### Comparison with ResNet-50

| Model | Mean AP | Mean F1 at 0.5 |
|---|---|---|
| ResNet-50 | 0.913 | 0.852 |
| EfficientNet-B2 | 0.893 | 0.815 |

ResNet-50 scored higher on both means, while EfficientNet-B2 had higher AP for crack. The ResNet-50 figures are copied by hand from the saved results of `resnetcardd.ipynb`.

## How to run on Kaggle

1. Add the CarDD dataset with **Add Input**.
2. Select a GPU accelerator.
3. Turn on **Internet** to download the pretrained weights.
4. Run the cells in order, up to and including the dashboard launch cell.
5. Run the stop cell only when you have finished with the dashboard. **Run All** would stop it immediately.

## Outputs

| File | Description |
|---|---|
| `best_efficientnet_cardd.pt` | Model weights |
| `meta.json` | Class names, thresholds, training history, test metrics |
| `test_predictions.csv` | Per-image test predictions |
| `comparison_resnet_vs_efficientnet.csv` | Model comparison |
| `app_efficientnet.py` | Streamlit app |

The first four are in `cardd_efficientnet_artifacts/`. The zip file holds only the first three, because it is created before the comparison.

## Dashboard

The app has four tabs: predict on an uploaded photo (with a Grad-CAM heat map), model performance, test predictions and about.

On Kaggle, it is published through a temporary Cloudflare tunnel. Anyone with the link can use it.

To run it locally, unzip the artifacts into a folder named `cardd_efficientnet_artifacts/` next to `app_efficientnet.py`, then:

```bash
pip install streamlit torch torchvision numpy pandas pillow matplotlib
streamlit run app_efficientnet.py
```

## Tips

- **Out of memory:** lower `BATCH` to 16, or use `efficientnet_b0` with `IMG_SIZE = 224`.
- **Small damage:** try `efficientnet_b3` with `IMG_SIZE = 384` and `BATCH = 16`.
