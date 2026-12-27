# CarDD Dataset Exploration Dashboard

`CNN_CC_Data_Set.ipynb` builds an interactive Streamlit dashboard for exploring the CarDD car-damage dataset (COCO format). It runs on Kaggle and is shared through an ngrok link. It does not train a model.

## What the dashboard shows

You can filter by dataset split (train, validation, test) and damage class.

| Tab | Contents |
|---|---|
| Class balance | Instances and images per class, class share per split, imbalance ratio |
| Damage size | Mask area as % of the image, size buckets, bounding-box aspect ratios |
| Damages per image | Damage and class counts per image, co-occurrence heatmap |
| Image resolution | Width, height, aspect ratio, most common resolutions |
| Metadata | Shooting angle, complete or partial, color |
| Insights | Summary of findings and suggested modeling choices |

## Requirements

- A Kaggle notebook with Internet turned on
- A free [ngrok](https://dashboard.ngrok.com) authtoken
- Python packages: `streamlit`, `pyngrok`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `openpyxl`
- These files from CarDD: `instances_train2017.json`, `instances_val2017.json`, `instances_test2017.json`, `image_info.xlsx`

The dataset is not included. Follow the CarDD authors' terms of use.

## How to run

1. Add the CarDD dataset with **Add Input**.
2. Turn on **Internet** under **Session options**.
3. Add a Kaggle Secret named `NGROK_TOKEN` and attach it to the notebook. Without it, the notebook asks you to paste the token.
4. Run the cells in order, up to and including section 3, then open the printed link.
5. Run the last cell only when you want to stop the dashboard.

Do not use **Run All**: it also runs the stop cell, which shuts the dashboard down.

### Run locally

The notebook writes the app to `app.py`. Put the four data files in one folder, then:

```bash
pip install streamlit pandas numpy matplotlib seaborn openpyxl
DATA_DIR=/path/to/data streamlit run app.py
```

## Troubleshooting

- **Missing data files:** check that the dataset is attached under **Add Input**.
- **Dashboard does not start:** check `streamlit.log`.
- **Link stopped working:** the link works only while the notebook session is running.

Anyone with the link can view the dashboard, so share it with care.
