# Data

The dataset is not stored in this repository.

Download the **EyeDrive Eye-Gaze Dataset** from Kaggle:
<https://www.kaggle.com/datasets/mohamedra9ab/eye-gaze-tracking>

The dataset contains a `pupil_dataset/` folder. Extract it so that the structure looks like this
(this is what the training notebooks expect):

```
data/
└── pupil_dataset/
    ├── center/
    ├── left/
    ├── right/
    ├── stop/        # eyes closed
    └── up/
```

If your folders have different names (for example `front` / `close` from `data_collection.ipynb`), rename them to the names above.
You can also keep the data elsewhere and set the `EYEDRIVE_DATASET` environment variable to the `pupil_dataset` folder.

`train_mobilenetv2.ipynb` also writes a balanced copy of the data to `data/pupil_dataset_balanced/` (safe to delete).

Please cite the dataset and acknowledge the EyeDrive project when you use it.
