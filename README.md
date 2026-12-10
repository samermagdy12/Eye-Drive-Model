# Eye Drive: Real-Time Eye Gaze Classification

Graduation project: a lightweight, real-time eye-gaze direction classifier for hands-free control
(assistive technology such as smart wheelchairs). A webcam frame goes in, one of five gaze classes comes out:
`center`, `left`, `right`, `up`, `stop` (eyes closed).

Two approaches were built and compared on the same data:

1. **CNN features + classic ML (final pipeline).** A small CNN turns the eye crop into a 32-d vector and an SVM classifies it.
2. **MobileNetV2 (comparison).** A fine-tuned end-to-end network.

## Pipeline (final)

```
Webcam -> MediaPipe Face Mesh -> iris crop (128x128, grayscale) -> CNN feature extractor -> SVM -> class
```

1. **Image processing.** MediaPipe Face Mesh (`refine_landmarks=True`) locates the iris landmarks (474-477).
   The eye region is cropped with a 15 px margin, resized to 128x128, converted to grayscale and scaled to [0, 1].
2. **Feature extraction.** A small CNN (3 x Conv+MaxPool with 8/16/32 filters, then `Dense(32)`) is trained on the
   crops. Its 32-unit `features` layer is used as the feature vector.
3. **Classic ML model.** An SVM (`RandomizedSearchCV`, 50 iterations, 5-fold CV; best model: polynomial kernel)
   is trained on the feature vectors. A Random Forest (300 trees) is trained on the same features for comparison.

## Dataset

The **EyeDrive Eye-Gaze Dataset** was collected manually for hands-free human-computer interaction.

Download: <https://www.kaggle.com/datasets/mohamedra9ab/eye-gaze-tracking>

| Property     | Value                                                         |
|--------------|---------------------------------------------------------------|
| Classes      | 5: center, left, right, up, stop (eyes closed)                |
| Images       | about 1,000 per class (about 5,000 in total), balanced        |
| Participants | 10+ people: children, young adults and adults up to 50        |
| Distance     | near (laptop / mobile) and far (desktop)                      |
| Lighting     | bright, low light, angled light with shadows                  |
| Notes        | up-left and up-right gaze are labelled `up`                   |

In the runs reported below, the training notebooks loaded 3,380 images and topped up every class that had fewer than 1,000
images with colour augmentation, giving 5,030 images (1,006 of them in the validation split).
The images are **not** part of this repository; see [`data/README.md`](data/README.md).

## Results

All four models were evaluated on a 20 % validation split (1,006 images).

| Model                         | Input             | Validation accuracy | Size on disk | Live time per frame* |
|-------------------------------|-------------------|---------------------|--------------|----------------------|
| CNN features + **SVM** (final)| 128x128 grayscale | 100 %               | about 1.1 MB | typically 60-140 ms  |
| CNN features + Random Forest  | 128x128 grayscale | 100 %               | about 3.6 MB | not measured         |
| End-to-end CNN                | 128x128 grayscale | 100 %               | about 3.2 MB | typically 120-290 ms |
| MobileNetV2 (fine-tuned)      | 224x224 RGB       | 98 %                | about 27 MB  | typically 270-310 ms |

\* Measured in separate live webcam sessions on the author's laptop CPU,
so the numbers are only roughly comparable. A model's first prediction is much slower (warm-up).

Live webcam tests were also run on people who were not in the training data (qualitative evaluation, no per-person score recorded).

### MobileNetV2 details

Per-class results are in [`results/mobilenetv2/classification_report.txt`](results/mobilenetv2/classification_report.txt):
accuracy 0.98, macro F1 0.98. The weakest class is `up` (recall 0.94, 9 of 206 images predicted as `right`).

| Confusion matrix | ROC curves | Training curves |
|---|---|---|
| ![Confusion matrix](results/mobilenetv2/confusion_matrix.png) | ![ROC curves](results/mobilenetv2/roc_curve.png) | ![Training curves](results/mobilenetv2/training_curves.png) |

The jump in the training curves at epoch 10 is where fine-tuning of the backbone starts.

### How to read these numbers

The validation scores come from random splits of partly augmented data, so near-identical frames and augmented copies can
appear on both sides of the split. They show that the models fit the data well, not how they perform on new users.
The live test on unseen people is the more meaningful check, and a quantitative per-person evaluation is future work.

## Repository structure

```
Eye-Drive-Model/
├── notebooks/
│   ├── data_collection.ipynb      # collect iris crops with MediaPipe
│   ├── train.ipynb                # CNN feature extractor, SVM, Random Forest (final pipeline)
│   ├── test.ipynb                 # live webcam tests (CNN+SVM, end-to-end CNN)
│   ├── train_mobilenetv2.ipynb    # MobileNetV2 two-phase training + evaluation
│   ├── test_mobilenetv2.ipynb     # live webcam test for MobileNetV2
│   └── connect_with_mqtt.ipynb    # optional: publish predictions over MQTT, benchmark all models
├── experiments/                   # earlier MobileNetV2 experiments (head-only, script version)
├── final_models/
│   ├── svm_model/                 # final_extractor.h5 + final_model.pkl
│   ├── random_forest/             # final_rf_model.pkl
│   ├── cnn_model/                 # final_cnn_model.h5
│   └── mobilenetv2/               # pupil_classifier.keras
├── results/                       # reports and plots
├── data/                          # dataset goes here (not tracked)
├── requirements.txt
└── README.md
```

### Class index order

The models do not share the same class order. Each notebook uses the correct one, but keep it in mind when reusing the files.

| Models                              | Order                                   |
|-------------------------------------|-----------------------------------------|
| CNN features + SVM / RF, end-to-end CNN | `center, stop, left, right, up`      |
| MobileNetV2                         | `center, left, right, stop, up`         |

## Getting started

```bash
git clone https://github.com/<your-username>/Eye-Drive-Model.git
cd Eye-Drive-Model
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. **Try the trained models** (webcam required, press `q` to quit): run `notebooks/test.ipynb` or `notebooks/test_mobilenetv2.ipynb`.
   The model files are already in `final_models/`.
2. **Retrain:** download the dataset into `data/pupil_dataset/` (see `data/README.md`), then run `notebooks/train.ipynb`
   (final pipeline) or `notebooks/train_mobilenetv2.ipynb`. Both write the models into `final_models/`.

The models were saved with Keras 3.9-3.10 and scikit-learn 1.6.1, so `requirements.txt` pins compatible versions.

## Notes and limitations

- Models were trained and tested on webcam images of a single eye region; accuracy under very different cameras or
  lighting is not guaranteed.
- OpenCV delivers BGR frames. The grayscale models do not care, but MobileNetV2 expects RGB, so the live notebooks convert first.
- `connect_with_mqtt.ipynb` is an optional demo that turns predictions into movement commands and sends them over MQTT.
  It defaults to a public broker; use your own broker and topic (`MQTT_BROKER`, `MQTT_PORT`, `MQTT_TOPIC`)
  for anything beyond a quick test.

## Citation

If you use this project or the dataset, please cite the EyeDrive Eye-Gaze Dataset and acknowledge the EyeDrive project.
