# Final models

| File                                   | Model                                        | Input                 |
|----------------------------------------|----------------------------------------------|-----------------------|
| `svm_model/final_extractor.h5`         | CNN feature extractor (32-d)                 | 128x128 grayscale     |
| `svm_model/final_model.pkl`            | SVM on the extracted features (final model)  | 32-d feature vector   |
| `random_forest/final_rf_model.pkl`     | Random Forest on the same features           | 32-d feature vector   |
| `cnn_model/final_cnn_model.h5`         | End-to-end CNN                               | 128x128 grayscale     |
| `mobilenetv2/pupil_classifier.keras`   | Fine-tuned MobileNetV2                       | 224x224 RGB           |

Class order: `center, stop, left, right, up` for everything except MobileNetV2 (`center, left, right, stop, up`).

`train.ipynb` and `train_mobilenetv2.ipynb` regenerate these files.
