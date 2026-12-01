# Aerial Object Classification: Bird vs Drone

Deep-learning project that classifies an aerial image as a **bird** or a **drone**, with a Streamlit web app for live predictions.

> Author: [your name] | Live app: [paste your Streamlit link here] | Video: [paste your video link here]

## Why this matters

Telling birds from drones matters for airport and airspace safety, wildlife protection and security monitoring. A missed drone is more dangerous than a false alarm, so recall for the *drone* class is tracked as closely as accuracy.

## Dataset

| Split | Bird | Drone | Total |
|---|---|---|---|
| Train | 1,414 | 1,248 | 2,662 |
| Validation | 217 | 225 | 442 |
| Test | 121 | 94 | 215 |

The training set is slightly imbalanced (about 53% birds, 47% drones), so precision, recall and F1 are reported as well as accuracy.

## Approach

1. **Data check:** class balance, sample images and image sizes.
2. **Preprocessing:** all images resized to 224 x 224 and pixel values scaled to [0, 1].
3. **Augmentation (training only):** horizontal flip, rotation, zoom, brightness and shifts.
4. **Models**
   - **Custom CNN:** 4 convolution blocks with batch normalization and max-pooling, dropout 0.5.
   - **MobileNetV2** (transfer learning): frozen ImageNet base first, then fine-tuning of the last 30 layers.
   - **EfficientNetB0** (transfer learning): same two-phase training.
5. **Training:** Adam optimizer, EarlyStopping, ModelCheckpoint and ReduceLROnPlateau.
6. **Evaluation on the untouched test set:** accuracy, precision, recall, F1, confusion matrix and classification report.
7. **Deployment:** the best model is saved and served with Streamlit.

## Results (test set, 215 images)

| Model | Accuracy | Precision (drone) | Recall (drone) | F1 (drone) | Training time (min) |
|---|---|---|---|---|---|
| Custom CNN | TBD | TBD | TBD | TBD | TBD |
| MobileNetV2 | TBD | TBD | TBD | TBD | TBD |
| EfficientNetB0 | 0.97 | 0.98 | 0.96 | 0.97 | TBD |

**Best model:** TBD (name of the model chosen in the comparison step, and why).

**Notes**
- The test set is small (215 images), so a difference of one percentage point is only 2 or 3 images. Small gaps between models should not be over-interpreted.
- TBD: add one or two sentences about overfitting, based on the accuracy/loss graphs, and about which model generalizes best.

## Run the app

    pip install -r requirements.txt
    streamlit run app.py

Then upload a jpg or png image and the app shows the predicted class with a confidence score. Predictions under 70% confidence show a warning.

## Repository contents

- `app.py`: Streamlit app
- `best_model.keras`: best trained model
- `class_names.json`: class order (bird = 0, drone = 1)
- `requirements.txt`
- `Task2_Aerial_Bird_vs_Drone.ipynb`: full training and evaluation
- `README.md`

## Limitations and future work

- Small dataset and a small test set; results may differ on images from other cameras, heights or weather.
- Small or distant objects are harder to classify.
- Next steps: YOLOv8 object detection with bounding boxes, more data and class balancing, and testing on video frames.
