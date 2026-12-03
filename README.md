# Aerial Object Classification: Bird vs Drone

Deep-learning project that classifies an aerial image as a **bird** or a **drone**, with a Streamlit web app for live predictions.

**Live app:** https://aerial-bird-vs-drone-equm6weqke2yl3fg5h33xb.streamlit.app
**Video walkthrough:** [https://drive.google.com/file/d/1ZszBSpi7MmtcAozj2ptsEwkdeouQK6Th/view?usp=drive_link]
**Author:** [Vullenga Manik]

## Why this matters

Telling birds from drones matters for airport and airspace safety, wildlife protection and security monitoring. A missed drone is more dangerous than a false alarm, so recall for the *drone* class is tracked as closely as accuracy.

## Dataset

| Split | Bird | Drone | Total |
|---|---|---|---|
| Train | 1,414 | 1,248 | 2,662 |
| Validation | 217 | 225 | 442 |
| Test | 121 | 94 | 215 |

The training set is slightly imbalanced (about 53% birds and 47% drones), so precision, recall and F1 are reported as well as accuracy.

## Approach

1. **Data check:** class balance, sample images and image sizes.
2. **Preprocessing:** all images resized to 224 x 224 and pixel values scaled to [0, 1].
3. **Augmentation (training images only):** horizontal flip, rotation, zoom, brightness and shifts.
4. **Models**
   - **Custom CNN:** 4 convolution blocks with batch normalization and max-pooling, dropout 0.5 (0.42M parameters).
   - **MobileNetV2** (transfer learning, 2.26M parameters): frozen ImageNet base first, then fine-tuning of the last 30 layers.
   - **EfficientNetB0** (transfer learning, 4.05M parameters): the same two-phase training.
5. **Training:** Adam optimizer, EarlyStopping, ModelCheckpoint and ReduceLROnPlateau.
6. **Evaluation on the untouched test set:** accuracy, precision, recall, F1, confusion matrix and classification report.
7. **Deployment:** the best model is saved and served with Streamlit.

## Results (test set, 215 images)

Precision, recall and F1 are for the *drone* class.

| Model | Accuracy | Precision | Recall | F1 | Training time (min) |
|---|---|---|---|---|---|
| Custom CNN | 0.437 | 0.437 | 1.000 | 0.608 | 14.5 |
| MobileNetV2 | **0.981** | 0.979 | **0.979** | **0.979** | 14.9 |
| EfficientNetB0 | **0.981** | **0.989** | 0.968 | 0.978 | 16.0 |

**Best model: MobileNetV2.** It matches EfficientNetB0 on accuracy (both make about 4 mistakes out of 215 images) and has the higher drone recall (0.979 vs 0.968), which matters most for safety. It also has about half the parameters (2.26M vs 4.05M) and trained faster, so it is the better choice for a web app.

**About the Custom CNN:** the custom CNN trained from scratch did not learn. It predicted *drone* for every test image, which gives an accuracy of 0.437 (the share of drones in the test set) and a recall of 1.0. A small network trained from scratch on about 2,600 images struggled, while the pretrained models reused features learned on ImageNet and reached about 98%.

**Notes**
- The test set is small (215 images), so a gap of one percentage point is only 2 or 3 images. Differences between the two best models should not be over-interpreted.
- Both transfer-learning models were fine-tuned with a very small learning rate in a second phase to adapt the pretrained features to birds and drones.

## Run the app

    pip install -r requirements.txt
    streamlit run app.py

Upload a jpg or png image and the app shows the predicted class with a confidence score. Predictions with less than 70% confidence show a warning.

## Repository contents

- `app.py`: Streamlit app
- `best_model.keras`: best trained model (MobileNetV2)
- `class_names.json`: class order (bird = 0, drone = 1)
- `requirements.txt`: dependencies
- `Task2_Aerial_Bird_vs_Drone.ipynb`: full training and evaluation notebook
- `README.md`: this file

## Limitations and future work

- Small dataset and a small test set; results may differ on images from other cameras, heights or weather.
- Small or distant objects are harder to classify.
- The custom CNN needs more tuning (lighter augmentation, a deeper network, a longer training run) to learn properly.
- Next steps: YOLOv8 object detection with bounding boxes, more data and class balancing, and testing on video frames.
