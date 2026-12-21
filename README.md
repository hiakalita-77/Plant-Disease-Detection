
# Plant Disease Detection Using Hybrid CNN and Stacking Ensemble

## About the Project

This project was developed to identify plant diseases using leaf images. The main idea behind this project is to combine features from different CNN models and use a stacking ensemble classifier for disease prediction.

We used ResNet50, DenseNet121 and MobileNetV2 for feature extraction. The extracted features are combined, scaled and passed to the trained classifier.

A simple web application was developed using Streamlit, where users can upload a leaf image and view the predicted disease along with its class probabilities.

## Technologies Used

- Python
- TensorFlow and Keras
- Scikit-learn
- NumPy
- Joblib
- Pillow
- Streamlit

## Dataset

The project includes the PlantVillage and PlantDoc datasets. Dataset preparation, balancing and splitting were carried out before model training.

The datasets and extracted feature files are not included in this repository due to their large size.

## Methodology

1. Collect and preprocess plant leaf images.
2. Extract features using ResNet50, DenseNet121 and MobileNetV2.
3. Combine the extracted features.
4. Apply feature scaling.
5. Classify plant diseases using a stacking ensemble model.
6. Display the prediction through the Streamlit application.

## Application Features

- Upload plant leaf images in JPG, JPEG or PNG format.
- Check whether the uploaded image is likely to contain a leaf using a green pixel ratio.
- Predict the plant disease.
- Display class probabilities.

## Screenshots

### Application Dashboard

![Dashboard](screenshots/dashboard.png)

### Prediction and Class Probabilities

![Prediction Results](screenshots/probabilities.png)

## Project Structure

```text
Plant-Disease-Detection/
├── app.py
├── aug.py
├── train.py
├── trainn.py
├── labelscsv.py
├── split_dataset.py
├── splitcount.py
├── label_encoder.pkl
├── scaler.pkl
├── pca.pkl
├── requirements.txt
├── screenshots/
│   ├── dashboard.png
│   └── probabilities.png
├── .gitignore
└── README.md
```

## How to Run

Clone the repository:

```bash
git clone https://github.com/hiakalita-77/Plant-Disease-Detection.git
cd Plant-Disease-Detection
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Place the trained model file `plant_hybrid_stacking.pkl`
in the project folder before running the application.

Run the application:

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Note

The trained stacking model is approximately 405 MB and is not included in this repository because of GitHub's regular file size limit.

The application was run locally using Python 3.10.11. An internet connection may be required to download the pretrained CNN weights during the first run.

## Future Scope

- Improve the classification performance.
- Reduce the model size and prediction time.
- Improve leaf image validation.
- Include more plant disease categories.
- Deploy the application online.

## Conclusion

Through this project, we explored how features from different CNN architectures can be combined for plant disease classification. We also developed a Streamlit application to make the trained model easier to use.

This project was developed for academic purposes.

## Author

Hia Kalita

B.Tech, Information Technology

North Eastern Hill University, Shillong
