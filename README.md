
# Plant Disease Detection Using Hybrid CNN and Stacking Ensemble

## About the Project

This project was developed to identify plant diseases using leaf images. Our main objective was to combine features from different CNN architectures and use a stacking ensemble classifier for disease prediction.

We used ResNet50, DenseNet121 and MobileNetV2 for feature extraction. The extracted features are combined, scaled and passed to the trained classifier.

We also developed a simple web application using Streamlit where users can upload a leaf image and view the predicted disease along with its class probabilities.

## Technologies Used

- Python
- TensorFlow
- Keras
- Scikit-learn
- NumPy
- Joblib
- Pillow
- Streamlit
- Hugging Face Hub

## Dataset

We used the PlantVillage and PlantDoc datasets for this project. Dataset preparation, augmentation, balancing and splitting were carried out before training.

The datasets and extracted feature files are not included in this repository due to their large size.

## Methodology

1. Collection and preprocessing of leaf images.
2. Feature extraction using ResNet50, DenseNet121 and MobileNetV2.
3. Combination of extracted features.
4. Feature scaling.
5. Classification using a stacking ensemble model.
6. Disease prediction through the Streamlit application.

## Application Features

- Upload leaf images in JPG, JPEG or PNG format.
- Basic leaf image validation using green pixel ratio.
- Plant disease prediction.
- Display of class probabilities.
- Automatic model downloading from Hugging Face when the local model is unavailable.

## Screenshots

### Application Dashboard

![Dashboard](screenshots/dashboard.png)

### Disease Prediction and Class Probabilities

![Prediction Results](screenshots/probabilities.png)

## Trained Model

The trained stacking ensemble model is approximately 405 MB. Due to GitHub's file size limit, the model is hosted separately on Hugging Face.

Model link:

https://huggingface.co/Hiakalita-77/Plant-Disease-Detection-Model

Model file: `plant_hybrid_stacking.pkl`

The application uses the local model if it is available. Otherwise, it downloads the model from Hugging Face.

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

## How to Run the Project

Clone the repository:

```bash
git clone https://github.com/hiakalita-77/Plant-Disease-Detection.git
```

Open the project directory:

```bash
cd Plant-Disease-Detection
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

Open the following address in your browser:

http://localhost:8501

An internet connection is required during the first run if the trained model and pretrained CNN weights are not available locally.

The project was developed and tested locally using Python 3.10.11.


## Live Application

The application is deployed on Streamlit Cloud, and the trained model is hosted on Hugging Face.

[Live Demo](https://plant-disease-detection-hia1.streamlit.app/)

[Trained Model](https://huggingface.co/Hiakalita-77/Plant-Disease-Detection-Model)

## Future Scope

- Improve disease classification performance.
- Reduce model size and prediction time.
- Include more plant species and disease categories.
- Improve leaf image validation.
- Make the application accessible online.

## Conclusion

Through this project, we explored the use of different CNN architectures for feature extraction and ensemble learning for plant disease classification. We also developed a simple interface to make disease prediction easier for users.

This project was developed for academic purposes. The predictions should not be considered a substitute for professional agricultural advice.

## Author

Hia Kalita

B.Tech in Information Technology

North Eastern Hill University, Shillong
