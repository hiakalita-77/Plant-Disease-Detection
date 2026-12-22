
# Plant Disease Detection Using Hybrid CNN and Stacking Ensemble

[Live Demo](https://plant-disease-detection-hia.streamlit.app/) · [Trained Model](https://huggingface.co/Hiakalita-77/Plant-Disease-Detection-Model)

Open **Try a sample**, choose a tomato leaf and click **Predict Disease**. You can also select **Upload a photo** to try your own JPG or PNG. The first prediction may take a little longer while the app loads the models.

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

We included three sample photos so you can try the app without downloading the full datasets. The labels below come from PlantVillage. The app runs the model on the selected photo to make its own prediction.

| Yellow leaf curl | Target spot | Leaf mold |
| --- | --- | --- |
| [![Yellow leaf curl](sample_data/yellow_virus.jpg)](sample_data/yellow_virus.jpg) | [![Target spot](sample_data/target_spot.jpg)](sample_data/target_spot.jpg) | [![Leaf mold](sample_data/leaf_mold.jpg)](sample_data/leaf_mold.jpg) |
| [Original photo](https://github.com/spMohanty/PlantVillage-Dataset/blob/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/raw/color/Tomato___Tomato_Yellow_Leaf_Curl_Virus/0036c89d-7743-4895-9fcf-b8d2c1fc8455___YLCV_NREC%200313.JPG) | [Original photo](https://github.com/spMohanty/PlantVillage-Dataset/blob/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/raw/color/Tomato___Target_Spot/0044d10f-7062-4655-8abd-9fffc5b2f152___Com.G_TgS_FL%207908.JPG) | [Original photo](https://github.com/spMohanty/PlantVillage-Dataset/blob/7f7ecc7e1eaca78107e3affe7cb5abd9427e139a/raw/color/Tomato___Leaf_Mold/0160c3b5-d89e-40e5-a313-49ae1524040a___Crnl_L.Mold%206823.JPG) |

Photos from [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) by Sharada P. Mohanty, David P. Hughes and Marcel Salathé, [2016](https://doi.org/10.3389/fpls.2016.01419). The images are unchanged apart from their filenames and are shared under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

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
├── sample_data/
│   ├── yellow_virus.jpg
│   ├── target_spot.jpg
│   └── leaf_mold.jpg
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


## Future Scope

- Improve disease classification performance.
- Reduce model size and prediction time.
- Include more plant species and disease categories.
- Improve leaf image validation.

## Conclusion

Through this project, we explored the use of different CNN architectures for feature extraction and ensemble learning for plant disease classification. We also developed a simple interface to make disease prediction easier for users.

This project was developed for academic purposes. The predictions should not be considered a substitute for professional agricultural advice.

## Author

Hia Kalita

B.Tech in Information Technology

North Eastern Hill University, Shillong
