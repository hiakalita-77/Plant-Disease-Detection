

\# 🌿 Plant Disease Detection Using Hybrid CNN and Stacking Ensemble



\## 📌 Project Overview



Plant Disease Detection is a machine learning and deep learning-based application designed to identify plant diseases from leaf images.



The system combines three pretrained Convolutional Neural Network (CNN) architectures — ResNet50, DenseNet121, and MobileNetV2 — for feature extraction. The extracted features are fused and processed using a stacking ensemble classifier to predict plant diseases.



The application provides an interactive web interface developed using Streamlit.



\## 🎯 Objectives



\- Detect plant diseases using leaf images.

\- Implement hybrid CNN-based feature extraction.

\- Combine features from multiple deep learning architectures.

\- Perform disease classification using a stacking ensemble.

\- Develop a user-friendly web application.

\- Support early identification of plant diseases.



\## ✨ Key Features



\- Interactive Streamlit dashboard

\- Plant leaf image upload

\- Green pixel-based leaf validation

\- Automatic image preprocessing

\- Hybrid CNN feature extraction

\- Feature fusion and scaling

\- Stacking ensemble classification

\- Disease prediction

\- Class probability display

\- Support for JPG, JPEG, and PNG images



\## 🛠️ Technologies Used



| Technology | Purpose |

|---|---|

| Python | Programming language |

| TensorFlow | Deep learning framework |

| Keras | CNN implementation |

| ResNet50 | Feature extraction |

| DenseNet121 | Feature extraction |

| MobileNetV2 | Feature extraction |

| Scikit-learn | Machine learning and preprocessing |

| NumPy | Numerical computation |

| Joblib | Model serialization and loading |

| Pillow | Image processing |

| Streamlit | Web application |

| Git and GitHub | Version control |



\## 🧠 Model Architecture



The proposed system combines three pretrained CNN models with a stacking ensemble classifier.



\### Workflow



```text

Plant Leaf Image

&#x20;       |

&#x20;       v

Leaf Image Validation

&#x20;       |

&#x20;       v

Image Preprocessing (224 x 224)

&#x20;       |

&#x20;       v

+--------------------------------------+

| ResNet50 | DenseNet121 | MobileNetV2  |

+--------------------------------------+

&#x20;       |

&#x20;       v

Hybrid Feature Extraction

&#x20;       |

&#x20;       v

Feature Fusion

&#x20;       |

&#x20;       v

Feature Scaling

&#x20;       |

&#x20;       v

Stacking Ensemble Classifier

&#x20;       |

&#x20;       v

Disease Prediction

&#x20;       |

&#x20;       v

Class Probabilities

```



\## 🔬 Methodology



\### 1. Image Acquisition



The user uploads a plant leaf image through the Streamlit application.



\### 2. Leaf Validation



A green pixel ratio-based heuristic checks whether the uploaded image is likely to contain a plant leaf.



\### 3. Image Preprocessing



The image is converted to RGB format and resized to 224 x 224 pixels. Model-specific preprocessing is applied before feature extraction.



\### 4. Feature Extraction



Three pretrained CNN architectures are used:



\- ResNet50

\- DenseNet121

\- MobileNetV2



These models extract visual features from the uploaded image.



\### 5. Feature Fusion



The extracted features from all three CNN architectures are concatenated into a single feature vector.



\### 6. Feature Scaling



The fused features are transformed using the saved scaler.



\### 7. Disease Classification



The trained stacking ensemble classifier predicts the plant disease category.



\### 8. Result Visualization



The application displays the predicted class along with class probabilities.



\## 📊 Datasets



The local project contains the following dataset directories:



\- PlantVillage

\- PlantDoc

\- MergedBalancedDataset

\- balanced\_dataset\_split



The dataset files and extracted feature arrays are excluded from this repository because of their large size.




## 📸 Application Screenshots

### 1. Application Dashboard

![Application Dashboard](screenshots/dashboard.png)

### 2. Disease Prediction and Class Probabilities

![Disease Prediction and Class Probabilities](screenshots/probabilities.png)

\## 📂 Project Structure



```text

Plant-Disease-Detection/

|

|-- app.py

|-- aug.py

|-- train.py

|-- trainn.py

|-- labelscsv.py

|-- split\_dataset.py

|-- splitcount.py

|-- label\_encoder.pkl

|-- scaler.pkl

|-- pca.pkl

|-- requirements.txt

|-- .gitignore

|-- README.md

|

|-- screenshots/

|   |-- dashboard.png

|   |-- prediction.png

|   |-- probabilities.png

```



\## ⚙️ Installation and Setup



\### Step 1: Clone the Repository



```bash

git clone https://github.com/hiakalita-77/Plant-Disease-Detection.git

```



\### Step 2: Navigate to the Project Directory



```bash

cd Plant-Disease-Detection

```



\### Step 3: Create a Virtual Environment



```bash

python -m venv .venv

```



\### Step 4: Activate the Virtual Environment



For Windows:



```bash

.venv\\Scripts\\activate

```



For Linux or macOS:



```bash

source .venv/bin/activate

```



\### Step 5: Install Dependencies



```bash

pip install -r requirements.txt

```



\### Step 6: Add the Trained Model



Place the following trained model file inside the project directory:



```text

plant\_hybrid\_stacking.pkl

```



The trained model is approximately 405 MB and is not included in the repository due to GitHub's regular file size limitations.



The application also requires:



\- scaler.pkl

\- label\_encoder.pkl



The pretrained CNN weights may require an internet connection during the first execution.



\### Step 7: Run the Application



```bash

python -m streamlit run app.py

```



Open the following URL in your browser:



http://localhost:8501



\## 💻 How to Use



1\. Launch the Streamlit application.

2\. Click on Browse Files.

3\. Upload a plant leaf image.

4\. Wait for image analysis.

5\. View the predicted disease category.

6\. Check the class probabilities.



\## 🚀 Deployment



The application has been developed using Streamlit and tested locally on Windows with Python 3.10.11.



Cloud deployment is planned. Separate hosting of the large trained model is required before the application can be deployed publicly.



\## 🌱 Applications



\- Smart agriculture

\- Plant disease identification

\- Agricultural research

\- Crop health monitoring

\- Precision farming

\- AI-assisted agricultural decision support



\## 🔮 Future Improvements



\- Optimize trained model size.

\- Deploy the application on a cloud platform.

\- Improve leaf validation.

\- Reduce prediction time.

\- Develop a mobile-friendly interface.

\- Add disease management recommendations.

\- Expand supported plant disease categories.

\- Improve model generalization.



\## ⚠️ Limitations and Disclaimer



The green pixel-based validation is a simple heuristic and may reject some diseased leaves or accept non-leaf images.



The application is intended for academic and research purposes. Predictions should not replace professional agricultural advice.



\## 👩‍💻 Author



\*\*Hia Kalita\*\*



B.Tech in Information Technology



North Eastern Hill University (NEHU), Shillong



GitHub: https://github.com/hiakalita-77



\## 🙏 Acknowledgements



\- PlantVillage Dataset

\- PlantDoc Dataset

\- TensorFlow and Keras

\- Scikit-learn

\- Streamlit

\- Open-source machine learning community



\---



⭐ If you find this project useful, consider starring the repository.



