# 🩺 Skin Disease Classification & Explainable AI

## AI Assisted Skin Disease Classifier with ResNet50, EfficientNet-B0, Grad-CAM and Gemini AI

🚨 **Important:**
### 🤖 Machine Learning Model
Due to GitHub file size limits, download the trained model file from [https://drive.google.com/file/d/1T3tNfMktCCK4uhhjM-GT8pra0Uf2wK3L/view?usp=sharing]. Place it in the main project folder before running the code.


End-to-end deep learning skin disease imaging application which uses Computer Vision, Transfer Learning, Explainable AI, Generative AI to classify skin disease images and provide visual explanations and educational information.

The application compares the ResNet50 and EfficientNet-B0 CNN architectures, selects the best performing model, applies Grad-CAM to visualize predictions, displays prediction probabilities and uses Gemini AI for educational information and general recommendation.

> ⚠️ Medical disclaimer: The application is for educational and research purposes only and is not a medical diagnostic tool.
---

### 📊 Dataset
You can download the skin disease image dataset used in this project from [Kaggle](https://www.kaggle.com/code/hermitsays/skin-disease-classification-with-resnet50/input).

## ✨ Features

🧠 Deep learning-assisted skin disease classification

🔬 ResNet50 and EfficientNet-B0 comparison
🏆 Automatic model selection
🔥 Grad-CAM explainability
📊 Class probability visualization
🤖 Gemini AI integration
💡 AI-powered educational information
🛡️ General prevention and skin-care recommendations
👨‍⚕️ Guidance on when to consult a dermatologist
🖥️ Interactive Streamlit web interface
⚡ CPU/GPU support
🔐 Environment-specific API keys
---
## 🎯 Project Overview
A typical image classification system looks like this:
```text
Skin Image
↓
Deep Learning Model
↓
Prediction
```
This project extends the standard image classification pipeline to provide richer insights into model predictions:
```text
Skin Image
│
▼
Image Preprocessing
│
▼
┌─────────────────────┐
│  Model Evaluation │
│           │
│ ResNet50      │
│    vs      │
│ EfficientNet-B0   │
└──────────┬──────────┘
│
▼
Automatic Selection
│
▼
Disease Prediction
│
┌──────────┼──────────┐
│     │     │
▼     ▼     ▼
Grad-CAM Probabilities Gemini AI
│     │     │
└──────────┼──────────┘
▼
Interactive Streamlit
Application
```
This project seeks to go beyond standard image classification by providing explainability, probability insights and educational layers.
---
# 🧠 Deep Learning Models
This project compares two pretrained CNN architectures.
## ResNet50
A pretrained ResNet50 architecture is fine-tuned for this task. The output layer is adjusted to the 9 classification targets.
### Validation Accuracy
89.56%
---
## EfficientNet-B0
EfficientNet-B0 is also trained as an alternative architecture.
It provides an alternate CNN encoder and is used for comparison. It is also fine-tuned to the 9 classification targets.
### Validation Accuracy
72.53%
---
# 🏆 Automatic Model Selection
The project contains a model registry which contains entries for all trained models. Each entry has:
- Model name
- Model path
- Validation accuracy
The application then automatically select the model with the highest validation accuracy:
### Comparison
| Model      | Validation Accuracy |
| --------------- | ------------------: |
| 🥇 ResNet50   |     89.56% |
| EfficientNet-B0 |     72.53% |
Based on this comparison, the application will use:
```text
Selected Model: ResNet50
Validation Accuracy: 89.56%
```
This design allows for easy comparison between multiple architectures.
---
# 🩻 Supported Skin Disease Classification Targets
The classifier supports 9 categories:
| # | Category       |
|---|---------------------|
| 1 | Actinic keratosis  |
| 2 | Atopic Dermatitis  |
| 3 | Benign keratosis  |
| 4 | Dermatofibroma   |
| 5 | Melanocytic nevus  |
| 6 | Melanoma      |
| 7 | Squamous cell carcinoma |
| 8 | Tinea Ringworm Candidiasis |
| 9 | Vascular lesion   |
---
# 📊 Dataset
This project uses an image-folder based dataset which contains:
- 697 train images
- 182 validation images
- 9 classification targets
The dataset follows the standard PyTorch `ImageFolder` format:
```text
Dataset
│
├── train
│  ├── Actinic keratosis
│  ├── Atopic Dermatitis
│  ├── Benign keratosis
│  ├── Dermatofibroma
│  ├── Melanocytic nevus
│  ├── Melanoma
│  ├── Squamous cell carcinoma
│  ├── Tinea Ringworm Candidiasis
│  └── Vascular lesion
│
└── val
├── Actinic keratosis
├── Atopic Dermatitis
├── Benign keratosis
├── Dermatofibroma
├── Melanocytic nevus
├── Melanoma
├── Squamous cell carcinoma
├── Tinea Ringworm Candidiasis
└── Vascular lesion
```
---
# 🖼️ Image Preprocessing
Images are processed at:
```text
Image resolution: 224 × 224 pixels
```
The training pipeline also includes:
- Random horizontal flips
- Random rotations
- Color jitter
- Tensor conversion
- Image normalization
The validation pipeline only contains resizing and normalization.
---
# ⚙️ Training Configurations
This project uses PyTorch and transfer learning to achieve good performance on the dataset.
## ResNet50
```text
Architecture   : ResNet50
Input Size    : 224 × 224
Loss       : Cross Entropy Loss
Label Smoothing : 0.1
Optimizer    : AdamW
Learning Rate  : 1e-4
Weight Decay   : 1e-4
```
## EfficientNet-B0
```text
Architecture   : EfficientNet-B0
Input Size    : 224 × 224
Loss       : Cross Entropy Loss
Label Smoothing : 0.1
Optimizer    : AdamW
Learning Rate  : 1e-3
Weight Decay   : 1e-4
```
---
# 🔥 Explainable AI with Grad-CAM
One of the interesting aspects of this project is that it provides Grad-CAM visualizations.
Deep learning models can be accurate but difficult to understand. For instance, consider the following prediction:
```text
Prediction:
Vascular lesion
Confidence:
89.98%
```
This prediction does not include any information about why the model made this prediction. Grad-CAM provides a useful explanation:
### Grad-CAM Pipeline
```text
Input Image
↓
ResNet50
↓
Feature Activations
↓
Target Prediction
↓
Gradients
↓
Grad-CAM Heatmap
↓
Heatmap + Original Image
```
This project uses Grad-CAM to visualize how the model arrives at its predictions. Specifically, it uses the final convolutional layer of ResNet50:
```python
target_layer = model.layer4[-1]
```
The heatmap is then overlaid on the original image:
> Grad-CAM is for model interpretation and should not be used as a medical aid.
---
# 📈 Prediction and Probability Analysis
Once an image has been uploaded, the model will predict a disease and display the confidence score:
### Predicted Disease
The disease with the highest probability.
### Confidence Score
The confidence score indicates how likely the model is to predict a certain disease.
### Class Probabilities
The model outputs a probability distribution over all classes. This means that the model will assign a probability to each of the 9 supported diseases:
```text
Prediction
────────────────────────────
Vascular lesion
Confidence
────────────────────────────
89.98%
Class Probabilities
────────────────────────────
Vascular lesion     ███████████████████ 89.98%
Actinic keratosis    ██          2.xx%
Melanoma         ██          1.xx%
Benign keratosis     ██          1.xx%
...
```
---
# 🤖 Gemini AI Integration
This project combines a deep learning model with Gemini AI to provide educational information and recommendations.
### Gemini AI is used to:
- Provide educational information about the predicted disease
- Offer general recommendations for skin care
- Provide information on when to consult a dermatologist
This produces a two stage AI pipeline:
```text
Image
↓
Computer Vision Model
↓
Predicted Condition
↓
Gemini AI
↓
Educational Information
```
---
# 💡 Gemini AI Educational Information
Gemini can be used to provide information about the predicted disease. Specifically, Gemini can provide:
### 🩺 Disease overview
A brief description of the predicted condition.
### 🔍 Common Symptoms
The most common signs of the condition.
### ⚠️ Risk Factors
The factors that may contribute to the development of the condition.
### 💡 General Recommendations
General recommendations and educational information about the predicted condition.
### 🛡️ Prevention and Skin Care
Recommendations for prevention and skin care.
### 👨‍⚕️ When to Consult a Dermatologist
Information about when to consult a dermatologist.
---
# 🖥️ Streamlit Web Interface
The user does not need to interact directly with the Python code. Instead, they can use the interactive Streamlit application:
### The user simply needs to:
1. Open the application
2. Upload a skin image
3. Start prediction
4. View predicted disease
5. View confidence score
6. View Grad-CAM visualization
7. View class probabilities
8. View Gemini educational information
9. Read general recommendations
---
# 🧩 Entire System Architecture
```text
┌───────────────────────────────────────────────┐
│          USER            │
│                        │
│       Upload Skin Image        │
└───────────────────────┬───────────────────────┘
│
▼
┌───────────────────────────────────────────────┐
│       IMAGE PREPROCESSING       │
│                        │
│    Resize → Tensor → Normalize       │
└───────────────────────┬───────────────────────┘
│
▼
┌───────────────────────────────────────────────┐
│       DEEP LEARNING MODEL        │
│                        │
│         ResNet50           │
└───────────────────────┬───────────────────────┘
│
▼
┌───────────────────────────────────────────────┐
│         PREDICTION          │
│                        │
│    Disease + Confidence + Probabilities  │
└───────┬───────────────┬───────────────┬────────┘
│         │         │
▼         ▼         ▼
┌────────────┐  ┌────────────┐  ┌──────────────┐
│  Grad-CAM  │  │ Probabilities │  │ Gemini AI │
│ Explainability │  │  Analysis  │  │ Educational │
└──────┬──────┘  └────┬──────┘  └───────┬──────┘
│         │         │
└─────────┬─────────┘
│
┌────────────────────┐
│  Streamlit UI  │
│          │
│ Complete Results  │
└────────────────────┘
```
---
# 📁 Project Structure
```text
Skin-Disease-Classification/
│
├── app.py
├── Skin disease classification.ipynb
│
├── skin_disease_resnet50_best.pth
├── efficientnet_b0_best.pth
│
├── requirements.txt
│
├── Split_smol/
│  ├── train/
│  │  ├── Actinic keratosis/
│  │  ├── Atopic Dermatitis/
│  │  ├── Benign keratosis/
│  │  ├── Dermatofibroma/
│  │  ├── Melanocytic nevus/
│  │  ├── Melanoma/
│  │  ├── Squamous cell carcinoma/
│  │  ├── Tinea Ringworm Candidiasis/
│  │  └── Vascular lesion/
│  │
│  └── val/
│    ├── Actinic keratosis/
│    ├── Atopic Dermatitis/
│    ├── Benign keratosis/
│    ├── Dermatofibroma/
│    ├── Melanocytic nevus/
│    ├── Melanoma/
│    ├── Squamous cell carcinoma/
│    ├── Tinea Ringworm Candidiasis/
│    └── Vascular lesion/
│
└── README.md
```
---
# 🛠️ Technologies
| # | Technologies     |
|---|---------------------|
| 1 | Python       |
| 2 | PyTorch       |
| 3 | TorchVision     |
| 4 | ResNet50      |
| 5 | EfficientNet-B0   |
| 6 | OpenCV       |
| 7 | Pillow       |
| 8 | NumPy        |
| 9 | Pandas       |
|10 | Scikit-learn    |
|11 | Matplotlib     |
|12 | Streamlit      |
|13 | Gemini AI      |
---
# 🚀 Installation
## 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```
---
## 2. Create a Virtual Environment
### Windows
```bash
python -m venv venv
venv\Scripts\activate
```
### Linux / macOS
```bash
python3 -m venv venv
source venv/bin/activate
```
---
## 3. Install Dependencies
```bash
pip install -r requirements.txt
```
Main dependencies:
```text
torch
torchvision
streamlit
opencv-python
numpy
Pillow
pandas
matplotlib
scikit-learn
google-genai
```
---
# 🔐 Gemini API Configuration
Gemini API key should be stored as an environment variable:
### Windows (PowerShell):
```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
```
### Linux / macOS:
```bash
export GEMINI_API_KEY="YOUR_API_KEY"
---
# 📸 Application Preview
Add your screenshots here:
```markdown
<img width="1916" height="1078" alt="skin disease output1" src="https://github.com/user-attachments/assets/1775c585-d467-417a-b0ff-48a563db13b2" />
<img width="1491" height="862" alt="Skin disease output2" src="https://github.com/user-attachments/assets/636196f9-28de-4eb3-8f90-4955b7e32380" />
<img width="1432" height="842" alt="Skin disease output3" src="https://github.com/user-attachments/assets/cfccbd1d-0dce-4509-8e3e-f772e93df1ae" />
<img width="1426" height="843" alt="Skin disease output4" src="https://github.com/user-attachments/assets/670a45e0-99ed-419f-9f8b-dda6bc3646f9" />


```
You can replace these paths with the actual paths to your screenshots.
---
# 📊 Model Performance
Current experimental results:
| Model      |  Accuracy |
| --------------- | ---------: |
| ResNet50    | 89.56% |
| EfficientNet-B0 | 72.53% |
The application then selects ResNet50:
> ```text
> Selected Model: ResNet50
> Validation Accuracy: 89.56%
> ```
---
# 🔬 Why Two Models?
Using two different CNN architectures allows us to compare their performance on the given task.
This project follows a simple ML development lifecycle:
```text
Train ResNet50
↓
Evaluate
Train EfficientNet-B0
↓
Evaluate
Compare Results
↓
Select Best Model
```
This makes the project easy to extend in the future.
---
# 🌟 Project Advantages
### 1. Beyond Classification
This application goes beyond a simple classification task. It provides:
- Classification results
- Explainable predictions
- Prediction probability analysis
- Educational information
- General recommendations
### 2. Explainable Predictions
The application uses Grad-CAM to provide a visual explanation of the prediction.
### 3. Model Comparison
The application compares multiple deep learning architectures.
### 4. Automatic Model Selection
The application selects the best model automatically.
### 5. Easy to Use
Streamlit makes the application easy to use.
### 6. Generative AI
Gemini can be used to provide educational information.
---
# ⚠️ Limitations
This is a research project and should be treated as such.
The dataset is relatively small.
The results are obtained on a validation set.
Real-world performance might differ.
The images can be taken under various conditions (lighting, camera quality, etc.).
The model might not generalize well to different populations.
The validation accuracy is not a substitute for a medical examination.
The confidence score is not a substitute for a medical examination.
The Grad-CAM visualization is for model interpretation.
The Gemini information should be treated as general educational information.
The application should not be used for medical advice.
---
# 🔮 Future Work
The following features can be added in the future:
- Bigger and more diverse dataset
- More skin disease classification targets
- Better class balance
- External validation
- Confusion matrix
- Precision, recall, F1-score
- ROC-AUC analysis
- Sensitivity and specificity
- Confidence calibration
- Better image-quality assessment
- Additional XAI methods
- Ensemble methods
- Model lightweighting
- Mobile application
- Cloud deployment
- Faster inference
- Better UX
---
# 🧪 Research Opportunities
This project can serve as a foundation for research in:
Medical image classification
Computer vision
Transfer learning
Explainable AI
Generative AI
Human-AI interaction
Healthcare education
Model benchmarking
Lightweight deep learning
---
# 🛡️ Medical Disclaimer
> This application is NOT a medical diagnostic tool. The predictions provided by the computer vision model are purely experimental and should not be treated as an actual diagnosis. The confidence scores represent model probabilities and should not be used as a substitute for a medical examination. The Grad-CAM heatmaps are for model interpretation and should not be used as a substitute for a medical examination. The Gemini model provides general educational information and should not be used to prescribe medication or recommend treatments. If you suspect that you have a skin disease, please consult a qualified healthcare professional or dermatologist.
---
# 🔒 Security
For production-grade applications:
- Store API keys outside of the code
- Use environment variables
- Never commit `.env` files to version control
- Never expose private datasets
- Use Git LFS for large files if necessary
---
# 📌 Project Status
🟢 Working Prototype
Current features:
```text
✅ Dataset preparation
✅ Model training
✅ ResNet50
✅ EfficientNet-B0
✅ Model comparison
✅ Automatic model selection
✅ Skin disease classification
✅ Confidence scoring
✅ Probability visualization
✅ Grad-CAM
✅ Streamlit interface
✅ Gemini AI integration
✅ Educational recommendations
```
---
# 🚀 Future Vision
The long-term vision for this project is to understand how different AI can work together to solve real-world problems in an interpretable and responsible way.
```text
COMPUTER VISION
│
▼
DEEP LEARNING
│
▼
CLASSIFICATION
│
┌─────────┴─────────┐
▼          ▼
EXPLAINABLE AI   PROBABILITY
│          │
└─────────┬─────────┘
▼
GENERATIVE AI
│
▼
EDUCATIONAL ASSISTANT
│
▼
HUMAN DECISION
```
The ultimate goal is to make better decisions, not to replace healthcare professionals with AI.
---
## 🩺 Skin Disease Classification & Explainable AI
### Deep Learning × Computer Vision × Explainable AI × Generative AI
PyTorch • ResNet50 • EfficientNet-B0 • Grad-CAM • Streamlit • Gemini AI
