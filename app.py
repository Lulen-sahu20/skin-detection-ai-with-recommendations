import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet50
from torchvision import transforms

from PIL import Image

import numpy as np
import cv2

import os
from google import genai


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Skin Disease Classification",
    page_icon="🩺",
    layout="wide"
)


# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =========================================================
# GEMINI API CONFIGURATION
# =========================================================

# IMPORTANT:
# Set your Gemini API key as an environment variable.
#
# Windows PowerShell:
# $env:GEMINI_API_KEY="YOUR_API_KEY"
#
# Do NOT put your real API key directly in this file.

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if GEMINI_API_KEY:

    gemini_client = genai.Client(
        api_key=GEMINI_API_KEY
    )

else:

    gemini_client = None


# =========================================================
# GEMINI MODEL
# =========================================================

# If Gemini 1.5 Pro is available for your API key,
# you can use this model.

GEMINI_MODEL = "gemini-3.6-flash"


# =========================================================
# MODEL PATH
# =========================================================

MODEL_PATH = "skin_disease_resnet50_best.pth"


# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device
    )

    class_names = checkpoint["class_names"]
    num_classes = checkpoint["num_classes"]

    model = resnet50(
        weights=None
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    model.eval()

    return model, class_names


model, class_names = load_model()


# =========================================================
# IMAGE TRANSFORMATION
# =========================================================

transform = transforms.Compose([

    transforms.Resize(
        (224, 224)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],

        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# =========================================================
# GRAD-CAM CLASS
# =========================================================

class GradCAM:

    def __init__(
        self,
        model,
        target_layer
    ):

        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.forward_handle = (
            target_layer.register_forward_hook(
                self.forward_hook
            )
        )

        self.backward_handle = (
            target_layer.register_full_backward_hook(
                self.backward_hook
            )
        )


    def forward_hook(
        self,
        module,
        input,
        output
    ):

        self.activations = output


    def backward_hook(
        self,
        module,
        grad_input,
        grad_output
    ):

        self.gradients = grad_output[0]


    def generate(
        self,
        input_tensor,
        class_index
    ):

        self.model.eval()

        self.model.zero_grad(
            set_to_none=True
        )

        # Grad-CAM requires gradients.
        # Therefore, do NOT use torch.no_grad() here.

        output = self.model(
            input_tensor
        )

        score = output[
            0,
            class_index
        ]

        score.backward()

        gradients = self.gradients
        activations = self.activations

        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (
            weights * activations
        ).sum(
            dim=1,
            keepdim=True
        )

        cam = F.relu(
            cam
        )

        cam = F.interpolate(
            cam,
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze()

        cam -= cam.min()

        max_value = cam.max()

        if max_value > 0:

            cam /= max_value

        return cam.detach().cpu().numpy()


# =========================================================
# CREATE GRAD-CAM
# =========================================================

target_layer = model.layer4[-1]

gradcam = GradCAM(
    model,
    target_layer
)


# =========================================================
# PREDICTION FUNCTION
# =========================================================

def predict_image(
    uploaded_image
):

    # -----------------------------------------
    # CONVERT IMAGE
    # -----------------------------------------

    image = uploaded_image.convert(
        "RGB"
    )


    # -----------------------------------------
    # PREPARE TENSOR
    # -----------------------------------------

    input_tensor = transform(
        image
    ).unsqueeze(0)

    input_tensor = input_tensor.to(
        device
    )


    # -----------------------------------------
    # NORMAL PREDICTION
    # -----------------------------------------

    model.eval()

    with torch.no_grad():

        outputs = model(
            input_tensor
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predicted_class = torch.argmax(
            probabilities,
            dim=1
        ).item()

        confidence = probabilities[
            0,
            predicted_class
        ].item()


    predicted_disease = class_names[
        predicted_class
    ]


    # -----------------------------------------
    # GRAD-CAM
    # -----------------------------------------

    cam = gradcam.generate(
        input_tensor,
        predicted_class
    )


    # -----------------------------------------
    # ORIGINAL IMAGE
    # -----------------------------------------

    original = np.array(
        image.resize(
            (224, 224)
        )
    )


    # -----------------------------------------
    # CREATE HEATMAP
    # -----------------------------------------

    cam_uint8 = np.uint8(
        cam * 255
    )

    heatmap = cv2.applyColorMap(
        cam_uint8,
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )


    # -----------------------------------------
    # OVERLAY
    # -----------------------------------------

    overlay = cv2.addWeighted(
        original,
        0.6,
        heatmap,
        0.4,
        0
    )


    return (
        predicted_disease,
        confidence,
        original,
        overlay,
        probabilities.cpu().numpy()[0]
    )


# =========================================================
# GEMINI RECOMMENDATION FUNCTION
# =========================================================

def get_disease_recommendation(
    disease,
    confidence
):

    # -----------------------------------------
    # CHECK API KEY
    # -----------------------------------------

    if gemini_client is None:

        return (
            "⚠️ Gemini API key is not configured.\n\n"
            "Please configure the GEMINI_API_KEY "
            "environment variable and restart the app."
        )


    # -----------------------------------------
    # PROMPT
    # -----------------------------------------

    prompt = f"""
You are an educational skin-health information assistant.

A machine learning image classification model has predicted:

Predicted condition: {disease}
Model confidence: {confidence * 100:.2f}%

IMPORTANT:
The prediction comes from an AI image classification model.
Do NOT describe this prediction as a confirmed medical diagnosis.

Provide concise, reliable, easy-to-understand educational
information about the predicted condition.

Do NOT:
- Diagnose the patient
- Prescribe medication
- Recommend specific drug dosages
- Claim that the AI prediction is medically confirmed
- Replace advice from a dermatologist

Use exactly these sections:

### 🩺 Disease Overview
Briefly explain the condition.

### 🔍 Common Symptoms
Describe common symptoms or visible characteristics.

### ⚠️ Possible Risk Factors
Explain common factors associated with the condition.

### 💡 General Recommendations
Provide safe, general steps that may help someone manage
or care for their skin.

### 🛡️ Prevention and Skin Care
Provide general prevention and skin-care suggestions.

### 👨‍⚕️ When to Consult a Dermatologist
Explain situations where professional medical evaluation
is recommended.

Keep the response concise and suitable for a Streamlit
application.

Finish with:

⚠️ This information is for educational purposes only.
The AI prediction and recommendations should not be
considered a medical diagnosis. Consult a qualified
healthcare professional for diagnosis and treatment.
"""


    # -----------------------------------------
    # CALL GEMINI
    # -----------------------------------------

    try:

        response = gemini_client.models.generate_content(

            model=GEMINI_MODEL,

            contents=prompt

        )

        return response.text


    except Exception as e:

        return (
            "⚠️ Unable to generate recommendations.\n\n"
            f"Gemini API error: {str(e)}"
        )


# =========================================================
# HEADER
# =========================================================

st.title(
    "🩺 Skin Disease Classification"
)

st.markdown(
    """
    ### Skin Disease Detection with Grad-CAM

    Upload a skin image to predict the disease,
    visualize the regions that influenced the prediction,
    and receive AI-generated educational information.
    """
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header(
        "About the Model"
    )

    st.write(
        "**Model:** ResNet50"
    )

    st.write(
        "**Number of Classes:** "
        f"{len(class_names)}"
    )

    st.write(
        "**Best Validation Accuracy:** "
        "89.56%"
    )

    st.write(
        "**Device:** "
        f"{device}"
    )

    st.markdown(
        "---"
    )

    st.subheader(
        "Supported Classes"
    )

    for class_name in class_names:

        st.write(
            f"• {class_name}"
        )


# =========================================================
# IMAGE UPLOADER
# =========================================================

uploaded_file = st.file_uploader(
    "Upload a skin disease image",
    type=[
        "jpg",
        "jpeg",
        "png"
    ]
)


# =========================================================
# PROCESS IMAGE
# =========================================================

if uploaded_file is not None:

    uploaded_image = Image.open(
        uploaded_file
    ).convert(
        "RGB"
    )


    # -----------------------------------------
    # SHOW UPLOADED IMAGE
    # -----------------------------------------

    st.subheader(
        "Uploaded Image"
    )

    st.image(
        uploaded_image,
        caption="Uploaded Skin Image",
        width=400
    )


    # -----------------------------------------
    # PREDICT BUTTON
    # -----------------------------------------

    if st.button(
        "🔍 Predict Disease",
        type="primary"
    ):

        with st.spinner(
            "Analyzing image..."
        ):

            (
                disease,
                confidence,
                original,
                gradcam_image,
                probabilities
            ) = predict_image(
                uploaded_image
            )


        # =====================================
        # PREDICTION RESULT
        # =====================================

        st.success(
            "Prediction completed successfully!"
        )

        st.subheader(
            "Prediction Result"
        )


        col1, col2 = st.columns(2)


        with col1:

            st.metric(
                "Predicted Disease",
                disease
            )


        with col2:

            st.metric(
                "Confidence",
                f"{confidence * 100:.2f}%"
            )


        # =====================================
        # GRAD-CAM
        # =====================================

        st.subheader(
            "🔥 Grad-CAM Explanation"
        )

        st.write(
            """
            The Grad-CAM visualization highlights the image
            regions that contributed to the model's prediction.
            """
        )


        col1, col2 = st.columns(2)


        with col1:

            st.image(
                original,
                caption="Original Image",
                use_container_width=True
            )


        with col2:

            st.image(
                gradcam_image,
                caption="Grad-CAM Visualization",
                use_container_width=True
            )


        # =====================================
        # CLASS PROBABILITIES
        # =====================================

        st.subheader(
            "Class Probabilities"
        )


        probability_dict = {

            class_names[i]:
            float(probabilities[i])

            for i in range(
                len(class_names)
            )
        }


        sorted_probabilities = dict(
            sorted(
                probability_dict.items(),
                key=lambda x: x[1],
                reverse=True
            )
        )


        for name, probability in (
            sorted_probabilities.items()
        ):

            st.write(
                f"**{name}** — "
                f"{probability * 100:.2f}%"
            )

            st.progress(
                float(probability)
            )


        # =====================================
        # GEMINI AI RECOMMENDATION
        # =====================================

        st.markdown(
            "---"
        )

        st.subheader(
            "🤖 AI-Powered Disease Information & Recommendations"
        )

        st.write(
            f"Educational information based on the "
            f"predicted condition: **{disease}**"
        )


        with st.spinner(
            "Generating disease information and recommendations..."
        ):

            recommendation = (
                get_disease_recommendation(
                    disease,
                    confidence
                )
            )


        # Display Gemini response

        st.markdown(
            recommendation
        )


        # -----------------------------------------
        # MEDICAL DISCLAIMER
        # -----------------------------------------

        st.warning(
            """
            ⚠️ **Medical Disclaimer**

            This application is an educational/research project.
            The AI prediction and generated recommendations are
            not a medical diagnosis and should not replace advice
            from a qualified dermatologist or healthcare professional.
            """
        )


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    "---"
)

st.caption(
    "Skin Disease Classification using ResNet50, "
    "Grad-CAM and Gemini AI"
)
