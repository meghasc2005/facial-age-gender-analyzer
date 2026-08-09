import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import gradio as gr
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from cartoon_detector import is_real_human_face
from llm_report import generate_report, answer_question
from emotion_detector import detect_emotion

GENDER_MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'gender_model.h5')
AGE_MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'age_model.h5')
gender_model = load_model(GENDER_MODEL_PATH, compile=False)
age_model = load_model(AGE_MODEL_PATH, compile=False)
face_cascade = cv2.CascadeClassifier(
    os.path.join(os.path.dirname(__file__), '..', 'src', 'haarcascade_frontalface_default.xml')
)
IMG_SIZE = 128
last_context = {"text": ""}

def analyze_image(image):
    if image is None:
        return "Please upload or capture an image.", ""

    temp_path = "temp_input.jpg"
    cv2.imwrite(temp_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    is_human, conf = is_real_human_face(temp_path)

    if not is_human:
        report = generate_report(is_human=False)
        last_context["text"] = report
        return report, "No face detected — try asking why, or upload a real photo."

    # Detect face and crop to it (matches training data format)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(60,60))

    if len(faces) > 0:
        # take the largest detected face
        x, y, w, h = max(faces, key=lambda f: f[2]*f[3])
        # add a little padding around the face
        pad = int(0.2 * w)
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(image.shape[1], x + w + pad), min(image.shape[0], y + h + pad)
        face_crop = image[y1:y2, x1:x2]
    else:
        face_crop = image  # fallback

    img_resized = cv2.resize(face_crop, (IMG_SIZE, IMG_SIZE))
    img_normalized = img_resized / 255.0
    img_batch = np.expand_dims(img_normalized, axis=0)

    gender_pred_prob = gender_model.predict(img_batch)[0][0]
    gender = 1 if gender_pred_prob > 0.5 else 0
    gender_confidence = gender_pred_prob if gender == 1 else 1 - gender_pred_prob
    age_pred = age_model.predict(img_batch)[0][0]
    age_estimate = int(round(age_pred))
    age_margin = 5
    dominant_emotion, emotion_scores = detect_emotion(temp_path)

    report = generate_report(
        is_human=True,
        gender=gender,
        gender_confidence=gender_confidence,
        age_estimate=age_estimate,
        age_margin=age_margin,
        emotion=dominant_emotion
    )
    last_context["text"] = report

    return report, "Ask me anything about this analysis below."

def chat_response(question, history):
    if not last_context["text"]:
        return "Please analyze an image first."
    answer = answer_question(last_context["text"], question)
    return answer

with gr.Blocks(title="Facial Age & Gender Analyzer") as demo:
    gr.Markdown("# 🧑 Facial Age & Gender Analyzer")
    gr.Markdown("Upload a photo or use your webcam. The AI will detect if it's a real human face and generate a demographic report.")

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(sources=["upload", "webcam"], label="Upload or Capture Image")
            analyze_btn = gr.Button("Analyze", variant="primary")

        with gr.Column():
            report_output = gr.Textbox(label="Demographic Report", lines=6)
            status_output = gr.Textbox(label="Status", lines=1)

    gr.Markdown("### Ask a follow-up question")
    chatbot = gr.ChatInterface(fn=chat_response, examples=["Why couldn't you detect gender?", "How confident is this prediction?"])

    analyze_btn.click(
        fn=analyze_image,
        inputs=image_input,
        outputs=[report_output, status_output]
    )

if __name__ == "__main__":
    demo.launch()