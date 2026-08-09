# Facial Age & Gender Analyzer

A CNN + GenAI-powered facial analysis tool that predicts **age**, **gender**, and **emotion** from a photo, detects whether an uploaded image is a real human face (rejecting cartoons/illustrations), and generates a natural-language demographic report using an LLM. Built as a capstone project for the Samsung Innovation Campus course.

---

<<<<<<< HEAD
##  What This Project Does
=======
## What This Project Does
>>>>>>> 18cf3c1cab65dbc76e9d882f3dc99b553850d354

1. Takes an image (upload or live webcam capture)
2. Detects whether the image contains a **real human face** — if not (e.g. a cartoon character), it explicitly says so instead of guessing
3. Predicts **gender** (male/female) using a custom-trained CNN
4. Predicts **age** using a second CNN (built with transfer learning on MobileNetV2)
5. Detects the **dominant emotion** (happy, sad, angry, neutral, etc.) using DeepFace
6. Sends these predictions to an LLM (Groq's Llama 3.1) to generate a readable demographic report
7. Lets the user ask follow-up questions about the analysis in a chat interface
8. All of this is wrapped in a simple **Gradio** web app

---

## Dataset

**[UTKFace Dataset](https://susanqq.github.io/UTKFace/)** — a large-scale face dataset with images labeled by age, gender, and ethnicity, based on filename encoding: `[age]_[gender]_[race]_[timestamp].jpg`, where gender is `0 = male` and `1 = female`.

- **Total images used:** 24,105 (after filtering out corrupted files and invalid labels)
- **Gender split:** 12,581 male (52.2%) / 11,523 female (47.8%)
- **Age range:** 0–116 years
- **Image size:** resized to 128×128×3 for training

### Class Distribution

| Bar Chart | Pie Chart |
|---|---|
| ![Gender Bar Chart](screenshots/gender_bar_chart.png) | ![Gender Pie Chart](screenshots/gender_pie_chart.png) |

### Age Distribution

![Age Distribution](screenshots/age_distribution.png)

---

##  Data Processing

1. Parsed each filename to extract `age` and `gender` labels
2. Loaded images with OpenCV, resized to 128×128, normalized pixel values to [0, 1]
3. Filtered out rows with corrupted images or invalid gender labels (a small number of files had malformed filenames)
4. Converted the dataset into a **pandas DataFrame** (`filename, source_folder, age, gender`) and saved as CSV
5. Converted all images into a single NumPy array (`image_arrays.npy`) for fast loading during training
6. Split into **80% train / 20% test**, stratified by gender for the classification task

---

<<<<<<< HEAD
## Model Architecture
=======
##  Model Architecture
>>>>>>> 18cf3c1cab65dbc76e9d882f3dc99b553850d354

### Gender Classification (CNN)
A custom convolutional neural network trained from scratch:
- 3 Conv2D + MaxPooling blocks (32 → 64 → 128 filters)
- Flatten → Dense(128, ReLU) → Dropout(0.5) → Dense(1, Sigmoid)
- Loss: Binary Crossentropy | Optimizer: Adam
- Trained for 10 epochs, batch size 32

### Age Estimation (Transfer Learning)
Age proved harder to predict accurately with a from-scratch CNN, so the final model uses **transfer learning**:
- Base: **MobileNetV2** (pretrained on ImageNet), used as a frozen feature extractor
- Custom head: GlobalAveragePooling2D → Dense(128, ReLU) → Dropout(0.3) → Dense(1, Linear)
- **Phase 1:** trained only the custom head (base frozen) for up to 15 epochs
- **Phase 2:** unfroze the base model and fine-tuned end-to-end with a low learning rate (1e-5) for up to 10 epochs
- Loss: Mean Squared Error | Metric: Mean Absolute Error (MAE)
- Early stopping used to prevent overfitting

This two-phase transfer learning approach improved age prediction MAE from **~11.2 years** (CNN trained from scratch) to **~8.8 years** (transfer learning), a meaningful improvement given the same dataset was used in both cases.

### Emotion Detection (Pretrained)
Emotion is detected using **DeepFace**, an open-source facial analysis library, which uses a pretrained CNN classifier to predict one of seven emotions (angry, disgust, fear, happy, sad, surprise, neutral) along with per-class confidence scores. This was integrated as a pretrained component rather than trained from scratch, since emotion recognition benefits significantly from large-scale pretrained models and was an additional feature requested after initial project submission.

---

<<<<<<< HEAD
## Evaluation Results
=======
##  Evaluation Results
>>>>>>> 18cf3c1cab65dbc76e9d882f3dc99b553850d354

### Gender Classification

| Metric | Score |
|---|---|
| **Test Accuracy** | 78.6% |
| Precision (Male) | 0.76 |
| Recall (Male) | 0.87 |
| Precision (Female) | 0.83 |
| Recall (Female) | 0.69 |

**Confusion Matrix:**
```
              Predicted Male   Predicted Female
Actual Male        2194              322
Actual Female       710             1595
```

![Confusion Matrix Heatmap](screenshots/confusion_matrix_heatmap.png)

The model shows a slight bias toward predicting "Male," reflected in the lower recall for the Female class. This is a known pattern with CNNs trained on datasets with subtle class imbalance and is a good candidate for future improvement (e.g. class weighting, more balanced sampling).

**ROC Curve:**

![ROC Curve](screenshots/roc_curve.png)

### Age Estimation

| Metric | Score |
|---|---|
| **Test MAE (from-scratch CNN)** | ~11.2 years |
| **Test MAE (transfer learning, final model)** | ~8.8 years |

Age estimation is a substantially harder task than binary gender classification. An MAE of ~9 years is a reasonable result for a lightweight model trained on a single dataset without extensive data augmentation — for comparison, even commercial-grade age estimation APIs typically report 5–10+ year error margins. In the deployed app, age predictions are shown as a **range (± margin)** rather than a single fixed number, to honestly reflect this uncertainty.

---

## Cartoon / Non-Human Detection

Before running any prediction, the app checks whether the uploaded image contains a real human face using **OpenCV's Haar Cascade face detector**. If no real face is detected (e.g., a cartoon character like Mickey Mouse), the app does not attempt to guess age/gender — instead, the LLM generates a report explicitly explaining that the image appears to be a cartoon/illustration and that the model only works on real human faces.

| Real Human Face | Cartoon Rejected |
|---|---|
| ![Human Demo](screenshots/app_demo_human.png) | ![Cartoon Demo](screenshots/app_demo_cartoon.png) |

---

<<<<<<< HEAD
## Emotion Detection
=======
## LLM-Generated Reports & Q&A
>>>>>>> 18cf3c1cab65dbc76e9d882f3dc99b553850d354

In addition to age and gender, the app detects the dominant emotion expressed in the uploaded face (e.g. happy, sad, neutral, angry) using DeepFace, and includes this in the generated report alongside the demographic estimates.

![App Demo with Emotion](screenshots/app_demo_human2.png)

---

<<<<<<< HEAD
##  LLM-Generated Reports & Q&A

Once a face is analyzed, the predictions (gender, confidence, age range, emotion) are passed to an LLM (**Llama 3.1 8B via Groq's API**) which generates a natural-language demographic report. Users can also ask follow-up questions about the analysis (e.g. "How confident is this prediction?") through a built-in chat interface.

![App Demo Chat](screenshots/app_demo_chat.png)

---

##  How to Run Locally
=======
## How to Run Locally
>>>>>>> 18cf3c1cab65dbc76e9d882f3dc99b553850d354

### 1. Clone the repo
```bash
git clone https://github.com/meghasc2005/facial-age-gender-analyzer.git
cd facial-age-gender-analyzer
```

### 2. Set up the environment
```bash
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Add your API key
Create a `.env` file in the project root:
```
GROQ_API_KEY=your_groq_api_key_here
```
(Get a free key at [console.groq.com/keys](https://console.groq.com/keys))

### 4. Download the dataset (optional — only needed to retrain)
Download [UTKFace](https://susanqq.github.io/UTKFace/) and place the `part1`, `part2`, `part3` folders inside a `data/UTKFace Dataset/` directory.

### 5. Run the app
```bash
cd app
python app.py
```
Open the local URL shown in the terminal (typically `http://127.0.0.1:7860`).

---

##  Project Structure

```
facial-age-gender-analyzer/
├── app/
│   └── app.py                  # Gradio web app (main entry point)
├── src/
│   ├── data_preprocessing.py   # Parses UTKFace, builds dataset
│   ├── model.py                # CNN architectures (gender + age)
│   ├── train.py                # Trains gender classifier
│   ├── train_age_transfer.py   # Trains age model (transfer learning)
│   ├── evaluate.py             # Confusion matrix, ROC, classification report
│   ├── cartoon_detector.py     # Real face vs cartoon detection
│   ├── emotion_detector.py     # Emotion detection via DeepFace
│   └── llm_report.py           # LLM report generation + Q&A
├── notebooks/
│   └── eda.ipynb               # Exploratory data analysis
├── models/                     # Saved trained models (.h5)
├── outputs/                    # Generated charts, metrics, test data
├── screenshots/                # Images used in this README
├── requirements.txt
└── README.md
```

---

<<<<<<< HEAD
## Limitations & Future Work
=======
##  Limitations & Future Work
>>>>>>> 18cf3c1cab65dbc76e9d882f3dc99b553850d354

- **Age accuracy:** ~8.8 years MAE is workable but not precise; larger/more diverse training data or a more advanced pretrained face-embedding model (e.g. FaceNet, ArcFace) could improve this further.
- **Gender bias:** slightly lower recall on the Female class — could be improved with class-weighted loss or more balanced sampling.
- **Distribution shift:** the model is trained entirely on UTKFace-style photos; casual selfies (different lighting, angles, backgrounds) show somewhat higher error than the held-out UTKFace test set, since they differ from the training distribution.
- **Single dataset constraint:** as required by the project scope, only UTKFace was used for training the age/gender models — no external face datasets were incorporated for those components.

---

<<<<<<< HEAD
## Built For
=======
##  Built For
>>>>>>> 18cf3c1cab65dbc76e9d882f3dc99b553850d354

Samsung Innovation Campus — Capstone Project
**Topic:** Facial Age & Gender Analyzer (CNN: Face Classification | NLP/GenAI: Demographic Report Generation)