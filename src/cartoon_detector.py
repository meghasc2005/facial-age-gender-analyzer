import cv2
import os
XML_PATH = os.path.join(os.path.dirname(__file__), 'haarcascade_frontalface_default.xml')
face_cascade = cv2.CascadeClassifier(XML_PATH)
def is_real_human_face(image_path):
    """
    Returns (is_human, confidence)
    Uses OpenCV Haar Cascade trained on real human faces.
    Cartoons/illustrations typically fail this detector since their
    proportions differ from real face geometry.
    """
    img = cv2.imread(image_path)
    if img is None:
        return False, 0.0

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=6, minSize=(60, 60)
    )

    if len(faces) > 0:
        # Haar cascade doesn't give a confidence score directly,
        # so we use "found = high confidence" as a simple proxy
        return True, 0.90
    else:
        return False, 0.0

if __name__ == "__main__":
    for path in ["../data/sample_human.jpg", "../data/sample_cartoon.jpg"]:
        is_human, conf = is_real_human_face(path)
        print(f"{path} -> Is human face: {is_human}, confidence: {conf:.2f}")