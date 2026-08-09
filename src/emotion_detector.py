from deepface import DeepFace

def detect_emotion(image_path):
    try:
        result = DeepFace.analyze(img_path=image_path, actions=['emotion'], enforce_detection=False)
        if isinstance(result, list):
            result = result[0]
        dominant_emotion = result['dominant_emotion']
        emotion_scores = result['emotion']
        return dominant_emotion, emotion_scores
    except Exception as e:
        print(f"Emotion detection failed: {e}")
        return None, None

if __name__ == "__main__":
    emotion, scores = detect_emotion("../data/sample_human.jpg")
    print("Dominant emotion:", emotion)
    print("Scores:", scores)