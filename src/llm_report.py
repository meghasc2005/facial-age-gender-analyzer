import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv(dotenv_path="../.env")
api_key = os.getenv("GROQ_API_KEY")
print("API key loaded:", bool(api_key))

client = Groq(api_key=api_key)
def generate_report(is_human, gender=None, gender_confidence=None, age_estimate=None, age_margin=None, emotion=None):
    if not is_human:
        prompt = """
        The uploaded image was analyzed and no real human face was detected.
        This suggests the image may be a cartoon character, illustration, or
        non-human subject. Write a brief, friendly 2-3 sentence report explaining
        that gender and age cannot be reliably determined because the model
        is trained only on real human faces, and that this appears to be a
        cartoon or illustrated character rather than a real person.
        """
    else:
        gender_label = "Male" if gender == 0 else "Female"
        age_range_text = ""
        if age_estimate and age_margin:
            age_range_text = f"Estimated age: {age_estimate} years (typical margin of error: ±{age_margin} years, so likely range {age_estimate - age_margin}-{age_estimate + age_margin})"

        emotion_text = f"Detected emotion: {emotion}" if emotion else ""

        prompt = f"""
        A facial analysis model detected a real human face in the uploaded image.
        Predicted gender: {gender_label} (confidence: {gender_confidence:.1%})
        {age_range_text}
        {emotion_text}

        Write a short, professional 3-4 sentence demographic report summarizing
        these findings for a general audience. Clearly state the age as a range
        (not a single fixed number) to reflect real-world model uncertainty.
        Mention the gender confidence level, the detected emotion, and note that
        predictions are AI-based estimates, not certainties.
        """

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

def answer_question(context, question):
    prompt = f"""
    Context from facial analysis: {context}

    User question: {question}

    Answer clearly and concisely based on the context above.
    """
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    print("Testing cartoon case...")
    report = generate_report(is_human=False)
    print("Cartoon case report:\n", report)

    print("\nTesting human case...")
    report2 = generate_report(is_human=True, gender=1, gender_confidence=0.87, age_estimate=25)
    print("\nHuman case report:\n", report2)