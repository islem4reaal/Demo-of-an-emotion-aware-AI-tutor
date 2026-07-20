import json
import ollama


with open("emotion_result.json", "r") as file:
    emotion_data = json.load(file)

emotion = emotion_data["state"]


def build_prompt(emotion, student_question):

    if emotion == "frustration":
        return f"""
The student seems frustrated.

Explain the answer calmly and simply.
Break the explanation into small steps.
Use reassuring language.

Question:
{student_question}
"""

    elif emotion == "confusion":
        return f"""
The student seems confused.

Give a clearer explanation with an easy example.

Question:
{student_question}
"""

    elif emotion == "boredom":
        return f"""
The student seems bored.

Make the explanation more challenging and engaging.

Question:
{student_question}
"""

    else:
        return f"""
The student is engaged.

Give a normal educational explanation.

Question:
{student_question}
"""


student_question = input("Enter student question: ")

prompt = build_prompt(emotion, student_question)


response = ollama.chat(
    model="mistral",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

print("\n=== TUTOR RESPONSE ===\n")
print(response["message"]["content"])