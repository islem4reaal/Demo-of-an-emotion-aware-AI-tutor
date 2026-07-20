import threading
import json
import shared
from behave import run_behavioral
from face import run_facial
from fusion_model import predict_final
from ollama import Client

client = Client(host='http://127.0.0.1:11434')


def behavioral_worker():
    run_behavioral()


def facial_worker():
    run_facial()


def main():
    shared.stop_flag = False
    shared.behavior_result = None
    shared.facial_result = None
    shared.user_question = ""

    print("Start typing your question.")
    print("Press ENTER when done.\n")

    t1 = threading.Thread(target=behavioral_worker)
    t2 = threading.Thread(target=facial_worker)

    t1.start()
    t2.start()

    t1.join()
    t2.join()

    final_result = predict_final(
        shared.facial_result,
        shared.behavior_result
    )

    with open("emotion_result.json", "w") as file:
        json.dump(final_result, file, indent=4)

    emotion = final_result["state"]
    question = shared.user_question

    prompt = build_prompt(emotion, question)

    response = client.chat(
        model="mistral",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    print("\n=== FINAL EMOTION ===")
    print(final_result)

    print("\n=== TUTOR RESPONSE ===\n")
    print(response["message"]["content"])


def build_prompt(emotion, student_question):

    if emotion == "frustration":
        return f"""
The student seems frustrated.
Explain simply and calmly.

Question:
{student_question}
"""

    elif emotion == "confusion":
        return f"""
The student seems confused.
Explain more clearly with examples.

Question:
{student_question}
"""

    elif emotion == "boredom":
        return f"""
The student seems bored.
Make explanation more engaging.

Question:
{student_question}
"""

    else:
        return f"""
The student is engaged.
Give normal explanation.

Question:
{student_question}
"""


if __name__ == "__main__":
    main()