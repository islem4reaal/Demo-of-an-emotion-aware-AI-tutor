import cv2
from deepface import DeepFace
from collections import Counter
import shared

#video_path = r"C:\Users\islem\Downloads\FUSION\drake.MP4"

def map_emotion(deepface_emotion):
    mapping = {
        "angry": "frustration",
        "disgust": "frustration",
        "fear": "confusion",
        "surprise": "confusion",
        "happy": "engagement",
        "sad": "boredom",
        "neutral": "engagement"
    }

    return mapping.get(deepface_emotion, "engagement")


def run_facial():
    cap = cv2.VideoCapture(0)

    frame_count = 0

    emotion_history = []

    print("Facial detection started.")

    while not shared.stop_flag:
        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        if frame_count % 10 != 0:
            continue

        try:
            result = DeepFace.analyze(
                frame,
                actions=['emotion'],
                enforce_detection=False,
                silent=True
            )

            emotion = result[0]["dominant_emotion"]
            emotion_history.append(emotion)

            print("Facial:", emotion)

        except:
            pass

        cv2.imshow("Facial Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            shared.stop_flag = True
            break

    cap.release()
    cv2.destroyAllWindows()

    if emotion_history:
        most_common = Counter(emotion_history).most_common(1)[0][0]
    else:
        most_common = "neutral"

    final_result = {
        "state": map_emotion(most_common),
        "confidence": 0.8,
        "source": "facial"
    }

    print("Facial Result:", final_result)
    shared.facial_result = final_result