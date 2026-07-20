from pynput import keyboard
import time
import shared

char_count = 0
keystrokes = []
backspace_count = 0
start_time = None
typed_text = ""


def on_press(key):
    global char_count, start_time, keystrokes, backspace_count, typed_text

    current_time = time.time()

    if start_time is None:
        start_time = current_time

    try:
        if key == keyboard.Key.backspace:
            backspace_count += 1

        if key.char is not None:
            char_count += 1
            keystrokes.append(current_time)
            typed_text += key.char

    except:
        pass


def on_release(key):
    if key == keyboard.Key.enter:
        shared.stop_flag = True
        return False


def backspace_ratio(backspace_count, char_count):
    return backspace_count / char_count if char_count > 0 else 0


def pauses_compute(keystrokes):
    pauses = 0

    for i in range(1, len(keystrokes)):
        if keystrokes[i] - keystrokes[i - 1] > 1.2:
            pauses += 1

    return pauses


def wpm_compute(char_count, start_time, end_time):
    duration_sec = end_time - start_time
    duration_min = duration_sec / 60

    return (char_count / 5) / duration_min if duration_min > 0 else 0


def detect_emotion(wpm, pauses, backspace_ratio):
    dominant_emotion = "engagement"
    confidence = 0.5

    if backspace_ratio > 0.25:
        dominant_emotion = "frustration"
        confidence = 0.85

    elif pauses > 5 and wpm < 25:
        dominant_emotion = "confusion"
        confidence = 0.8

    elif wpm > 40 and pauses < 3 and backspace_ratio < 0.1:
        dominant_emotion = "engagement"
        confidence = 0.9

    elif wpm < 20 and pauses < 2:
        dominant_emotion = "boredom"
        confidence = 0.75

    return {
        "state": dominant_emotion,
        "confidence": confidence,
        "source": "behavioral"
    }


def run_behavioral():
    global char_count, keystrokes, backspace_count, start_time

    print("Behavioral detection started. Press ENTER to stop.")

    with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
        listener.join()

    wpm = wpm_compute(char_count, start_time, time.time())
    pauses = pauses_compute(keystrokes)
    ratio = backspace_ratio(backspace_count, char_count)

    result = detect_emotion(wpm, pauses, ratio)

    print("Behavioral Result:", result)
    shared.behavior_result = result
    shared.behavior_result = result
    shared.user_question = typed_text