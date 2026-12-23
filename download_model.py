"""Downloads the MediaPipe hand model (about 7.5 MB) into models/hand_landmarker.task."""
import os
import urllib.request

URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
       "float16/latest/hand_landmarker.task")
OUT = os.path.join("models", "hand_landmarker.task")

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, OUT)
    print(f"Saved {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")
