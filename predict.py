import numpy as np
import librosa
from tensorflow.keras.models import load_model

model = load_model("emotion_model.h5")

classes = np.load(
    "classes.npy",
    allow_pickle=True
)

audio_file = input("Enter audio file path: ")

signal, sr = librosa.load(
    audio_file,
    sr=22050
)

mfcc = librosa.feature.mfcc(
    y=signal,
    sr=sr,
    n_mfcc=40
)

mfcc = np.mean(mfcc.T, axis=0)

mfcc = mfcc.reshape(1,40,1)

prediction = model.predict(mfcc)

emotion = classes[np.argmax(prediction)]

print("\nPredicted Emotion:", emotion)