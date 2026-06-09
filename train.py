import os
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder

dataset_path = "dataset"

X = []
y = []

emotion_dict = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

for root, dirs, files in os.walk(dataset_path):
    for file in files:
        if file.endswith(".wav"):

            file_path = os.path.join(root, file)

            emotion_code = file.split("-")[2]
            emotion = emotion_dict[emotion_code]

            signal, sr = librosa.load(file_path, sr=22050)

            mfcc = librosa.feature.mfcc(
                y=signal,
                sr=sr,
                n_mfcc=40
            )

            mfcc = np.mean(mfcc.T, axis=0)

            X.append(mfcc)
            y.append(emotion)

X = np.array(X)
y = np.array(y)

encoder = LabelEncoder()
y = encoder.fit_transform(y)
y = to_categorical(y)

X = X.reshape(X.shape[0], X.shape[1], 1)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = Sequential()

model.add(
    Conv1D(
        64,
        kernel_size=3,
        activation='relu',
        input_shape=(40,1)
    )
)

model.add(MaxPooling1D(pool_size=2))

model.add(Conv1D(128, 3, activation='relu'))

model.add(MaxPooling1D(pool_size=2))

model.add(Flatten())

model.add(Dense(128, activation='relu'))

model.add(Dropout(0.3))

model.add(Dense(y.shape[1], activation='softmax'))

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test)
)

loss, accuracy = model.evaluate(X_test, y_test)

print("Accuracy:", accuracy)

model.save("emotion_model.h5")

np.save("classes.npy", encoder.classes_)

print("Model Saved Successfully")