"""
model.py

Defines the CNN-LSTM architecture for action recognition.

Input:  (NUM_FRAMES, 64, 64, 3)  -- one video as a sequence of frames
Output: (num_classes,)            -- softmax probability distribution
"""

from tensorflow.keras import layers, models


def build_cnn_lstm(input_shape=(20, 64, 64, 3), num_classes=5):
    model = models.Sequential(name="CNN_LSTM_ActionRecognition")

    # ---- CNN feature extractor, applied per-frame via TimeDistributed ----
    model.add(layers.TimeDistributed(
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        input_shape=input_shape
    ))
    model.add(layers.TimeDistributed(layers.MaxPooling2D((2, 2))))

    model.add(layers.TimeDistributed(
        layers.Conv2D(64, (3, 3), activation="relu", padding="same")
    ))
    model.add(layers.TimeDistributed(layers.MaxPooling2D((2, 2))))

    model.add(layers.TimeDistributed(
        layers.Conv2D(128, (3, 3), activation="relu", padding="same")
    ))
    model.add(layers.TimeDistributed(layers.MaxPooling2D((2, 2))))

    # Flatten each frame's feature map into a 1D vector per time step
    model.add(layers.TimeDistributed(layers.Flatten()))

    # ---- Temporal modeling ----
    model.add(layers.LSTM(64))

    # ---- Classification head ----
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))

    return model


if __name__ == "__main__":
    model = build_cnn_lstm(input_shape=(20, 64, 64, 3), num_classes=5)
    model.summary()