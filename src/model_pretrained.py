"""
model_pretrained.py

CNN-LSTM architecture using a frozen, pretrained MobileNetV2 backbone.
"""

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2


def build_pretrained_cnn_lstm(input_shape=(20, 224, 224, 3), num_classes=5):
    num_frames, h, w, c = input_shape

    base_cnn = MobileNetV2(
        input_shape=(h, w, c),
        include_top=False,
        weights="imagenet",
        pooling="avg"
    )

    base_cnn.trainable = False

    model = models.Sequential(name="Pretrained_CNN_LSTM_ActionRecognition")
    model.add(layers.Input(shape=input_shape))
    model.add(layers.TimeDistributed(base_cnn))
    model.add(layers.LSTM(64))
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))

    return model


if __name__ == "__main__":
    model = build_pretrained_cnn_lstm(input_shape=(20, 224, 224, 3), num_classes=5)
    model.summary()