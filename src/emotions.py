import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

ap = argparse.ArgumentParser(description="Train facial emotion detection model")
ap.add_argument("--mode", choices=["train"], required=True)
mode = ap.parse_args().mode


def plot_model_history(model_history):
    fig, axs = plt.subplots(1, 2, figsize=(15, 5))
    epochs_acc = range(1, len(model_history.history["accuracy"]) + 1)
    epochs_loss = range(1, len(model_history.history["loss"]) + 1)

    axs[0].plot(epochs_acc, model_history.history["accuracy"], label="train")
    axs[0].plot(epochs_acc, model_history.history["val_accuracy"], label="val")
    axs[0].set_title("Model Accuracy")
    axs[0].set_ylabel("Accuracy")
    axs[0].set_xlabel("Epoch")
    axs[0].legend(loc="best")

    axs[1].plot(epochs_loss, model_history.history["loss"], label="train")
    axs[1].plot(epochs_loss, model_history.history["val_loss"], label="val")
    axs[1].set_title("Model Loss")
    axs[1].set_ylabel("Loss")
    axs[1].set_xlabel("Epoch")
    axs[1].legend(loc="best")

    fig.savefig("plot.png")
    plt.show()


def build_model():
    model = Sequential([
        Conv2D(32, kernel_size=(3, 3), activation="relu", input_shape=(48, 48, 1)),
        Conv2D(64, kernel_size=(3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        Conv2D(128, kernel_size=(3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(128, kernel_size=(3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        Flatten(),
        Dense(1024, activation="relu"),
        Dropout(0.5),
        Dense(7, activation="softmax"),
    ])
    return model


model = build_model()

if mode == "train":
    train_datagen = ImageDataGenerator(rescale=1.0 / 255)
    val_datagen = ImageDataGenerator(rescale=1.0 / 255)
    batch_size = 64
    num_epoch = 50
    num_train = 28709
    num_val = 7178

    train_generator = train_datagen.flow_from_directory(
        "data/train", target_size=(48, 48), batch_size=batch_size,
        color_mode="grayscale", class_mode="categorical")
    validation_generator = val_datagen.flow_from_directory(
        "data/test", target_size=(48, 48), batch_size=batch_size,
        color_mode="grayscale", class_mode="categorical")

    model.compile(
        loss="categorical_crossentropy",
        optimizer=Adam(learning_rate=0.0001, decay=1e-6),
        metrics=["accuracy"],
    )
    model_info = model.fit(
        train_generator,
        steps_per_epoch=num_train // batch_size,
        epochs=num_epoch,
        validation_data=validation_generator,
        validation_steps=num_val // batch_size,
    )
    plot_model_history(model_info)
    model.save_weights("model.h5")
