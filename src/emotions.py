import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import cv2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

ap = argparse.ArgumentParser(description="Train or display facial emotion detection")
ap.add_argument("--mode", choices=["train", "display"], required=True, help="train or display")
mode = ap.parse_args().mode

EMOTION_DICT = {
    0: "Angry",
    1: "Disgusted",
    2: "Fearful",
    3: "Happy",
    4: "Neutral",
    5: "Sad",
    6: "Surprised",
}


def plot_model_history(model_history):
    """Plot accuracy and loss curves from training history."""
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
    """Build a 4-layer CNN for 7-class emotion recognition on 48x48 grayscale faces."""
    model = Sequential(
        [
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
        ]
    )
    return model


model = build_model()

if mode == "train":
    train_dir = "data/train"
    val_dir = "data/test"
    num_train = 28709
    num_val = 7178
    batch_size = 64
    num_epoch = 50

    train_datagen = ImageDataGenerator(rescale=1.0 / 255)
    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(48, 48),
        batch_size=batch_size,
        color_mode="grayscale",
        class_mode="categorical",
    )
    validation_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=(48, 48),
        batch_size=batch_size,
        color_mode="grayscale",
        class_mode="categorical",
    )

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

elif mode == "display":
    model.load_weights("model.h5")
    cv2.ocl.setUseOpenCL(False)

    facecasc = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = facecasc.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y - 50), (x + w, y + h + 10), (255, 0, 0), 2)
            roi_gray = gray[y : y + h, x : x + w]
            cropped_img = np.expand_dims(
                np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0
            )
            prediction = model.predict(cropped_img, verbose=0)
            maxindex = int(np.argmax(prediction))
            cv2.putText(
                frame,
                EMOTION_DICT[maxindex],
                (x + 20, y - 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow("Emotion Detection", cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_CUBIC))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
