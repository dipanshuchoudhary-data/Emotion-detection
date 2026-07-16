# Real-time Facial Emotion Detection

Classify facial emotions into **seven categories** using a convolutional neural network trained on the [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) dataset.

Emotions: angry, disgusted, fearful, happy, neutral, sad, surprised.

## Features

- Haar Cascade face detection from webcam feed
- 4-layer CNN for emotion classification (48x48 grayscale faces)
- Train from scratch or run live inference with a pre-trained model
- Optional CSV-to-image dataset preparation script

## Requirements

- Python 3.8+
- OpenCV, TensorFlow / Keras, NumPy, Matplotlib

```bash
pip install -r requirements.txt
```

## Setup

```bash
git clone https://github.com/dipanshuchoudhary-data/Emotion-detection.git
cd Emotion-detection
```

1. Place the FER-2013 dataset under `src/data` (or convert the CSV with `dataset_prepare.py`).
2. For live demos without retraining, put `model.h5` inside `src/`.

## Usage

### Train

```bash
cd src
python emotions.py --mode train
```

### Live webcam detection

```bash
cd src
python emotions.py --mode display
```

Press `q` to quit the webcam window.

### Prepare dataset from FER CSV (optional)

```bash
cd src
# place fer2013.csv in the src folder first
python dataset_prepare.py
```

## Project structure

```
Emotion-detection/
├── imgs/
│   └── accuracy.png
├── src/
│   ├── data/                          # train/test images (not committed)
│   ├── dataset_prepare.py
│   ├── emotions.py
│   ├── haarcascade_frontalface_default.xml
│   └── model.h5                       # download or train locally
├── LICENSE
├── README.md
└── requirements.txt
```

## Model

A simple 4-layer CNN reaches about **63.2%** test accuracy after 50 epochs on FER-2013.

![Accuracy plot](imgs/accuracy.png)

## Algorithm

1. Detect faces in each webcam frame with Haar Cascades.
2. Crop and resize each face to 48x48 grayscale.
3. Run the CNN to get softmax scores for seven emotion classes.
4. Display the emotion with the highest score on the frame.

## References

- Goodfellow et al., "Challenges in Representation Learning: A report on three machine learning contests." arXiv 2013.

## License

MIT — see [LICENSE](LICENSE).
