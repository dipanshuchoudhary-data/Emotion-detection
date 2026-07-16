import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import os


def atoi(s):
    """Convert a digit string to an integer without using int()."""
    n = 0
    for i in s:
        n = n * 10 + ord(i) - ord("0")
    return n


# Create train/test folders for each emotion class
outer_names = ["test", "train"]
inner_names = ["angry", "disgusted", "fearful", "happy", "sad", "surprised", "neutral"]
os.makedirs("data", exist_ok=True)
for outer_name in outer_names:
    os.makedirs(os.path.join("data", outer_name), exist_ok=True)
    for inner_name in inner_names:
        os.makedirs(os.path.join("data", outer_name, inner_name), exist_ok=True)

# Counters for each emotion split
angry = disgusted = fearful = happy = sad = surprised = neutral = 0
angry_test = disgusted_test = fearful_test = happy_test = 0
sad_test = surprised_test = neutral_test = 0

df = pd.read_csv("./fer2013.csv")
mat = np.zeros((48, 48), dtype=np.uint8)
print("Saving images...")

emotion_to_folder = {
    0: "angry",
    1: "disgusted",
    2: "fearful",
    3: "happy",
    4: "sad",
    5: "surprised",
    6: "neutral",
}

counters = {
    "train": {
        "angry": 0,
        "disgusted": 0,
        "fearful": 0,
        "happy": 0,
        "sad": 0,
        "surprised": 0,
        "neutral": 0,
    },
    "test": {
        "angry": 0,
        "disgusted": 0,
        "fearful": 0,
        "happy": 0,
        "sad": 0,
        "surprised": 0,
        "neutral": 0,
    },
}

for i in tqdm(range(len(df))):
    words = df["pixels"][i].split()
    for j in range(2304):
        mat[j // 48][j % 48] = atoi(words[j])

    img = Image.fromarray(mat)
    split = "train" if i < 28709 else "test"
    folder = emotion_to_folder[df["emotion"][i]]
    count = counters[split][folder]
    img.save(os.path.join("data", split, folder, f"im{count}.png"))
    counters[split][folder] += 1

print("Done!")
for split in ("train", "test"):
    print(f"{split}: {counters[split]}")
