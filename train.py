"""
Train a crop-leaf image classifier from a Parquet dataset.

Expected data:
- One image column containing image bytes, a local image path, or a Hugging Face
  image dictionary such as {'bytes': ..., 'path': ...}
- One label column containing disease/healthy class names or integer class IDs.

Example:
python train.py --image-col image --label-col label
"""
import argparse, io, json, os
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42

def parse_image(value):
    if isinstance(value, dict):
        raw = value.get("bytes")
        path = value.get("path")
        if raw is not None:
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        elif path and os.path.exists(path):
            img = Image.open(path).convert("RGB")
        else:
            raise ValueError("Image dictionary has neither readable bytes nor path.")
    elif isinstance(value, (bytes, bytearray, memoryview)):
        img = Image.open(io.BytesIO(bytes(value))).convert("RGB")
    elif isinstance(value, str) and os.path.exists(value):
        img = Image.open(value).convert("RGB")
    elif isinstance(value, Image.Image):
        img = value.convert("RGB")
    else:
        raise ValueError(f"Unsupported image value type: {type(value)}")
    img = img.resize(IMG_SIZE)
    return np.asarray(img, dtype=np.float32)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train-00000-of-00001.parquet")
    parser.add_argument("--image-col", required=True)
    parser.add_argument("--label-col", required=True)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    df = pd.read_parquet(args.data)
    if args.image_col not in df or args.label_col not in df:
        raise SystemExit(f"Columns not found. Available columns: {list(df.columns)}")

    df = df[[args.image_col, args.label_col]].dropna().reset_index(drop=True)
    images, labels, errors = [], [], 0
    for _, row in df.iterrows():
        try:
            images.append(parse_image(row[args.image_col]))
            labels.append(str(row[args.label_col]))
        except Exception as exc:
            errors += 1
            if errors <= 5:
                print("Skipping unreadable image:", exc)

    if len(images) < 10:
        raise SystemExit(f"Only {len(images)} readable images found. Check the image column and dataset.")
    X = np.stack(images) / 255.0
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    if len(encoder.classes_) < 2:
        raise SystemExit("At least two different label classes are required.")

    counts = np.bincount(y)
    if counts.min() < 2:
        raise SystemExit("Each class needs at least two images for a stratified train/test split.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.1),
    ])
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x * 255.0)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(len(encoder.classes_), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    os.makedirs("models", exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor="val_loss"),
        tf.keras.callbacks.ModelCheckpoint("models/crop_disease_model.keras", save_best_only=True),
    ]
    model.fit(
        X_train, y_train, validation_split=0.15, epochs=args.epochs,
        batch_size=BATCH_SIZE, callbacks=callbacks
    )
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    predictions = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print(f"\nTest accuracy: {accuracy:.4f}")
    print("\nClassification report:\n", classification_report(
        y_test, predictions, target_names=encoder.classes_, zero_division=0
    ))
    print("Confusion matrix:\n", confusion_matrix(y_test, predictions))
    with open("models/class_names.json", "w") as f:
        json.dump(encoder.classes_.tolist(), f, indent=2)
    with open("models/evaluation.json", "w") as f:
        json.dump({"test_accuracy": float(accuracy), "test_loss": float(loss),
                   "readable_images": len(images), "skipped_images": errors}, f, indent=2)
    print("\nSaved model and class names in the models/ folder.")

if __name__ == "__main__":
    main()
