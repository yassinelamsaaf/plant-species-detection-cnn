import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

from sklearn.metrics import classification_report, confusion_matrix


# Configuration
IMG_SIZE = 160
BATCH_SIZE = 32

FAST_LAB_MODE = True

BASE_EPOCHS = 5
HEAD_EPOCHS = 4
FINETUNE_EPOCHS = 3

# 1. Load train / validation / test splits

if FAST_LAB_MODE:
    splits = [
        "train[:40%]",
        "train[40%:55%]",
        "train[55%:70%]"
    ]
else:
    splits = [
        "train[:65%]",
        "train[65%:82.5%]",
        "train[82.5%:]"
    ]


(ds_train, ds_val, ds_test), ds_info = tfds.load(
    "tf_flowers",
    split=splits,
    with_info=True,
    as_supervised=True
)

class_names = ds_info.features["label"].names
num_classes = len(class_names)

print("Species:", class_names)
print("Number of species:", num_classes)

# TODO 1: Print class counts

class_counts = np.zeros(num_classes, dtype=int)

for image, label in ds_train:
    class_counts[int(label.numpy())] += 1

print("\nTraining class distribution:")

for i, name in enumerate(class_names):
    print(f"{name}: {class_counts[i]}")


#we resize the images to a fixed size and cast them to float32 for training 
# ( CNNs generally expect a consistent input shape. We cannot efficiently batch images with different dimensions.)
def prep_base(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    return tf.cast(image, tf.float32), label

#Augmentation generates variations of existing images without requiring additional photographs.
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.15),
    tf.keras.layers.RandomZoom(0.15)
], name="augmentation")

def prep_train(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32)

    image = data_augmentation(image, training=True)

    return image, label

def prep_train(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32)

    image = data_augmentation(image, training=True)

    return image, label

#Create the TensorFlow datasets
train_ds = (
    ds_train
    .map(prep_train, num_parallel_calls=tf.data.AUTOTUNE)
    .shuffle(500)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

val_ds = (
    ds_val
    .map(prep_base, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

test_ds = (
    ds_test
    .map(prep_base, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)


#TODO 4 — Build the Baseline CNN
def build_baseline_cnn(input_shape, n_classes):

    inputs = tf.keras.Input(shape=input_shape)

    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)

    # Block 1
    x = tf.keras.layers.Conv2D(
        32, kernel_size=3, activation="relu"
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    # Block 2
    x = tf.keras.layers.Conv2D(
        64, kernel_size=3, activation="relu"
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    # Block 3
    x = tf.keras.layers.Conv2D(
        128, kernel_size=3, activation="relu"
    )(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dropout(0.3)(x)

    outputs = tf.keras.layers.Dense(
        n_classes, activation="softmax"
    )(x)

    return tf.keras.Model(
        inputs,
        outputs,
        name="baseline_cnn"
    )


# -------------------  Build the MobileNetV2 model ---------------------------------
def build_mobilenet_model(input_shape, n_classes):

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape)

    x = tf.keras.layers.Rescaling(
        1.0 / 127.5,
        offset=-1.0
    )(inputs)

    x = base_model(x, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dropout(0.25)(x)

    outputs = tf.keras.layers.Dense(
        n_classes,
        activation="softmax"
    )(x)

    model = tf.keras.Model(
        inputs,
        outputs,
        name="mobilenet_v2"
    )

    return model, base_model


# Evaluate the model on the test dataset TODO 5 — Evaluation
def evaluate_on_test(model, dataset, labels):

    y_true = []
    y_pred = []

    for x_batch, y_batch in dataset:

        probs = model.predict(x_batch, verbose=0)

        y_true.extend(y_batch.numpy().tolist())

        y_pred.extend(
            np.argmax(probs, axis=1).tolist()
        )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=labels,
            digits=3
        )
    )

    acc = float(
        np.mean(np.array(y_true) == np.array(y_pred))
    )

    return acc

#Train and compare both models



#--------------Add the complete training execution-----------------
# Train Baseline CNN

t0 = time.time()

baseline_model = build_baseline_cnn(
    (IMG_SIZE, IMG_SIZE, 3),
    num_classes
)

baseline_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

baseline_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=BASE_EPOCHS,
    verbose=1
)

baseline_time = time.time() - t0

print(f"\n--- Baseline CNN ({baseline_time:.1f}s) ---")

baseline_test_acc = evaluate_on_test(
    baseline_model,
    test_ds,
    class_names
)

print(f"Baseline test accuracy: {baseline_test_acc:.4f}")


# Train MobileNetV2

t1 = time.time()

mobilenet_model, base_model = build_mobilenet_model(
    (IMG_SIZE, IMG_SIZE, 3),
    num_classes
)

mobilenet_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Stage 1: Train classification head
mobilenet_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=HEAD_EPOCHS,
    verbose=1
)

# Stage 2: Fine-tuning
base_model.trainable = True

for layer in base_model.layers[:-25]:
    layer.trainable = False

mobilenet_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

mobilenet_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=FINETUNE_EPOCHS,
    verbose=1
)

mobilenet_time = time.time() - t1

print(f"\n--- MobileNetV2 ({mobilenet_time:.1f}s) ---")

mobilenet_test_acc = evaluate_on_test(
    mobilenet_model,
    test_ds,
    class_names
)

print(f"MobileNetV2 test accuracy: {mobilenet_test_acc:.4f}")


# Save the best model

best_model = (
    mobilenet_model
    if mobilenet_test_acc >= baseline_test_acc
    else baseline_model
)

best_model.save("best_plant_species_model.keras")

with open("species_labels.json", "w", encoding="utf-8") as f:
    json.dump(class_names, f, indent=2)

print(
    f"Saved best model ({best_model.name}) "
    "-> best_plant_species_model.keras"
)

