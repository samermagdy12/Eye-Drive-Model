"""
Pupil Dataset Image Classifier
================================
MobileNetV2 two-phase fine-tuning pipeline with color-only data augmentation.
Classes: center, left, right, stop, up

Phase 1 : Train head only  (backbone fully frozen)   — LR = 1e-3
Phase 2 : Unfreeze last backbone layers, fine-tune   — LR = 1e-5
"""

import os
import shutil
import random
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import (
    ImageDataGenerator, load_img, img_to_array, array_to_img, save_img
)
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATASET_DIR     = "pupil_dataset"           # root dataset folder
BALANCED_DIR    = "pupil_dataset_balanced"  # augmented / balanced copy
TARGET_COUNT    = 1000                      # minimum images per class
IMG_SIZE        = (224, 224)               # must match MobileNetV2 training size
BATCH_SIZE      = 32
CLASSES         = ["center", "left", "right", "stop", "up"]
SEED            = 42

# Two-phase training config
HEAD_EPOCHS     = 10        # Phase 1: head-only
FINETUNE_EPOCHS = 30        # Phase 2: backbone fine-tune (+ early stopping)
HEAD_LR         = 1e-3      # Phase 1 learning rate
FINETUNE_LR     = 1e-5      # Phase 2 learning rate — must be much lower
UNFREEZE_FROM   = "block_14_expand"   # unfreeze this layer and everything after it
DROPOUT_RATE    = 0.4

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ─────────────────────────────────────────────
# STEP 1 — COLOR-ONLY DATA AUGMENTATION
# ─────────────────────────────────────────────

def color_augment(image_array: np.ndarray) -> np.ndarray:
    """
    Apply random color-only augmentations to a uint8 numpy image array.
    Adjustments: brightness, contrast, saturation, hue.
    No geometric transforms are applied.
    """
    img = tf.cast(image_array, tf.float32) / 255.0
    img = tf.image.random_brightness(img, max_delta=0.3)
    img = tf.image.random_contrast(img, lower=0.7, upper=1.3)
    img = tf.image.random_saturation(img, lower=0.7, upper=1.3)
    img = tf.image.random_hue(img, max_delta=0.1)
    img = tf.clip_by_value(img, 0.0, 1.0)
    img = (img.numpy() * 255).astype(np.uint8)
    return img


def balance_dataset(src_dir: str, dst_dir: str, target: int = TARGET_COUNT):
    """
    Copy src_dir to dst_dir. For any class with fewer than `target` images,
    generate augmented copies (color-only) until the count reaches `target`.
    Classes already at/above `target` are copied as-is.
    """
    print("\n" + "=" * 55)
    print("STEP 1 — Balancing dataset with color augmentation")
    print("=" * 55)

    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)

    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for cls in CLASSES:
        src_cls = os.path.join(src_dir, cls)
        dst_cls = os.path.join(dst_dir, cls)
        os.makedirs(dst_cls, exist_ok=True)

        all_files = [
            f for f in os.listdir(src_cls)
            if os.path.splitext(f)[1].lower() in valid_ext
        ]
        n_original = len(all_files)
        print(f"\n  [{cls}] Original count: {n_original}")

        # Copy originals
        for f in all_files:
            shutil.copy(os.path.join(src_cls, f), os.path.join(dst_cls, f))

        # Augment if needed
        if n_original < target:
            needed      = target - n_original
            aug_idx     = 0
            source_pool = all_files.copy()

            while aug_idx < needed:
                fname = random.choice(source_pool)
                fpath = os.path.join(src_cls, fname)

                img  = load_img(fpath, target_size=IMG_SIZE)
                arr  = img_to_array(img).astype(np.uint8)
                aug  = color_augment(arr)
                out  = array_to_img(aug)

                out_name = f"aug_{aug_idx:05d}.jpg"
                save_img(os.path.join(dst_cls, out_name), out)
                aug_idx += 1

            print(f"  [{cls}] Augmented count: {n_original + aug_idx}  "
                  f"(+{aug_idx} synthetic images)")
        else:
            print(f"  [{cls}] No augmentation needed.")

    print("\n  Dataset balancing complete.")
    print(f"  Balanced dataset saved to: '{dst_dir}'\n")


# ─────────────────────────────────────────────
# STEP 2 — DATA LOADERS
# ─────────────────────────────────────────────

def build_data_generators(balanced_dir: str):
    """
    Create train / validation ImageDataGenerators.
    Only rescaling is applied here — augmentation was done offline in Step 1.
    """
    datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2
    )

    train_gen = datagen.flow_from_directory(
        balanced_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=CLASSES,
        subset="training",
        seed=SEED,
        shuffle=True,
    )

    val_gen = datagen.flow_from_directory(
        balanced_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=CLASSES,
        subset="validation",
        seed=SEED,
        shuffle=False,
    )

    return train_gen, val_gen


# ─────────────────────────────────────────────
# STEP 3 — MODEL
# ─────────────────────────────────────────────

def print_layer_status(backbone: keras.Model):
    """Print trainable / frozen status for each backbone layer."""
    print(f"\n  {'Layer':<45} {'Trainable'}")
    print("  " + "-" * 55)
    for layer in backbone.layers:
        print(f"  {layer.name:<45} {str(layer.trainable)}")
    trainable_count = sum(1 for l in backbone.layers if l.trainable)
    print(f"\n  Trainable backbone layers: {trainable_count} / {len(backbone.layers)}\n")


def build_model(num_classes: int = 5, dropout_rate: float = DROPOUT_RATE):
    """
    Build MobileNetV2 + custom head. Backbone starts fully frozen (Phase 1).

    Head architecture:
        GlobalAveragePooling2D
        Dense(256, relu)
        BatchNormalization
        Dropout(dropout_rate)
        Dense(num_classes, softmax)

    Returns (model, backbone) so the backbone can be partially
    unfrozen for Phase 2 without rebuilding the graph.
    """
    # ── Backbone ──────────────────────────────────────────────────────────
    backbone = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    backbone.trainable = False          # Phase 1: freeze ALL backbone layers

    # ── Head ──────────────────────────────────────────────────────────────
    inputs  = keras.Input(shape=(*IMG_SIZE, 3), name="input_image")
    x       = backbone(inputs, training=False)  # keep BN in inference mode during Phase 1
    x       = layers.GlobalAveragePooling2D(name="gap")(x)
    x       = layers.Dense(256, activation="relu", name="dense_256")(x)
    x       = layers.BatchNormalization(name="bn_head")(x)
    x       = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs, outputs, name="MobileNetV2_PupilClassifier")

    # Phase 1 compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=HEAD_LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model, backbone


def unfreeze_backbone(backbone: keras.Model, from_layer: str = UNFREEZE_FROM):
    """
    Freeze every backbone layer that comes BEFORE `from_layer`,
    and unfreeze `from_layer` and everything after it.

    MobileNetV2 cut-point reference:
        block_13_expand  → unfreeze ~50 % of backbone  (conservative)
        block_14_expand  → unfreeze ~40 %              (recommended ✓)
        block_15_expand  → unfreeze ~20 %              (aggressive)
        block_16_project → unfreeze ~5  %              (minimal)
    """
    backbone.trainable = True           # start with everything unfrozen …

    freeze = True
    for layer in backbone.layers:
        if layer.name == from_layer:
            freeze = False              # stop freezing from here onward
        layer.trainable = not freeze

    print(f"\n  Unfreezing backbone from layer: '{from_layer}'")
    print_layer_status(backbone)


# ─────────────────────────────────────────────
# STEP 4 — CALLBACKS
# ─────────────────────────────────────────────

def get_callbacks():
    early_stop = EarlyStopping(
        monitor="val_accuracy",
        patience=6,
        restore_best_weights=True,
        verbose=1
    )
    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )
    return [early_stop, reduce_lr]


# ─────────────────────────────────────────────
# STEP 5 — PLOT HELPER
# ─────────────────────────────────────────────

def plot_history(h1, h2):
    """
    Merge Phase 1 and Phase 2 histories and plot accuracy / loss curves.
    A vertical dashed line marks where fine-tuning began.
    """
    acc      = h1.history["accuracy"]     + h2.history["accuracy"]
    val_acc  = h1.history["val_accuracy"] + h2.history["val_accuracy"]
    loss     = h1.history["loss"]         + h2.history["loss"]
    val_loss = h1.history["val_loss"]     + h2.history["val_loss"]
    phase1_len = len(h1.history["accuracy"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, train_vals, val_vals, title, ylabel in [
        (axes[0], acc,  val_acc,  "Model Accuracy", "Accuracy"),
        (axes[1], loss, val_loss, "Model Loss",     "Loss"),
    ]:
        ax.plot(train_vals, label="Train",      linewidth=2)
        ax.plot(val_vals,   label="Validation", linewidth=2)
        ax.axvline(x=phase1_len - 1, color="gray", linestyle="--",
                   linewidth=1.5, label="Fine-tune start")
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    plt.show()
    print("  Training curves saved to 'training_curves.png'")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():

    # ── 1. Balance dataset ────────────────────────────────────────────────
    balance_dataset(DATASET_DIR, BALANCED_DIR, target=TARGET_COUNT)

    # ── 2. Data generators ───────────────────────────────────────────────
    print("=" * 55)
    print("STEP 2 — Building data generators")
    print("=" * 55)
    train_gen, val_gen = build_data_generators(BALANCED_DIR)
    print(f"  Training samples  : {train_gen.samples}")
    print(f"  Validation samples: {val_gen.samples}")
    print(f"  Class indices     : {train_gen.class_indices}\n")

    # ── 3. Build model ───────────────────────────────────────────────────
    print("=" * 55)
    print("STEP 3 — Building model")
    print("=" * 55)
    model, backbone = build_model(num_classes=len(CLASSES))
    model.summary()

    # ── 4a. Phase 1 — Train head only ────────────────────────────────────
    print("\n" + "=" * 55)
    print("STEP 4a — PHASE 1: Training head (backbone frozen)")
    print(f"          LR = {HEAD_LR}  |  Max epochs = {HEAD_EPOCHS}")
    print("=" * 55)

    history_phase1 = model.fit(
        train_gen,
        epochs=HEAD_EPOCHS,
        validation_data=val_gen,
        callbacks=get_callbacks(),
        verbose=1,
    )

    # ── 4b. Phase 2 — Unfreeze & fine-tune ───────────────────────────────
    print("\n" + "=" * 55)
    print("STEP 4b — PHASE 2: Fine-tuning last backbone layers")
    print(f"          LR = {FINETUNE_LR}  |  Max epochs = {FINETUNE_EPOCHS}")
    print("=" * 55)

    unfreeze_backbone(backbone, from_layer=UNFREEZE_FROM)

    # Recompile at a much lower LR — essential to avoid destroying pretrained weights
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=FINETUNE_LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    history_phase2 = model.fit(
        train_gen,
        epochs=FINETUNE_EPOCHS,
        validation_data=val_gen,
        callbacks=get_callbacks(),
        verbose=1,
    )

    # ── 5. Evaluate ───────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("STEP 5 — Final Evaluation")
    print("=" * 55)
    val_loss, val_acc = model.evaluate(val_gen, verbose=0)
    print(f"  Final Validation Loss    : {val_loss:.4f}")
    print(f"  Final Validation Accuracy: {val_acc * 100:.2f}%")

    # ── 6. Save model ─────────────────────────────────────────────────────
    model.save("pupil_classifier.keras")
    print("\n  Model saved to 'pupil_classifier.keras'")

    # ── 7. Plot combined history ──────────────────────────────────────────
    plot_history(history_phase1, history_phase2)


if __name__ == "__main__":
    main()
