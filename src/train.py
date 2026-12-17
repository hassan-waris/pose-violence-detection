"""Train and evaluate the behaviour classifier on extracted keypoint sequences.

Data are split three ways (stratified):
  - train:      fits the model
  - validation: used for early stopping, LR schedule and checkpointing
  - test:       held out and used exactly once, after training, for the final numbers

Usage:
    python src/train.py --data data/keypoints --mapping configs/action_to_behaviour.json --out outputs
"""
import argparse
import json
import os
import re

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

SEED = 42


def normalise(name):
    """'RoadAccidents', 'road_accidents' and 'Road Accidents' all become 'roadaccidents'."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def pad_or_truncate(seq, max_len):
    if seq.shape[0] >= max_len:
        return seq[:max_len]
    pad = np.zeros((max_len - seq.shape[0], seq.shape[1]), dtype=seq.dtype)
    return np.vstack([seq, pad])


def load_dataset(data_dir, mapping, max_len):
    """Load every <action>/<clip>.npy file and label it with its behaviour group.

    Returns X (n, max_len, 34), y (n,), the class names actually present, and
    a per-class count.
    """
    lookup = {normalise(action): behaviour for action, behaviour in mapping.items()}
    sequences, behaviours = [], []

    for action in sorted(os.listdir(data_dir)):
        action_dir = os.path.join(data_dir, action)
        if not os.path.isdir(action_dir):
            continue
        behaviour = lookup.get(normalise(action))
        if behaviour is None:
            print(f"WARNING: skipping folder '{action}': not in the mapping file")
            continue
        for name in sorted(os.listdir(action_dir)):
            if not name.endswith(".npy"):
                continue
            seq = np.load(os.path.join(action_dir, name)).astype(np.float32)
            if seq.ndim == 2 and seq.shape[0] > 0:
                sequences.append(pad_or_truncate(seq, max_len))
                behaviours.append(behaviour)

    if not sequences:
        raise SystemExit(f"No .npy sequences found under {data_dir}")

    class_names = sorted(set(behaviours))
    missing = sorted(set(mapping.values()) - set(class_names))
    if missing:
        print(f"WARNING: no data for behaviour group(s) {missing}. "
              "The model cannot predict a class it never sees. In particular, without "
              "'normal' examples it cannot tell you that nothing is wrong.")

    y = np.array([class_names.index(b) for b in behaviours], dtype=np.int32)
    counts = {c: int((y == i).sum()) for i, c in enumerate(class_names)}
    return np.stack(sequences), y, class_names, counts


def split(X, y, val_size=0.15, test_size=0.15):
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_size / (1 - test_size),
        random_state=SEED, stratify=y_trainval)
    return X_train, X_val, X_test, y_train, y_val, y_test


def class_weights(y_train):
    """Balanced class weights keyed by the real class index.

    (Keying by position, e.g. dict(enumerate(weights)), gives classes the wrong
    weights whenever a class index is missing from the training labels.)
    """
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def build_model(input_shape, num_classes):
    from tensorflow.keras import Input, Model
    from tensorflow.keras.layers import (GRU, BatchNormalization, Conv1D, Dense, Dropout,
                                         MaxPooling1D)
    from tensorflow.keras.regularizers import l2

    inputs = Input(shape=input_shape)
    x = Conv1D(64, 3, activation="relu", padding="same", kernel_regularizer=l2(1e-4))(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.25)(x)

    x = GRU(64, return_sequences=True, recurrent_dropout=0.1)(x)
    x = Dropout(0.3)(x)
    x = BatchNormalization()(x)
    x = GRU(32, recurrent_dropout=0.1)(x)
    x = Dropout(0.4)(x)
    x = BatchNormalization()(x)

    x = Dense(64, activation="relu", kernel_regularizer=l2(1e-4))(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation="softmax")(x)
    return Model(inputs, outputs)


def save_confusion_matrix(cm, class_names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=30, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", required=True, help="folder of <action>/<clip>.npy files")
    parser.add_argument("--mapping", default="configs/action_to_behaviour.json")
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--max-seq-len", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()

    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam

    tf.keras.utils.set_random_seed(SEED)
    os.makedirs(args.out, exist_ok=True)

    with open(args.mapping) as f:
        mapping = json.load(f)
    X, y, class_names, counts = load_dataset(args.data, mapping, args.max_seq_len)
    print(f"Loaded {len(X)} sequences: {counts}")

    X_train, X_val, X_test, y_train, y_val, y_test = split(X, y)
    print(f"Train {len(X_train)} / validation {len(X_val)} / test {len(X_test)}")

    weights = class_weights(y_train)
    print("Class weights:", {class_names[c]: round(w, 3) for c, w in weights.items()})

    model = build_model(X_train.shape[1:], len(class_names))
    model.compile(optimizer=Adam(1e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.summary()

    best_path = os.path.join(args.out, "best.weights.h5")
    callbacks = [
        ModelCheckpoint(best_path, monitor="val_loss", save_best_only=True,
                        save_weights_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=args.patience,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=max(3, args.patience // 3), min_lr=1e-5, verbose=1),
    ]
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=args.epochs,
              batch_size=args.batch_size, class_weight=weights, callbacks=callbacks, verbose=2)

    # Final, one-off evaluation on the held-out test set.
    y_pred = model.predict(X_test, verbose=0).argmax(axis=1)
    labels = list(range(len(class_names)))
    report = classification_report(y_test, y_pred, labels=labels, target_names=class_names,
                                   output_dict=True, zero_division=0)
    print(classification_report(y_test, y_pred, labels=labels, target_names=class_names,
                                zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    save_confusion_matrix(cm, class_names, os.path.join(args.out, "confusion_matrix.png"))

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump({"class_names": class_names, "counts": counts,
                   "split": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
                   "test_report": report, "confusion_matrix": cm.tolist()}, f, indent=2)
    with open(os.path.join(args.out, "class_names.json"), "w") as f:
        json.dump(class_names, f)
    model.save(os.path.join(args.out, "behaviour_model.keras"))
    print(f"Saved model, metrics and confusion matrix to {args.out}/")


if __name__ == "__main__":
    main()
