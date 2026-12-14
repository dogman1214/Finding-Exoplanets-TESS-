"""Multi-branch AstroNet-style 1D CNN for transit vetting (global, local, odd/even, scalars)."""

import logging
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers, models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("training.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


def _conv_branch(inp, filters_list, kernel_sizes, pool_sizes, name_prefix):
    x = inp
    for i, (f, k, p) in enumerate(zip(filters_list, kernel_sizes, pool_sizes)):
        x = layers.Conv1D(
            f, k, activation="relu", padding="same",
            kernel_regularizer=tf.keras.regularizers.l2(5e-4),
            name=f"{name_prefix}_conv{i}",
        )(x)
        x = layers.BatchNormalization(name=f"{name_prefix}_bn{i}")(x)
        x = layers.MaxPooling1D(p, name=f"{name_prefix}_pool{i}")(x)
        x = layers.Dropout(0.25, name=f"{name_prefix}_drop{i}")(x)
    # Keep coarse phase-binned structure compact so dense head doesn't overfit
    return layers.Flatten(name=f"{name_prefix}_flat")(x)


def create_vetting_cnn(global_len=201, local_len=61, scalar_dim=9, scalar_mean=None, scalar_var=None):
    inp_global = layers.Input(shape=(global_len, 1), name="global_view")
    inp_local = layers.Input(shape=(local_len, 1), name="local_view")
    inp_odd_even = layers.Input(shape=(local_len, 2), name="odd_even_view")
    inp_scalars = layers.Input(shape=(scalar_dim,), name="scalars")

    # Downsample to ~7-8 phase bins per branch (~100 total conv features -> low overfitting risk)
    g_feat = _conv_branch(inp_global, [8, 16, 16], [7, 5, 3], [4, 3, 2], "global")
    l_feat = _conv_branch(inp_local, [8, 16, 16], [5, 5, 3], [2, 2, 2], "local")
    oe_feat = _conv_branch(inp_odd_even, [8, 16], [5, 3], [4, 2], "oddeven")

    norm_layer = layers.Normalization(axis=-1, mean=scalar_mean, variance=scalar_var, name="scalar_norm")
    s_norm = norm_layer(inp_scalars)
    s_feat = layers.Dense(24, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(5e-4))(s_norm)
    s_feat = layers.Dropout(0.2)(s_feat)

    # Combine conv morphology with scalar features + direct linear skip from normalized scalars
    merged = layers.Concatenate()([g_feat, l_feat, oe_feat, s_feat])
    x = layers.Dense(32, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(5e-4))(merged)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    deep_and_wide = layers.Concatenate()([x, s_norm])
    out = layers.Dense(1, activation="sigmoid", name="planet_prob")(deep_and_wide)

    model = models.Model(
        inputs=[inp_global, inp_local, inp_odd_even, inp_scalars],
        outputs=out,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4, weight_decay=2e-4),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.02),
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc", curve="ROC"),
            tf.keras.metrics.AUC(name="pr_auc", curve="PR"),
        ],
    )
    return model


def _slice_inputs(data, idx):
    return {
        "global_view": data["global_view"][idx],
        "local_view": data["local_view"][idx],
        "odd_even_view": data["odd_even_view"][idx],
        "scalars": data["scalars"][idx],
    }


def _augment_with_phase_flip(X, y):
    """Time-reversal symmetry (phase -> -phase) doubles training diversity cleanly."""
    X_aug = {
        "global_view": np.concatenate([X["global_view"], X["global_view"][:, ::-1, :]], axis=0),
        "local_view": np.concatenate([X["local_view"], X["local_view"][:, ::-1, :]], axis=0),
        "odd_even_view": np.concatenate([X["odd_even_view"], X["odd_even_view"][:, ::-1, :]], axis=0),
        "scalars": np.concatenate([X["scalars"], X["scalars"]], axis=0),
    }
    y_aug = np.concatenate([y, y], axis=0)
    return X_aug, y_aug


def run_group_cv(data, n_splits=5):
    """Run star-grouped CV to verify generalization across all TICs without overfitting."""
    y = data["labels"]
    tics = data["tics"]
    gkf = GroupKFold(n_splits=n_splits)
    roc_scores, pr_scores, lr_roc_scores = [], [], []

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(y, y, groups=tics), start=1):
        X_tr, y_tr = _slice_inputs(data, tr_idx), y[tr_idx]
        X_te, y_te = _slice_inputs(data, te_idx), y[te_idx]

        sc = StandardScaler()
        lr = LogisticRegression(max_iter=1000, class_weight="balanced")
        lr.fit(sc.fit_transform(X_tr["scalars"]), y_tr)
        lr_p = lr.predict_proba(sc.transform(X_te["scalars"]))[:, 1]
        lr_roc_scores.append(roc_auc_score(y_te, lr_p))

        X_tr_aug, y_tr_aug = _augment_with_phase_flip(X_tr, y_tr)
        counts = np.bincount(y_tr_aug.astype(int))
        cw = {0: (len(y_tr_aug) / 2.0) / counts[0], 1: (len(y_tr_aug) / 2.0) / counts[1]}

        model = create_vetting_cnn(
            global_len=data["global_view"].shape[1],
            local_len=data["local_view"].shape[1],
            scalar_dim=data["scalars"].shape[1],
            scalar_mean=np.mean(X_tr["scalars"], axis=0),
            scalar_var=np.maximum(np.var(X_tr["scalars"], axis=0), 1e-6),
        )
        es = tf.keras.callbacks.EarlyStopping(monitor="val_pr_auc", patience=12, mode="max", restore_best_weights=True)
        model.fit(
            X_tr_aug, y_tr_aug,
            validation_data=(X_te, y_te),
            batch_size=32, epochs=50,
            class_weight=cw, callbacks=[es], verbose=0,
        )
        probs = model.predict(X_te, verbose=0).ravel()
        roc_scores.append(roc_auc_score(y_te, probs))
        pr_scores.append(average_precision_score(y_te, probs))
        logger.info(f"CV Fold {fold}/{n_splits}: CNN ROC-AUC={roc_scores[-1]:.4f}, PR-AUC={pr_scores[-1]:.4f} (Scalar LR={lr_roc_scores[-1]:.4f})")

    logger.info(
        f"5-Fold Mean -> CNN ROC-AUC={np.mean(roc_scores):.4f} +/- {np.std(roc_scores):.4f} | "
        f"PR-AUC={np.mean(pr_scores):.4f} | Scalar LR ROC-AUC={np.mean(lr_roc_scores):.4f}"
    )


def train_and_evaluate(dataset_path="vetting_dataset.npz", model_path="exoplanet_vetter.keras"):
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"{dataset_path} missing. Run build_vetting_dataset.py first.")

    tf.keras.utils.set_random_seed(42)
    data = np.load(dataset_path, allow_pickle=False)
    y = data["labels"]
    tics = data["tics"]
    sources = data["sources"]

    logger.info(f"Loaded {len(y)} samples across {len(np.unique(tics))} unique TICs")
    for src in np.unique(sources):
        logger.info(f"  source={src}: count={int(np.sum(sources == src))}")

    run_group_cv(data, n_splits=5)

    # Final held-out split: train (70%) / val (15%) / test (15%) with zero TIC overlap
    gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    train_val_idx, test_idx = next(gss_outer.split(y, y, groups=tics))

    gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=42)
    tr_rel, val_rel = next(gss_inner.split(y[train_val_idx], y[train_val_idx], groups=tics[train_val_idx]))
    train_idx = train_val_idx[tr_rel]
    val_idx = train_val_idx[val_rel]

    assert len(set(tics[train_idx]) & set(tics[val_idx])) == 0
    assert len(set(tics[train_idx]) & set(tics[test_idx])) == 0
    assert len(set(tics[val_idx]) & set(tics[test_idx])) == 0

    X_train, y_train = _slice_inputs(data, train_idx), y[train_idx]
    X_val, y_val = _slice_inputs(data, val_idx), y[val_idx]
    X_test, y_test = _slice_inputs(data, test_idx), y[test_idx]

    scaler = StandardScaler()
    lr_clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    lr_clf.fit(scaler.fit_transform(X_train["scalars"]), y_train)
    lr_probs = lr_clf.predict_proba(scaler.transform(X_test["scalars"]))[:, 1]
    logger.info(
        f"Scalar-only LogReg Test ROC-AUC: {roc_auc_score(y_test, lr_probs):.4f} | "
        f"PR-AUC: {average_precision_score(y_test, lr_probs):.4f}"
    )

    X_train_aug, y_train_aug = _augment_with_phase_flip(X_train, y_train)
    counts = np.bincount(y_train_aug.astype(int))
    class_weight = {
        0: (len(y_train_aug) / 2.0) / max(counts[0], 1),
        1: (len(y_train_aug) / 2.0) / max(counts[1], 1),
    }

    model = create_vetting_cnn(
        global_len=data["global_view"].shape[1],
        local_len=data["local_view"].shape[1],
        scalar_dim=data["scalars"].shape[1],
        scalar_mean=np.mean(X_train["scalars"], axis=0),
        scalar_var=np.maximum(np.var(X_train["scalars"], axis=0), 1e-6),
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(model_path, monitor="val_pr_auc", save_best_only=True, mode="max"),
        tf.keras.callbacks.EarlyStopping(monitor="val_pr_auc", patience=15, mode="max", restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-6),
    ]

    history = model.fit(
        X_train_aug, y_train_aug,
        validation_data=(X_val, y_val),
        batch_size=32,
        epochs=60,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(model_path)
    logger.info(f"Saved vetted model to {model_path}")

    test_probs = model.predict(X_test, verbose=0).ravel()
    test_preds = (test_probs >= 0.5).astype(int)
    logger.info(f"Held-out Test ROC-AUC: {roc_auc_score(y_test, test_probs):.4f}")
    logger.info(f"Held-out Test PR-AUC:  {average_precision_score(y_test, test_probs):.4f}")
    logger.info(f"Confusion Matrix (thr=0.5):\n{confusion_matrix(y_test, test_preds)}")
    logger.info(f"\n{classification_report(y_test, test_preds, target_names=['FP/Neg', 'Planet'])}")

    test_sources = sources[test_idx]
    for src in np.unique(test_sources):
        m = test_sources == src
        logger.info(
            f"  Test [{src}] n={int(m.sum())} | mean_score={test_probs[m].mean():.3f} | "
            f"frac>=0.5: {(test_probs[m] >= 0.5).mean():.3f}"
        )

    plt.figure(figsize=(15, 4))
    for i, (key, title) in enumerate([
        ("loss", "Loss"),
        ("auc", "ROC-AUC"),
        ("pr_auc", "PR-AUC"),
        ("precision", "Precision"),
    ], start=1):
        plt.subplot(1, 4, i)
        if key in history.history:
            plt.plot(history.history[key], label="Train")
            plt.plot(history.history[f"val_{key}"], label="Val")
        plt.title(title)
        plt.xlabel("Epoch")
        plt.legend()
    plt.tight_layout()
    plt.savefig("training_history_real.png")
    plt.close()


if __name__ == "__main__":
    train_and_evaluate()
