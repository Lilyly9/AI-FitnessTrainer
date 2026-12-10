"""Train an IMU-assisted teacher and a camera-input pose student on MM-Fit."""

import argparse
import json

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_mmfit_fusion import LABELS, OUT, ROOT, WINDOW, FusionNet, session_windows

DISTILL_OUT = OUT / "camera_student.json"
DEMO_MODEL = ROOT / "demo/models/camera_student.json"
# MM-Fit's released workout-to-participant mapping, used to keep OOF teacher
# targets from seeing the same person's other sessions when possible.
SUBJECTS = {
    "w00": 2, "w01": 0, "w02": 1, "w03": 0, "w04": 1, "w05": 2,
    "w06": 0, "w07": 1, "w08": 0, "w09": 1, "w10": 0, "w11": 1,
    "w12": 3, "w13": 4, "w14": 0, "w15": 1, "w16": 5, "w17": 6,
    "w18": 7, "w19": 8, "w20": 9,
}
DEMO_METRICS = ROOT / "demo/metrics.json"


def pose_summary(pose):
    """Compact, browser-friendly motion features for one (18, time) pose clip."""
    return np.concatenate((pose.mean(axis=2), pose.std(axis=2), pose.min(axis=2),
                           pose.max(axis=2)), axis=1).astype(np.float32)


class Student(nn.Module):
    def __init__(self, inputs, classes):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, 24), nn.ReLU(),
                                 nn.Dropout(0.15), nn.Linear(24, classes))

    def forward(self, x):
        return self.net(x)


class TemporalStudent(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.conv1 = nn.Conv1d(18, 32, 7, padding=3)
        self.conv2 = nn.Conv1d(32, 64, 5, padding=2)
        self.head1 = nn.Linear(64, 64)
        self.dropout = nn.Dropout(0.25)
        self.head2 = nn.Linear(64, classes)

    def forward(self, pose):
        x = nn.functional.relu(self.conv1(pose))
        x = nn.functional.max_pool1d(x, 2)
        x = nn.functional.relu(self.conv2(x)).mean(dim=2)
        x = self.dropout(nn.functional.relu(self.head1(x)))
        return self.head2(x)


def fit_teacher(pose, imu, labels, epochs=45):
    model = FusionNet(len(LABELS), True, True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.02)
    x_p, x_i, y = map(torch.from_numpy, (pose, imu, labels))
    loader = DataLoader(TensorDataset(x_p, x_i, y), batch_size=8, shuffle=True)
    for _ in range(epochs):
        model.train()
        for p, i, target in loader:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(p, i), target, label_smoothing=0.08)
            loss.backward()
            optimizer.step()
    return model


def standardize(train, other):
    mean = train.mean(axis=0, keepdims=True)
    std = train.std(axis=0, keepdims=True) + 1e-5
    return (train - mean) / std, (other - mean) / std, mean, std


def combine_sessions(sessions):
    batches = [session_windows(session) for session in sessions]
    if any(not len(batch[2]) for batch in batches):
        raise RuntimeError(f"No labeled bouts found in sessions: {sessions}")
    arrays = tuple(np.concatenate([batch[i] for batch in batches], axis=0) for i in range(3))
    groups = np.concatenate([np.full(len(batch[2]), SUBJECTS[session], dtype=np.int64)
                             for session, batch in zip(sessions, batches)])
    session_ids = np.concatenate([np.full(len(batch[2]), index, dtype=np.int64)
                                  for index, batch in enumerate(batches)])
    return (*arrays, groups, session_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-sessions", nargs="+", default=["w00"])
    parser.add_argument("--test-sessions", nargs="+", default=["w19"])
    args = parser.parse_args()
    train_sessions = [s if s.startswith("w") else f"w{s}" for s in args.train_sessions]
    test_sessions = [s if s.startswith("w") else f"w{s}" for s in args.test_sessions]
    torch.manual_seed(19)
    np.random.seed(19)
    train, test = combine_sessions(train_sessions), combine_sessions(test_sessions)
    present = np.unique(train[2])
    keep_test = np.isin(test[2], present)
    train_p, train_i, train_y = train[0], train[1], train[2]
    test_p, test_i, test_y = test[0][keep_test], test[1][keep_test], test[2][keep_test]

    p_mean = train_p.mean((0, 2), keepdims=True)
    p_std = train_p.std((0, 2), keepdims=True) + 1e-5
    i_mean = train_i.mean((0, 2), keepdims=True)
    i_std = train_i.std((0, 2), keepdims=True) + 1e-5
    train_pn, test_pn = (train_p - p_mean) / p_std, (test_p - p_mean) / p_std
    train_in, test_in = (train_i - i_mean) / i_std, (test_i - i_mean) / i_std

    # Generate out-of-fold teacher targets so the student does not simply copy
    # predictions from a teacher that memorized the same training bout.
    if len(np.unique(train[3])) > 1:
        folds = StratifiedGroupKFold(n_splits=min(3, len(np.unique(train[3]))),
                                     shuffle=True, random_state=19)
        fold_indices = folds.split(train_y, train_y, groups=train[3])
    else:
        folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=19)
        fold_indices = folds.split(train_y, train_y)
    fold_count = folds.n_splits
    teacher_soft = np.zeros((len(train_y), len(LABELS)), dtype=np.float32)
    for fold_train, fold_holdout in fold_indices:
        teacher = fit_teacher(train_pn[fold_train], train_in[fold_train], train_y[fold_train], epochs=30)
        teacher.eval()
        with torch.no_grad():
            logits = teacher(torch.from_numpy(train_pn[fold_holdout]),
                             torch.from_numpy(train_in[fold_holdout]))
            teacher_soft[fold_holdout] = torch.softmax(logits / 2.0, dim=1).numpy()

    teacher = fit_teacher(train_pn, train_in, train_y)
    teacher.eval()
    with torch.no_grad():
        teacher_pred = teacher(torch.from_numpy(test_pn), torch.from_numpy(test_in)).argmax(1).numpy()

    train_features, test_features = pose_summary(train_p), pose_summary(test_p)
    train_features, test_features, feature_mean, feature_std = standardize(train_features, test_features)
    xt, xv = torch.from_numpy(train_features), torch.from_numpy(test_features)
    yt, soft = torch.from_numpy(train_y), torch.from_numpy(teacher_soft)

    def fit_student(distill, epochs=160):
        model = Student(train_features.shape[1], len(LABELS))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.012, weight_decay=0.06)
        loader = DataLoader(TensorDataset(xt, yt, soft), batch_size=8, shuffle=True)
        for _ in range(epochs):
            model.train()
            for xb, yb, tb in loader:
                optimizer.zero_grad()
                logits = model(xb)
                hard = nn.functional.cross_entropy(logits, yb, label_smoothing=0.06)
                if distill:
                    soft_loss = nn.functional.kl_div(
                        nn.functional.log_softmax(logits / 2.0, dim=1), tb,
                        reduction="batchmean") * 4.0
                    # Keep observed exercise labels dominant while still
                    # transferring the teacher's class similarities.
                    loss = 0.95 * hard + 0.05 * soft_loss
                else:
                    loss = hard
                loss.backward()
                optimizer.step()
        return model.eval()

    student = fit_student(True)
    pose_baseline = fit_student(False)
    with torch.no_grad():
        student_pred = student(xv).argmax(1).numpy()
        pose_pred = pose_baseline(xv).argmax(1).numpy()

    xpt, xpv = torch.from_numpy(train_pn), torch.from_numpy(test_pn)

    def fit_temporal_student(distill, epochs=90):
        model = TemporalStudent(len(LABELS))
        optimizer = torch.optim.AdamW(model.parameters(), lr=9e-4, weight_decay=0.025)
        loader = DataLoader(TensorDataset(xpt, yt, soft), batch_size=8, shuffle=True)
        for _ in range(epochs):
            model.train()
            for xb, yb, tb in loader:
                optimizer.zero_grad()
                logits = model(xb)
                hard = nn.functional.cross_entropy(logits, yb, label_smoothing=0.06)
                if distill:
                    soft_loss = nn.functional.kl_div(
                        nn.functional.log_softmax(logits / 2.0, dim=1), tb,
                        reduction="batchmean") * 4.0
                    loss = 0.9 * hard + 0.1 * soft_loss
                else:
                    loss = hard
                loss.backward()
                optimizer.step()
        return model.eval()

    temporal_student = fit_temporal_student(True)
    temporal_baseline = fit_temporal_student(False)
    with torch.no_grad():
        temporal_student_pred = temporal_student(xpv).argmax(1).numpy()
        temporal_baseline_pred = temporal_baseline(xpv).argmax(1).numpy()

    def report(pred):
        return {"accuracy": float(accuracy_score(test_y, pred)),
                "macro_f1": float(f1_score(test_y, pred, labels=present, average="macro", zero_division=0)),
                "classification": classification_report(test_y, pred, labels=present,
                    target_names=[LABELS[i] for i in present], output_dict=True, zero_division=0)}

    predictions = {"pose_student_supervised": temporal_baseline_pred,
                   "pose_student_distilled": temporal_student_pred,
                   "pose_summary_supervised": pose_pred,
                   "pose_summary_distilled": student_pred,
                   "imu_pose_teacher": teacher_pred}
    test_session_ids = test[4][keep_test]
    per_test_session = {}
    for index, session in enumerate(test_sessions):
        mask = test_session_ids == index
        per_test_session[session] = {
            "bouts": int(mask.sum()),
            "models": {name: {
                "accuracy": float(accuracy_score(test_y[mask], pred[mask])),
                "macro_f1": float(f1_score(test_y[mask], pred[mask], labels=present,
                                            average="macro", zero_division=0)),
            } for name, pred in predictions.items()},
        }

    OUT.mkdir(parents=True, exist_ok=True)
    metrics = {
        "train_sessions": train_sessions, "test_sessions": test_sessions,
        "train_bouts": int(len(train_y)), "test_bouts": int(len(test_y)),
        "per_test_session": per_test_session,
        "classes": [LABELS[i] for i in present], "pose_frames_per_bout": WINDOW,
        "models": {"pose_student_supervised": report(temporal_baseline_pred),
                   "pose_student_distilled": report(temporal_student_pred),
                   "pose_summary_supervised": report(pose_pred),
                   "pose_summary_distilled": report(student_pred),
                   "imu_pose_teacher": report(teacher_pred)},
        "distillation": f"Fusion teacher (pose + wrist accel/gyro) trained with labels; visual student sees pose only. Student training uses {fold_count}-fold out-of-fold teacher soft targets plus hard labels, grouped by participant when multiple participants are present.",
        "evaluation_protocol": "Fresh w12/w13/w20 holdout, not used in earlier model iterations." if test_sessions == ["w12", "w13", "w20"] else "Held-out sessions are separate from training; interpret as exploratory if these sessions were used in earlier model iterations.",
        "note": f"{len(train_sessions)} training session(s), {len(train_y)} training bouts, and {len(test_y)} held-out bouts from {', '.join(test_sessions)}. This is a small prototype; results are not a reliable generalization estimate. The browser demo runs the exported pose student; camera rep counting remains angle-threshold based and has not been benchmarked on live camera clips.",
    }
    (OUT / "distillation_metrics.json").write_text(json.dumps(metrics, indent=2))

    # Export a small temporal CNN and the exact pose normalization used by the browser.
    artifact = {
        "model": "pose_student_temporal_cnn_v1", "input_features": [18, WINDOW],
        "pose_joints": ["nose", "neck", "right_shoulder", "right_elbow", "right_wrist",
                        "left_shoulder", "left_elbow", "left_wrist", "right_hip"],
        "pose_mean": p_mean.reshape(-1).tolist(), "pose_std": p_std.reshape(-1).tolist(),
        "classes": LABELS, "class_ids": list(range(len(LABELS))),
        "train_sessions": train_sessions, "heldout_sessions": test_sessions,
        "train_bouts": int(len(train_y)), "heldout_bouts": int(len(test_y)),
        "conv1": {"weights": temporal_student.conv1.weight.detach().numpy().tolist(),
                  "bias": temporal_student.conv1.bias.detach().numpy().tolist()},
        "conv2": {"weights": temporal_student.conv2.weight.detach().numpy().tolist(),
                  "bias": temporal_student.conv2.bias.detach().numpy().tolist()},
        "head1": {"weights": temporal_student.head1.weight.detach().numpy().tolist(),
                  "bias": temporal_student.head1.bias.detach().numpy().tolist()},
        "head2": {"weights": temporal_student.head2.weight.detach().numpy().tolist(),
                  "bias": temporal_student.head2.bias.detach().numpy().tolist()},
        "source": "MM-Fit pose2d + synchronized left-wrist IMU used for teacher training only",
        "camera_deployment": "student takes 64-frame normalized 9-joint pose windows; IMU is not an inference input",
    }
    DISTILL_OUT.write_text(json.dumps(artifact, separators=(",", ":")))
    DEMO_MODEL.parent.mkdir(parents=True, exist_ok=True)
    DEMO_MODEL.write_text(DISTILL_OUT.read_text())
    DEMO_METRICS.write_text(json.dumps({
        "models": metrics["models"], "train_sessions": train_sessions,
        "test_sessions": test_sessions, "train_bouts": len(train_y),
        "test_bouts": len(test_y), "per_test_session": per_test_session,
    }, indent=2))
    print(json.dumps({name: {"accuracy": round(value["accuracy"], 3),
                             "macro_f1": round(value["macro_f1"], 3)}
                      for name, value in metrics["models"].items()}, ensure_ascii=False))
    print(f"metrics: {OUT / 'distillation_metrics.json'}")
    print(f"browser student: {DISTILL_OUT} ({DISTILL_OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
