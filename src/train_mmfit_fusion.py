"""Train a small synchronized 2D-pose + wrist-IMU exercise classifier on MM-Fit."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/mmfit_subset"
OUT = ROOT / "results/mmfit_fusion"
LABELS = ["squats", "pushups", "dumbbell_shoulder_press", "lunges",
          "dumbbell_rows", "situps", "tricep_extensions", "bicep_curls",
          "lateral_shoulder_raises", "jumping_jacks"]
WINDOW = 64


def session_windows(session):
    folder = DATA / session
    pose = np.load(folder / f"{session}_pose_2d.npy").astype(np.float32)
    acc = np.load(folder / f"{session}_sw_l_acc.npy").astype(np.float32)
    gyr = np.load(folder / f"{session}_sw_l_gyr.npy").astype(np.float32)
    # MM-Fit pose is (camera, milliseconds, timestamp + 9 x/y joints).
    p = pose[0]
    pose_t = p[:, 0]
    pose_xy = p[:, 1:]
    # Accelerometer and gyroscope streams can differ by a few dropped frames.
    # Sort and deduplicate each stream independently before syncing to the pose grid.
    acc_t = acc[:, 0]
    acc_order = np.argsort(acc_t)
    acc_t, acc_unique = np.unique(acc_t[acc_order], return_index=True)
    acc_values = acc[acc_order[acc_unique], 2:5]
    gyr_t = gyr[:, 0]
    gyr_order = np.argsort(gyr_t)
    gyr_t, gyr_unique = np.unique(gyr_t[gyr_order], return_index=True)
    gyr_values = gyr[gyr_order[gyr_unique], 2:5]

    features_p, features_i, targets = [], [], []
    with (folder / f"{session}_labels.csv").open() as f:
        for start_s, end_s, _, name in csv.reader(f):
            name = name.strip().lower()
            if name not in LABELS:
                continue
            start, end = float(start_s), float(end_s)
            # Labels mark short exercise bouts; resample each paired bout to one
            # fixed-length example instead of mixing neighboring repetitions.
            grid = np.linspace(max(start, pose_t[0]), min(end, pose_t[-1]),
                               WINDOW, dtype=np.float32)
            if grid[-1] <= grid[0]:
                continue
            pv = np.stack([np.interp(grid, pose_t, pose_xy[:, c])
                           for c in range(pose_xy.shape[1])], axis=0)
            iv = np.stack([np.interp(grid, acc_t, acc_values[:, c])
                           for c in range(3)] +
                          [np.interp(grid, gyr_t, gyr_values[:, c])
                           for c in range(3)], axis=0)
            # Per-frame centering/scale removes camera position and image-size offsets.
            xy = pv.reshape(9, 2, -1)
            xy -= xy.mean(axis=0, keepdims=True)
            scale = np.sqrt(np.mean(xy ** 2, axis=(0, 1), keepdims=True)) + 1e-5
            pv = (xy / scale).reshape(18, -1)
            features_p.append(pv)
            features_i.append(iv)
            targets.append(LABELS.index(name))
    return (np.asarray(features_p, dtype=np.float32),
            np.asarray(features_i, dtype=np.float32), np.asarray(targets, dtype=np.int64))


class FusionNet(nn.Module):
    def __init__(self, classes, use_pose=True, use_imu=True):
        super().__init__()
        self.use_pose, self.use_imu = use_pose, use_imu
        def branch(channels):
            return nn.Sequential(nn.Conv1d(channels, 32, 7, padding=3), nn.ReLU(),
                                 nn.MaxPool1d(2), nn.Conv1d(32, 64, 5, padding=2),
                                 nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten())
        if use_pose:
            self.pose = branch(18)
        if use_imu:
            self.imu = branch(6)
        self.head = nn.Sequential(nn.Linear(64 * (use_pose + use_imu), 64), nn.ReLU(), nn.Dropout(0.25),
                                  nn.Linear(64, classes))

    def forward(self, pose, imu):
        features = []
        if self.use_pose:
            features.append(self.pose(pose))
        if self.use_imu:
            features.append(self.imu(imu))
        return self.head(torch.cat(features, dim=1))


def main():
    torch.manual_seed(7)
    np.random.seed(7)
    train = session_windows("w00")
    test = session_windows("w19")
    if not len(train[2]) or not len(test[2]):
        raise RuntimeError("No labeled windows; check subset files and timestamp alignment")
    print(f"windows: train={len(train[2])}, test={len(test[2])}; "
          f"classes train={len(np.unique(train[2]))}, test={len(np.unique(test[2]))}")
    p_mean, p_std = train[0].mean((0, 2), keepdims=True), train[0].std((0, 2), keepdims=True) + 1e-5
    i_mean, i_std = train[1].mean((0, 2), keepdims=True), train[1].std((0, 2), keepdims=True) + 1e-5
    train_p, train_i = (train[0] - p_mean) / p_std, (train[1] - i_mean) / i_std
    test_p, test_i = (test[0] - p_mean) / p_std, (test[1] - i_mean) / i_std
    loader = DataLoader(TensorDataset(torch.from_numpy(train_p), torch.from_numpy(train_i),
                                      torch.from_numpy(train[2])), batch_size=32, shuffle=True)
    metrics = {}
    model = None
    for name, use_pose, use_imu in (("pose_only", True, False),
                                    ("imu_only", False, True),
                                    ("fusion", True, True)):
        model = FusionNet(len(LABELS), use_pose, use_imu)
        optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        criterion = nn.CrossEntropyLoss()
        for epoch in range(30):
            model.train()
            for p, i, y in loader:
                optim.zero_grad()
                loss = criterion(model(p, i), y)
                loss.backward()
                optim.step()
        model.eval()
        with torch.no_grad():
            pred = model(torch.from_numpy(test_p), torch.from_numpy(test_i)).argmax(1).numpy()
        metrics[name] = {"accuracy": float(accuracy_score(test[2], pred)),
                         "report": classification_report(
                             test[2], pred, labels=np.arange(len(LABELS)),
                             target_names=LABELS, output_dict=True, zero_division=0)}
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"train_session": "w00", "test_session": "w19", "pose_frames_per_bout": WINDOW,
               "train_windows": len(train[2]), "test_windows": len(test[2]),
               "models": metrics,
               "classes": LABELS,
               "note": "Small-sample prototype; two sessions only, not a generalization claim."}
    (OUT / "metrics.json").write_text(json.dumps(payload, indent=2))
    torch.save({"state_dict": model.state_dict(), "classes": LABELS,
                "pose_mean": p_mean, "pose_std": p_std,
                "imu_mean": i_mean, "imu_std": i_std}, OUT / "fusion_model.pt")
    print("test accuracy:", {name: round(m["accuracy"], 3) for name, m in metrics.items()})
    print(f"report={OUT / 'metrics.json'}")


if __name__ == "__main__":
    main()
