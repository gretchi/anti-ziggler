#!/usr/bin/env python3

import numpy as np

def compute_noise_features(x, y, eps=1e-6, nbins=16):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.size < 3:
        raise ValueError("Small sample size")

    dx = np.diff(x)
    dy = np.diff(y)
    steps = np.hypot(dx, dy)

    total_path = steps.sum() + eps
    net_disp = np.hypot(x[-1] - x[0], y[-1] - y[0])
    straightness = float(net_disp / total_path)  # 0〜1

    dirs = np.arctan2(dy, dx)

    ddir = np.diff(dirs)

    ddir = (ddir + np.pi) % (2 * np.pi) - np.pi
    dir_change = float(np.mean(np.abs(ddir)) / np.pi)  # 0〜1


    hist, _ = np.histogram(dirs, bins=nbins, range=(-np.pi, np.pi), density=True)
    p = hist[hist > 0]
    entropy = -np.sum(p * np.log2(p))
    max_entropy = np.log2(nbins)
    dir_entropy = float(entropy / (max_entropy + eps))  # 0〜1

    pause_ratio = float(np.mean(steps < 1.0))

    noise_score = (
        (1.0 - straightness) * 0.4 +
        dir_change * 0.3 +
        dir_entropy * 0.3 -
        pause_ratio * 0.2
    )
    noise_score = float(np.clip(noise_score, 0.0, 1.0))

    return {
        "straightness": straightness,
        "dir_change": dir_change,
        "dir_entropy": dir_entropy,
        "pause_ratio": pause_ratio,
        "noise_score": noise_score,
    }

def is_suspicious_jiggler(x, y, threshold=0.6):
    feats = compute_noise_features(x, y)
    return feats["noise_score"] > threshold, feats
