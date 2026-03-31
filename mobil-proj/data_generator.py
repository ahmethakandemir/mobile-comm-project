"""
Mock network traffic data generator for congestion detection.
Generates samples with features: throughput, packet_loss, delay, jitter.
Labels correlate with high delay and high packet loss.
Pure Python — no ML libraries.
"""

import random
import math


FEATURE_NAMES = ["Throughput (Mbps)", "Packet Loss (%)", "Delay (ms)", "Jitter (ms)"]


def generate_mock_data(n_samples=1000, seed=42):
    """
    Generate mock network traffic data.

    Returns:
        features: list of [throughput, packet_loss, delay, jitter]
        labels:   list of 0 (normal) or 1 (congested)
    """
    rng = random.Random(seed)

    features = []
    labels = []

    for _ in range(n_samples):
        # Decide base class with some overlap
        is_congested_base = rng.random() < 0.45

        if is_congested_base:
            throughput = rng.gauss(25, 15)
            packet_loss = rng.gauss(12, 4)
            delay = rng.gauss(320, 90)
            jitter = rng.gauss(55, 20)
        else:
            throughput = rng.gauss(75, 15)
            packet_loss = rng.gauss(3, 2)
            delay = rng.gauss(60, 35)
            jitter = rng.gauss(15, 10)

        # Clamp to realistic ranges
        throughput = max(1.0, min(100.0, throughput))
        packet_loss = max(0.0, min(20.0, packet_loss))
        delay = max(1.0, min(500.0, delay))
        jitter = max(0.0, min(100.0, jitter))

        # Label via a weighted score — congestion ≈ high delay + high packet loss
        score = (
            (delay / 500.0) * 0.40
            + (packet_loss / 20.0) * 0.35
            + (1.0 - throughput / 100.0) * 0.15
            + (jitter / 100.0) * 0.10
        )
        noise = rng.gauss(0, 0.03)
        label = 1 if (score + noise) > 0.45 else 0

        features.append([throughput, packet_loss, delay, jitter])
        labels.append(label)

    return features, labels


def train_test_split(features, labels, test_ratio=0.2, seed=42):
    """Shuffle-split into train / test sets."""
    rng = random.Random(seed)
    n = len(features)
    indices = list(range(n))
    rng.shuffle(indices)

    split = int(n * (1.0 - test_ratio))
    train_X = [features[i] for i in indices[:split]]
    train_y = [labels[i] for i in indices[:split]]
    test_X = [features[i] for i in indices[split:]]
    test_y = [labels[i] for i in indices[split:]]

    return train_X, test_X, train_y, test_y


def normalize_features(train_X, test_X=None):
    """
    Z-score normalisation fitted on train_X.

    Returns:
        norm_train, norm_test (or None), means, stds
    """
    n_features = len(train_X[0])
    means = []
    stds = []

    for j in range(n_features):
        col = [row[j] for row in train_X]
        mean = sum(col) / len(col)
        var = sum((x - mean) ** 2 for x in col) / len(col)
        std = math.sqrt(var) if var > 0 else 1.0
        means.append(mean)
        stds.append(std)

    def _normalize(X):
        return [[(row[j] - means[j]) / stds[j] for j in range(n_features)] for row in X]

    norm_train = _normalize(train_X)
    norm_test = _normalize(test_X) if test_X is not None else None

    return norm_train, norm_test, means, stds


def generate_single_reading():
    """Generate one random network reading (no fixed seed — varies each call).

    Returns:
        [throughput, packet_loss, delay, jitter]
    """
    if random.random() < 0.35:
        throughput = random.gauss(25, 15)
        packet_loss = random.gauss(12, 4)
        delay = random.gauss(320, 90)
        jitter = random.gauss(55, 20)
    else:
        throughput = random.gauss(75, 15)
        packet_loss = random.gauss(3, 2)
        delay = random.gauss(60, 35)
        jitter = random.gauss(15, 10)

    return [
        max(1.0, min(100.0, throughput)),
        max(0.0, min(20.0, packet_loss)),
        max(1.0, min(500.0, delay)),
        max(0.0, min(100.0, jitter)),
    ]
