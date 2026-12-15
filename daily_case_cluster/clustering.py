import math
import re
from collections import Counter, defaultdict
from zlib import crc32

import numpy as np
from threadpoolctl import threadpool_limits

from .ingest import Request


VARIABLES = re.compile(
    r"https?://\S+|(?:[a-z]:\\|/(?:home|mnt|work|data|tmp|users|media)/)[^\s，。；]+"
    r"|[\w.+%-]+@[\w.-]+\.[a-z]{2,}"
    r"|\b(?:\d{1,3}\.){3}\d{1,3}\b"
    r"|(?:20\d{2}[-./年]\d{1,2}[-./月]\d{1,2}日?|\d{1,2}月\d{1,2}日)"
    r"|\b[a-f0-9]{16,}\b|\bses_[a-z0-9]+\b",
    re.I,
)


def normalize(body: str) -> str:
    text = VARIABLES.sub(" 参数 ", body.casefold())
    return re.sub(r"[^\w\u4e00-\u9fff]+", " ", text).strip() or "无正文内容"


def text_vectors(templates: dict[str, list[Request]]) -> np.ndarray:
    width = 192
    vectors = np.zeros((len(templates), width), dtype=np.float32)
    for row, template in zip(vectors, templates):
        text = template.replace(" ", "")
        grams = Counter(
            text[start:start + size]
            for size in (2, 3)
            for start in range(len(text) - size + 1)
        ) if len(text) > 1 else Counter({text: 1})
        for gram, frequency in grams.items():
            index = crc32(gram.encode("utf-8")) % width
            row[index] += frequency
    idf = np.log1p(len(vectors) / (1 + np.count_nonzero(vectors, axis=0)))
    np.log1p(vectors, out=vectors)
    vectors *= idf
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    np.divide(vectors, norms, out=vectors, where=norms > 0)
    return vectors


def closest(rows: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return (rows @ centers.T - np.sum(centers ** 2, axis=1) * 0.5).argmax(axis=1)


def weighted_kmeans(
    vectors: np.ndarray, weights: np.ndarray, limit: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1210)
    training_size = min(len(vectors), max(4096, limit * 80))
    if training_size < len(vectors):
        sample = rng.choice(len(vectors), training_size, replace=False)
        training, training_weights = vectors[sample], weights[sample]
    else:
        training, training_weights = vectors, weights

    centers = [training[rng.choice(training_size, p=training_weights / training_weights.sum())]]
    min_distance = np.full(training_size, np.inf, dtype=np.float32)
    for _ in range(1, limit):
        distance = np.sum((training - centers[-1]) ** 2, axis=1)
        np.minimum(min_distance, distance, out=min_distance)
        probability = min_distance * training_weights
        if not probability.any():
            break
        centers.append(training[rng.choice(training_size, p=probability / probability.sum())])
    centers = np.vstack(centers)

    with threadpool_limits(limits=2):
        previous = np.empty(0, dtype=int)
        weighted_vectors = training * training_weights[:, None]
        for _ in range(22):
            labels = closest(training, centers)
            if np.array_equal(previous, labels):
                break
            previous = labels
            mass = np.bincount(labels, weights=training_weights, minlength=len(centers))
            sums = np.zeros_like(centers)
            np.add.at(sums, labels, weighted_vectors)
            present = mass > 0
            centers[present] = sums[present] / mass[present, None]
        labels = np.empty(len(vectors), dtype=int)
        distances = np.empty(len(vectors), dtype=np.float32)
        for start in range(0, len(vectors), 4096):
            block = slice(start, start + 4096)
            rows = vectors[block]
            labels[block] = closest(rows, centers)
            distances[block] = np.linalg.norm(rows - centers[labels[block]], axis=1)
        return labels, distances


def cluster_category(requests: list[Request]) -> list[tuple[int, Request, float]]:
    """Cluster unique normalized prompts, then restore every original request."""
    templates: dict[str, list[Request]] = defaultdict(list)
    for request in requests:
        templates[normalize(request.features)].append(request)
    if not templates:
        return []
    if len(templates) == 1:
        return [
            (1, request, 0.0)
            for request in sorted(requests, key=lambda record: (record.start_time, record.trace_id))
        ]
    else:
        # The number of presentation groups grows with the variety of the category.
        limit = min(len(templates), 80, max(2, round(math.sqrt(len(templates) / 2))))
        weights = np.array(
            [min(3.0, 1.0 + math.log(len(group)) / 3) for group in templates.values()], dtype=np.float64
        )
        labels, distances = weighted_kmeans(text_vectors(templates), weights, limit)
        assigned: dict[int, list[tuple[Request, float]]] = defaultdict(list)
        for members, label, distance in zip(templates.values(), labels, distances, strict=True):
            assigned[int(label)].extend((request, float(distance)) for request in members)
        groups = list(assigned.values())
    # Number clusters within each sheet, largest first.
    groups.sort(key=lambda group: (-len(group), min(request.trace_id for request, _ in group)))
    return [
        (number, request, distance)
        for number, group in enumerate(groups, start=1)
        for request, distance in sorted(group, key=lambda item: (item[0].start_time, item[0].trace_id))
    ]
