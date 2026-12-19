from dataclasses import asdict

from .entities import ENTITY_TYPES, Entity, validate_entity


def score_counts(tp: int, fp: int, fn: int) -> dict:
    return {
        "tp": tp, "fp": fp, "fn": fn, "support": tp + fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def evaluate(examples, training_vocabulary: set[tuple[str, str]] | None = None) -> dict:
    groups = ["overall", *ENTITY_TYPES]
    if training_vocabulary is not None:
        groups.extend(("seen", "unseen"))
    counts = {group: [0, 0, 0] for group in groups}
    for text, gold, predicted in examples:
        expected, actual = set(gold), set(predicted)
        for index, entities in enumerate((expected & actual, actual - expected, expected - actual)):
            for entity in entities:
                if not validate_entity(text, entity):
                    raise ValueError(f"评价收到非法实体 {entity!r}")
                counts["overall"][index] += 1
                counts[entity.label][index] += 1
                if training_vocabulary is not None:
                    known = (entity.text, entity.label) in training_vocabulary
                    counts["seen" if known else "unseen"][index] += 1
    return {group: score_counts(*count) for group, count in counts.items()}


def analyze_errors(gold: list[Entity], predicted: list[Entity]) -> list[dict]:
    expected = set(gold) - set(predicted)
    actual = set(predicted) - set(gold)
    errors = []

    def add(kind, reference, prediction):
        errors.append({
            "type": kind,
            "gold": asdict(reference) if reference is not None else None,
            "prediction": asdict(prediction) if prediction is not None else None,
        })

    candidates = []
    for reference in expected:
        for prediction in actual:
            if (reference.start, reference.end) == (prediction.start, prediction.end):
                candidates.append((0, -1.0, reference, prediction))
                continue
            intersection = min(reference.end, prediction.end) - max(reference.start, prediction.start)
            if intersection > 0 and reference.label == prediction.label:
                union = max(reference.end, prediction.end) - min(reference.start, prediction.start)
                candidates.append((1, -intersection / union, reference, prediction))
    for priority, _, reference, prediction in sorted(candidates):
        if reference in expected and prediction in actual:
            add("label" if priority == 0 else "boundary", reference, prediction)
            expected.remove(reference)
            actual.remove(prediction)
    for entity in sorted(expected):
        add("missed", entity, None)
    for entity in sorted(actual):
        add("spurious", None, entity)
    return errors
