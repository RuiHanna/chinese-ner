from dataclasses import dataclass

ENTITY_TYPES = ("PER", "LOC", "ORG")
BIO_LABELS = ("O",) + tuple(
    f"{prefix}-{label}" for label in ENTITY_TYPES for prefix in ("B", "I")
)


@dataclass(frozen=True, order=True, slots=True)
class Entity:
    start: int
    end: int
    label: str
    text: str


def validate_entity(text: str, entity: Entity) -> bool:
    return (
        entity.label in ENTITY_TYPES
        and type(entity.start) is int
        and type(entity.end) is int
        and 0 <= entity.start < entity.end <= len(text)
        and text[entity.start:entity.end] == entity.text
    )


def bio_to_entities(text: str, tags: list[str], *, strict: bool = True) -> list[Entity]:
    if len(text) != len(tags):
        raise ValueError("BIO 标签数量必须等于字符数量")
    entities = []
    start = 0
    active = None
    for index in range(len(tags) + 1):
        tag = tags[index] if index < len(tags) else "O"
        if tag not in BIO_LABELS:
            raise ValueError(f"未知 BIO 标签 {tag!r}，字符位置 {index}")
        prefix, _, label = tag.partition("-")
        if prefix == "I" and label == active:
            continue
        if prefix == "I" and strict:
            raise ValueError(f"非法 BIO 转移 {tag!r}，字符位置 {index}")
        if active is not None:
            entities.append(Entity(start, index, active, text[start:index]))
        active = label if prefix != "O" else None
        start = index
    return entities


def entities_to_bio(text: str, entities: list[Entity]) -> list[str]:
    tags = ["O"] * len(text)
    previous_end = 0
    for entity in sorted(entities):
        if not validate_entity(text, entity):
            raise ValueError(f"实体位置或类别非法 {entity!r}")
        if entity.start < previous_end:
            raise ValueError("BIO 标签无法表示重叠实体")
        tags[entity.start:entity.end] = [f"B-{entity.label}"] + [
            f"I-{entity.label}"
        ] * (entity.end - entity.start - 1)
        previous_end = entity.end
    return tags
