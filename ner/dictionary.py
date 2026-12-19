from collections import Counter, defaultdict

from .entities import ENTITY_TYPES, Entity, bio_to_entities


def build_dictionary(training_rows: list[dict]) -> dict[str, dict[str, int]]:
    counts = {label: Counter() for label in ENTITY_TYPES}
    for row in training_rows:
        for entity in bio_to_entities(row["text"], row["tags"]):
            counts[entity.label][entity.text] += 1
    return {label: dict(counter) for label, counter in counts.items()}


def vocabulary(dictionary: dict[str, dict[str, int]]) -> set[tuple[str, str]]:
    return {(surface, label) for label, words in dictionary.items() for surface in words}


class DictionaryNER:
    def __init__(self, dictionary: dict, order: list[str], min_length: int = 1):
        if type(min_length) is not int or min_length < 1:
            raise ValueError("词典最短匹配长度必须为正整数")
        if sorted(order) != sorted(ENTITY_TYPES):
            raise ValueError("词典冲突优先级必须包含 PER、LOC、ORG 各一次")
        rank = {label: index for index, label in enumerate(order)}
        winners = {}
        for label, words in dictionary.items():
            for word, count in words.items():
                score = (count, -rank[label])
                previous = winners.get(word)
                if len(word) >= min_length and (previous is None or score > previous[0]):
                    winners[word] = (score, label)
        self.by_first = defaultdict(list)
        for word, (_, label) in winners.items():
            self.by_first[word[0]].append((word, label))
        for candidates in self.by_first.values():
            candidates.sort(key=lambda item: -len(item[0]))

    def predict(self, text: str) -> list[Entity]:
        entities = []
        index = 0
        while index < len(text):
            for word, label in self.by_first.get(text[index], ()):
                if text.startswith(word, index):
                    end = index + len(word)
                    entities.append(Entity(index, end, label, word))
                    index = end
                    break
            else:
                index += 1
        return entities
