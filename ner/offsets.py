"""Parse DeepSeek character offsets and retain the original candidates for comparison."""
import json

from .entities import ENTITY_TYPES, Entity, validate_entity


OFFSET_PROMPT = """你负责中文命名实体识别。输入消息中的 text 是待标注原文。
PER 指具体人物姓名，LOC 指国家、城市、地区或地理地标等地名，
ORG 指公司、学校、政府机关或团体等组织机构的专名。
仅返回一个 JSON 对象，含 entities 数组。每项必须包含以下四个字段。
text 逐字复制实体原文，label 取 PER、LOC 或 ORG，start 和 end 为整数。
位置从输入原文的第 0 个字符开始，按 Unicode 码点计数，标点、空格和换行也计入。
使用左闭右开区间 [start, end)，保证原文切片 text[start:end] 等于实体文本。
从左到右逐次列出所有实体，重复出现的实体分别给出对应位置。边界完整，避免嵌套和重叠。
原文没有符合条件的实体时返回空的 entities 数组。"""


def non_overlapping(entities: list[Entity]) -> list[Entity]:
    accepted = []
    for entity in sorted(set(entities), key=lambda e: (e.start, -e.end, e.label)):
        if not accepted or entity.start >= accepted[-1].end:
            accepted.append(entity)
    return accepted


def parse_offsets(text: str, content: str) -> tuple[list, list[Entity], dict]:
    """Repair offsets only when the surface has exactly one occurrence in this input."""
    content = content.strip()
    if content.startswith("```") and content.endswith("```"):
        content = content.partition("\n")[2][:-3].strip()
    payload = json.loads(content)
    if not isinstance(payload, dict) or not isinstance(payload.get("entities"), list):
        raise ValueError("API 返回的 JSON 缺少 entities 数组")
    rows = payload["entities"]
    audit = {"invalid": 0, "ambiguous": 0, "duplicate": 0, "overlap": 0, "corrected": 0}
    located = []
    for row in rows:
        if not isinstance(row, dict):
            audit["invalid"] += 1
            continue
        surface, label = row.get("text"), row.get("label")
        if not isinstance(surface, str) or not surface.strip() or label not in ENTITY_TYPES:
            audit["invalid"] += 1
            continue
        entity = Entity(row.get("start"), row.get("end"), label, surface)
        if validate_entity(text, entity):
            located.append(entity)
            continue

        start = text.find(surface)
        if start < 0:
            audit["invalid"] += 1
        elif start != text.rfind(surface):
            audit["ambiguous"] += 1
        else:
            located.append(Entity(start, start + len(surface), label, surface))
            audit["corrected"] += 1

    valid = non_overlapping(located)
    distinct = len(set(located))
    audit["duplicate"] = len(located) - distinct
    audit["overlap"] = distinct - len(valid)
    return rows, valid, audit
