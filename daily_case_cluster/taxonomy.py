import json
import re
import unicodedata
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path


DIRECT_MATCH_SCORE = 15


def position_bonus(first: int) -> int:
    return 3 if first < 24 else 1 if first < 120 else 0


def secondary_score(patterns: tuple[re.Pattern, ...], body: str) -> int:
    matches = [match.start() for pattern in patterns if (match := pattern.search(body))]
    return min(len(matches), 2) + position_bonus(min(matches)) if matches else 0


@dataclass(frozen=True, slots=True)
class Category:
    name: str
    priority: tuple[re.Pattern, ...]
    rules: tuple[re.Pattern, ...]
    signals: tuple[re.Pattern, ...]
    exact: re.Pattern | None

    def match_score(self, body: str) -> tuple[int, int]:
        strong = [match.start() for rule in self.rules if (match := rule.search(body))]
        weak = [match.start() for signal in self.signals if (match := signal.search(body))]
        if not strong and not weak:
            return 0, 0
        first = min(strong or weak)
        score = (7 if strong else 0) + min(len(strong), 2) + min(len(weak), 2) + position_bonus(first)
        return score, -first


@dataclass(frozen=True, slots=True)
class Template:
    pattern: re.Pattern
    category: str
    kinds: dict[str, str]


class Taxonomy:
    def __init__(self, path: Path | None = None):
        resource = path if path is not None else files(__package__).joinpath("categories.json")
        config = json.loads(resource.read_text(encoding="utf-8-sig"))
        self.fallback = config["fallback"]
        self.categories = tuple(
            Category(
                name=entry["name"],
                priority=tuple(re.compile(pattern, re.I) for pattern in entry.get("priority", ())),
                rules=tuple(re.compile(pattern, re.I) for pattern in entry.get("rules", ())),
                signals=tuple(re.compile(pattern, re.I) for pattern in entry.get("signals", ())),
                exact=re.compile(entry["exact"], re.I) if entry.get("exact") else None,
            )
            for entry in config["categories"]
        )
        self.names = tuple(category.name for category in self.categories)
        self.by_name = {category.name: category for category in self.categories}
        self.templates = tuple(
            Template(re.compile(entry["pattern"], re.I), entry["category"], entry.get("kinds", {}))
            for entry in config.get("templates", ())
        )
        self.skills = config.get("skills", {})
        self.attachment_category = config.get("attachment_category", self.fallback)
        self.secondary_rules = tuple(
            (entry["category"], tuple(re.compile(pattern, re.I) for pattern in entry["patterns"]))
            for entry in config.get("secondary_rules", ())
        )
        normalized_names = tuple(unicodedata.normalize("NFKC", name) for name in self.names)
        if len({name.casefold() for name in normalized_names}) != len(self.names):
            raise ValueError("类别名称必须唯一")
        configured = {
            self.fallback, self.attachment_category,
            *(item.category for item in self.templates), *self.skills.values(),
            *(name for name, _ in self.secondary_rules),
        }
        if configured - set(self.names):
            raise ValueError("请检查类别配置中的引用")
        for name, normalized in zip(self.names, normalized_names, strict=True):
            if not 1 <= len(name) <= 31 or re.search(r"[\[\]:*?/\\]", normalized) or (
                normalized.strip("' ") != normalized or normalized.casefold() in {"history", "总览"}
            ):
                raise ValueError(f"无效的 Excel 类别名称：{name!r}")

    def has_action(self, category: str, body: str) -> bool:
        entry = self.by_name[category]
        return any(pattern.search(body) for pattern in (*entry.rules, *entry.priority))

    def classify_secondary(self, body: str) -> tuple[str, int]:
        for name, patterns in self.secondary_rules:
            if score := secondary_score(patterns, body):
                return name, score
        return self.fallback, 0

    def score_for_category(self, category: str, body: str) -> int:
        score, _ = self.by_name[category].match_score(body)
        if score:
            return score
        for name, patterns in self.secondary_rules:
            if name == category and (score := secondary_score(patterns, body)):
                return score
        return 0

    def classify(
        self, body: str, skill: str, *, candidates: dict[str, int] | None = None,
    ) -> tuple[str, str | None, int]:
        """Return the selected category, optional feature override and rule score."""
        if skill in self.skills:
            return self.skills[skill], skill, DIRECT_MATCH_SCORE
        for template in self.templates:
            if template.pattern.match(body):
                title = next(
                    (name for phrase, name in template.kinds.items() if phrase in body[:240]),
                    None,
                )
                return template.category, title, DIRECT_MATCH_SCORE

        for category in self.categories:
            if category.exact and category.exact.fullmatch(body):
                return category.name, None, DIRECT_MATCH_SCORE
            if any(pattern.search(body[:160]) for pattern in category.priority):
                return category.name, None, DIRECT_MATCH_SCORE

        # Strong action and object patterns count more than topical words.
        focus = body if len(body) <= 760 else body[:540] + "\n" + body[-220:]
        best = (0, 0)
        selected = self.fallback
        for category in self.categories:
            rank = category.match_score(focus)
            if candidates is not None and rank[0]:
                candidates[category.name] = rank[0]
            if rank > best:
                selected, best = category.name, rank
        return selected, None, best[0]
