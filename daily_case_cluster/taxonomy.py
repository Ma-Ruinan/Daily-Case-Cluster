import json
import re
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Category:
    name: str
    priority: tuple[re.Pattern, ...]
    rules: tuple[re.Pattern, ...]
    signals: tuple[re.Pattern, ...]
    exact: re.Pattern | None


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
        self.templates = tuple(
            Template(re.compile(entry["pattern"], re.I), entry["category"], entry.get("kinds", {}))
            for entry in config.get("templates", ())
        )
        self.skills = config.get("skills", {})
        if len({name.casefold() for name in self.names}) != len(self.names):
            raise ValueError("类别名称必须唯一")
        configured = {self.fallback, *(item.category for item in self.templates), *self.skills.values()}
        if configured - set(self.names):
            raise ValueError("请检查兜底类别和模板类别是否已定义")
        for name in self.names:
            if not 1 <= len(name) <= 31 or re.search(r"[\[\]:*?/\\]", name) or (
                name.strip("' ") != name or name.casefold() in {"history", "总览"}
            ):
                raise ValueError(f"无效的 Excel 类别名称：{name!r}")

    def classify(self, body: str, skill: str) -> tuple[str, str | None]:
        """Return the category and a feature override for recognized templates."""
        if skill in self.skills:
            return self.skills[skill], skill
        for template in self.templates:
            if template.pattern.match(body):
                title = next(
                    (name for phrase, name in template.kinds.items() if phrase in body[:240]),
                    None,
                )
                return template.category, title

        for category in self.categories:
            if category.exact and category.exact.fullmatch(body):
                return category.name, None
            if any(pattern.search(body[:160]) for pattern in category.priority):
                return category.name, None

        # Strong action and object patterns count more than topical words.
        focus = body if len(body) <= 760 else body[:540] + "\n" + body[-220:]
        best = (0, 0)
        selected = self.fallback
        for category in self.categories:
            strong = [match.start() for rule in category.rules if (match := rule.search(focus))]
            weak = [match.start() for signal in category.signals if (match := signal.search(focus))]
            if not strong and not weak:
                continue
            first = min(strong or weak)
            proximity = 3 if first < 24 else 1 if first < 120 else 0
            score = (7 if strong else 0) + min(len(strong), 2) + min(len(weak), 2) + proximity
            if (score, -first) > best:
                selected, best = category.name, (score, -first)
        return selected, None
