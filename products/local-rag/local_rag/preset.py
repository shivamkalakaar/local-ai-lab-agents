"""Industry presets. A preset fixes the index-time settings (parser, units, chunks, summary prompt) and the
query-time settings (routing, k, reranker, support threshold, answer prompt), the interface copy, and the record of
how the values were chosen. Presets live in local_rag/presets/<name>.toml; command-line flags override query-time
values, and the index manifest records the preset it was built with."""
import copy
import hashlib
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parent / "presets"
NAMES = ("general", "legal", "finance")
STATUSES = ("selected", "carried over", "not yet selected")


def choice(*values):
    def check(value):
        if value not in values:
            raise ValueError(f"expected one of {', '.join(map(str, values))}")
    return check


def number(kind, low, high):
    def check(value):
        if type(value) is not kind and not (kind is float and type(value) is int):
            raise ValueError(f"expected {kind.__name__}")
        if not low <= value <= high:
            raise ValueError(f"expected a value in [{low}, {high}]")
    return check


def boolean(value):
    if type(value) is not bool:
        raise ValueError("expected true or false")


def text(value):
    if not isinstance(value, str):
        raise ValueError("expected a string")


def strings(value):
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError("expected a list of strings")


def patterns(value):
    if not isinstance(value, list) or not all(isinstance(p, str) and p for p in value) or len(value) > 6:
        raise ValueError("expected a list of at most six regular expressions")
    for p in value:
        re.compile(p)


INDEX = dict(parser=choice("text", "auto", "docling", "fallback"), splitter=choice("nupunkt"), table_rows=boolean,
             max_unit_chars=number(int, 0, 20000), chunk_size=number(int, 100, 8000), section_patterns=patterns,
             summary_prompt=text, summary_revision=text, summary_prompt_sha256=text)
QUERY = dict(router=choice("prefix", "entity", "none"), route_min_score=number(float, 0, 1),
             route_min_margin=number(float, 0, 1), mode=choice("pipeline", "agent"), k=number(int, 1, 100),
             rerank=boolean, threshold=number(float, 0, 1), answer_prompt=choice("legal-v1", "general-v1"),
             computed_claims=boolean, compute_tolerance=number(float, 0, .1))
COPY = dict(title=text, description=text, documents=text, search_placeholder=text, answer_placeholder=text,
            status=text)
PROVENANCE = dict(status=choice(*STATUSES), selected_on=text, dev_file=text, dev_sha256=text, date=text,
                  report=text, placeholders=strings)
SECTIONS = dict(index=INDEX, query=QUERY, copy=COPY, provenance=PROVENANCE)
FLOATS = {"route_min_score", "route_min_margin", "threshold", "compute_tolerance"}


def prompt_digest(prompt):
    return hashlib.sha256(prompt.encode()).hexdigest()


class Preset:
    def __init__(self, data, source="preset"):
        self.data = copy.deepcopy(data)
        self.overrides = {}
        self.validate(source)

    def validate(self, source):
        unknown = set(self.data) - {"name", *SECTIONS}
        if unknown or not isinstance(self.data.get("name"), str):
            raise ValueError(f"{source}: needs a name and only the sections {', '.join(SECTIONS)}")
        for section, fields in SECTIONS.items():
            values = self.data.get(section)
            if not isinstance(values, dict) or set(values) != set(fields):
                missing = sorted(set(fields) - set(values or {}))
                extra = sorted(set(values or {}) - set(fields))
                raise ValueError(f"{source} [{section}]: missing {missing}, unknown {extra}")
            for key, check in fields.items():
                try:
                    check(values[key])
                except (ValueError, re.error) as error:
                    raise ValueError(f"{source} [{section}] {key}: {error}") from None
        index = self.data["index"]
        # The summary cache is keyed by the revision, so a changed prompt must come with a new revision.
        if prompt_digest(index["summary_prompt"]) != index["summary_prompt_sha256"]:
            raise ValueError(f"{source}: summary_prompt changed; set a new summary_revision and "
                             "summary_prompt_sha256 (the SHA-256 of the prompt)")
        unknown = set(self.data["provenance"]["placeholders"]) - set(INDEX) - set(QUERY)
        if unknown:
            raise ValueError(f"{source}: unknown placeholder fields {sorted(unknown)}")

    @property
    def name(self):
        return self.data["name"]

    @property
    def index(self):
        return self.data["index"]

    @property
    def query(self):
        return self.data["query"]

    @property
    def copy(self):
        return self.data["copy"]

    @property
    def provenance(self):
        return self.data["provenance"]

    def override(self, **values):
        """A copy with query-time values replaced. None leaves a value unchanged. Overrides are recorded."""
        result = Preset(self.data, self.name)
        result.overrides = dict(self.overrides)
        for key, value in values.items():
            if value is None:
                continue
            if key not in QUERY:
                raise ValueError(f"{key} is not a query-time setting")
            if key in FLOATS and type(value) is int:
                value = float(value)
            result.data["query"][key] = value
            if value != self.query[key]:
                result.overrides[key] = value
        result.validate(self.name + " with overrides")
        return result

    def manifest(self):
        """What an index records about the preset it was built with."""
        return dict(name=self.name, index=dict(self.index), status=self.provenance["status"],
                    placeholders=list(self.provenance["placeholders"]))

    def config(self):
        """What the server reports about the preset it serves."""
        return dict(name=self.name, query=dict(self.query), copy=dict(self.copy), provenance=dict(self.provenance),
                    overrides=dict(self.overrides))


def load(name_or_path):
    """A preset by name (general, legal, finance) or from a TOML file."""
    path = Path(name_or_path)
    if str(name_or_path) in NAMES:
        path = ROOT / f"{name_or_path}.toml"
    elif path.suffix != ".toml" or not path.is_file():
        raise ValueError(f"Unknown preset {name_or_path!r}; choose {', '.join(NAMES)} or give a .toml file")
    with path.open("rb") as f:
        return Preset(tomllib.load(f), path.name)
