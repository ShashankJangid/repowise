"""Files whose loops an edit to a model moves, in files the edit does not touch.

A loop over a model's rows is judged by the model's relations, its manager and the size
of its table, all declared elsewhere. An update therefore compares the models as the last
index read them with the models now, and names the files that spell one that moved.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from repowise.core.workspace.sqlalchemy_models import DECLARES_RE, MAY_DECLARE_RE

from ..source_reader import SourceReader
from .lazy_load import _ITER_HINTS
from .orm_models import _MANAGER_HINTS, _RELATION_HINTS, ModelIndex, build_model_index
from .table_scale import table_scales
from .taken_names import TakenNames, bound_names, read_tree


def files_of_moved_models(
    parsed_files: Iterable[Any],
    changes: Iterable[tuple[str | None, str | None]],
    read_source: SourceReader,
    read_old: Callable[[list[str]], Mapping[str, bytes] | None],
    *,
    unsure: Collection[str] = (),
) -> set[str]:
    """Python files that read a model whose relations, manager or table size *changes*
    (each file's path before and after) moved.

    A changed file counts when it declares other models, or when a name it passes on (a class,
    an import, ``Base = ...``) stands for something else and a base class, a model or a loop
    over rows takes it from there.

    *read_old* gives the text of the paths before. Without it, or when an *unsure* path of
    models may have been read in another version, every file that loops over rows counts.

    Ceiling: a constant another module gives a model (``lazy=MODE``) is not followed, nor a
    model that an uncommitted edit put into a file without one and that is gone again.
    """
    parsed = [pf for pf in parsed_files if pf.file_info.language == "python"]
    # Each side on its own: a rename into Python is an addition, one out of it a deletion.
    pairs = [
        (old, new) for old, new in ((_python(old), _python(new)) for old, new in changes) if old or new
    ]
    if not pairs:
        return set()
    olds = [old for old, _ in pairs if old]
    before = read_old(olds) if olds else {}
    sides = _sides(parsed, pairs, before or {}, read_source, unsure)
    models: set[str] | None = None
    if before is None or any(side.unsure and side.may_have_declared() for side in sides):
        tables = set(table_scales(build_model_index(parsed, read_source)).scale)
    else:
        models, tables = _moved(parsed, sides, read_source)
    return set(_readers(parsed, read_source, models, tables)) - {side.new for side in sides}


def _python(path: str | None) -> str | None:
    return path if path and path.endswith((".py", ".pyi")) else None


@dataclass(frozen=True)
class _Sides:
    """A changed file before and after: its paths and texts."""

    old: str | None
    new: str | None
    was: bytes | None
    now: bytes | None
    #: The index may hold neither of the texts.
    unsure: bool = False

    def may_have_declared(self) -> bool:
        """Whether a third version of the file could: a model lost its relation, or the file."""
        texts = [text for text in (self.was, self.now) if text is not None]
        return not texts or self.declares() or any(map(_MODEL_CLASS_RE.search, texts))

    def declares(self) -> bool:
        return _may_declare(self.was) or _may_declare(self.now)

    def same_models(self) -> bool:
        return self.old == self.new and _declared(self.was) == _declared(self.now)


def _sides(
    parsed: list[Any],
    pairs: list[tuple[str | None, str | None]],
    before: Mapping[str, bytes],
    read_source: SourceReader,
    unsure: Collection[str],
) -> list[_Sides]:
    at = {pf.file_info.path: pf.file_info.abs_path for pf in parsed}
    after = {new: read_source(at[new]) for _, new in pairs if new in at}
    return [
        _Sides(old, new, before.get(old or ""), after.get(new or ""), old in unsure or new in unsure)
        for old, new in pairs
    ]


def _moved(
    parsed: list[Any], sides: list[_Sides], read_source: SourceReader
) -> tuple[set[str], set[str]]:
    """The models and the tables that moved between the two sides, by name."""
    declared = any(side.declares() and not side.same_models() for side in sides)
    passed_on = _passed_on(parsed, sides, read_source)
    if not declared and not passed_on:
        return set(), set()
    changed = {side.new for side in sides}
    before = {side.old: side.was for side in sides if side.old and side.was is not None}
    untouched = [pf for pf in parsed if pf.file_info.path not in changed]
    was = build_model_index([*map(_old_file, before), *untouched], _reader(before, read_source))
    now = build_model_index(parsed, read_source)
    models, tables = _moved_names(was, now)
    return models | passed_on, tables


def _passed_on(parsed: list[Any], sides: list[_Sides], read_source: SourceReader) -> set[str]:
    """The names that stand for another SQLAlchemy model now, or for another base of one.
    Django relations are read by class name wherever it is spelled."""
    moved = [
        ({side.old, side.new} - {None}, names, bound_names(side.was) | bound_names(side.now))
        for side in sides
        if (names := _moved_bindings(side))
    ]
    if not moved:
        return set()
    texts = {pf.file_info.path: read_source(pf.file_info.abs_path) or b"" for pf in parsed}
    if not any(map(_has_table, texts.values())):
        return set()
    taken = TakenNames(texts)
    found: set[str] = set()
    for paths, names, bound in moved:
        # A class of a file without tables maps none. An import or an alias may be a model.
        aliases = {name for name, what in bound.items() if not what.startswith("class ")}
        matters, called = False, set(names)
        for taker, on, under in taken.follow(paths, names, aliases):
            called |= on.keys()
            text, model = texts[taker], any(on.values())
            matters |= (under or model) and _may_declare(text)
            matters |= model and any(hint in text for hint in _ITER_HINTS)
        if matters:
            found |= called
    return found


def _moved_bindings(side: _Sides) -> set[str]:
    """The names other files may take from *side* that stand for something else now."""
    was, now = bound_names(side.was), bound_names(side.now)
    names = was.keys() | now.keys()
    if side.old != side.new:
        return names
    moved = {name for name in names if was.get(name) != now.get(name)}
    # A class under a moved base, or an alias of one, moved with it.
    while under := {n for n, what in now.items() if n not in moved and moved & set(what.split())}:
        moved |= under
    return moved


def _has_table(text: bytes) -> bool:
    return (b"__tablename__" in text or b"Table" in text) and bool(
        DECLARES_RE.search(text.decode("utf-8", "replace"))
    )


def _declared(source: bytes | None) -> str | None:
    """What a file says of its models, without the code that runs. Text that does not
    parse equals only itself."""
    if source is None:
        return None
    tree = read_tree(source)
    if tree is None:
        return source.decode("utf-8", "replace")
    says = _declaring_methods(tree)
    for node in ast.walk(tree):
        if isinstance(node, _FUNCTIONS) and id(node) not in says:
            # A model made in a function is a model all the same.
            node.body = [inner for inner in ast.walk(node) if isinstance(inner, ast.ClassDef)]
    # A constant no declaration here reads (``lazy=MODE`` does) says nothing.
    read = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    tree.body = [stmt for stmt in tree.body if not _is_constant(stmt) or read & _targets(stmt)]
    return ast.dump(tree)


def _declaring_methods(tree: ast.Module) -> set[int]:
    """``get_queryset`` says what a manager loads, a decorated method may declare a column."""
    return {
        id(node)
        for cls in ast.walk(tree)
        if isinstance(cls, ast.ClassDef)
        for node in cls.body
        if isinstance(node, _FUNCTIONS) and (node.name == "get_queryset" or node.decorator_list)
    }


def _is_constant(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant)


def _targets(stmt: Any) -> set[str | None]:
    return {getattr(target, "id", None) for target in stmt.targets}


def _may_declare(source: bytes | None) -> bool:
    return source is not None and (
        any(hint in source for hint in (*_RELATION_HINTS, *_MANAGER_HINTS))
        or bool(MAY_DECLARE_RE.search(source.decode("utf-8", "replace")))
    )


#: A class that is a model, though it declares no relation, or the base of the models.
_MODEL_CLASS_RE = re.compile(
    rb"^\s*class\s+\w+\([^)]*\b(?:Model|\w*Base)\b|\bdeclarative_base\(", re.MULTILINE
)

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_OLD = "before::"


def _old_file(path: str) -> Any:
    info = SimpleNamespace(path=path, abs_path=_OLD + path, language="python")
    return SimpleNamespace(file_info=info)


def _reader(before: Mapping[str, bytes], read_source: SourceReader) -> SourceReader:
    def read(abs_path: str) -> bytes | None:
        if abs_path.startswith(_OLD):
            return before.get(abs_path.removeprefix(_OLD))
        return read_source(abs_path)

    return read


def _relations(index: ModelIndex) -> dict[str, tuple]:
    """By model name, all that a loop over its rows is judged by."""
    found: dict[str, list] = {}
    for name in index.models:
        # A loop over a model without a relation has nothing to load, whatever its manager.
        relations = index.relations.get(name)
        if relations:
            found.setdefault(name, []).append((relations, name in index.custom_managers))
    for key, model in sorted(index.sqlalchemy.by_key.items()) if index.sqlalchemy else ():
        if model.mapped:
            found.setdefault(model.name, []).append((key, index.sqlalchemy_relations(key)))
    return {name: tuple(says) for name, says in found.items()}


def _moved_names(was: ModelIndex, now: ModelIndex) -> tuple[set[str], set[str]]:
    """The models with other relations, and the tables of another size."""
    old, new = _relations(was), _relations(now)
    models = {name for name in old.keys() | new.keys() if old.get(name) != new.get(name)}
    sizes, wide = table_scales(was).scale, table_scales(now).scale
    absent = object()
    tables = {
        name
        for name in sizes.keys() | wide.keys()
        if sizes.get(name, absent) != wide.get(name, absent)
    }
    return models, tables


def _readers(
    parsed: list[Any], read_source: SourceReader, models: set[str] | None, tables: set[str]
) -> Iterator[str]:
    """The files that loop over rows of *models* (``None``: of any), or spell a table."""
    spells_model = re.compile(b"") if models is None else _spells(models)
    spells_table = _spells(tables, re.IGNORECASE)
    for pf in parsed if models is None or models or tables else ():
        source = read_source(pf.file_info.abs_path)
        if source is not None and (
            (spells_model.search(source) and any(hint in source for hint in _ITER_HINTS))
            or spells_table.search(source)
        ):
            yield pf.file_info.path


def _spells(names: set[str], flags: int = 0) -> re.Pattern[bytes]:
    any_of = "|".join(sorted(map(re.escape, names)))
    # ``$.`` matches nothing: no name is spelled.
    return re.compile(rf"\b(?:{any_of})\b".encode() if names else rb"$.", flags)
