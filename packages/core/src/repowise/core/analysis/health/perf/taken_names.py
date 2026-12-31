"""Which files take a name from a Python module, through any number of modules between."""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from pathlib import PurePosixPath
from typing import NamedTuple

from repowise.core.pyparse import parse_python


def read_tree(source: bytes | None) -> ast.Module | None:
    try:
        return parse_python((source or b"").decode("utf-8", "replace"))
    except (SyntaxError, ValueError, RecursionError):
        return None


def bound_names(source: bytes | None) -> dict[str, str]:
    """What each class, import and ``Base = ...`` of a module stands for: the kind, the
    expression without spaces, then the names in it."""
    tree = read_tree(source) if source else None
    found: dict[str, str] = {}
    todo: list[ast.AST] = list(tree.body) if tree else []
    while todo:
        node = todo.pop()
        if isinstance(node, ast.ClassDef):
            found[node.name] = f"class {_says(*node.bases)}"
        elif isinstance(node, ast.ImportFrom):
            source_name = f"{'.' * node.level}{node.module or ''}"
            for alias in node.names:
                found[alias.asname or alias.name] = f"import {source_name}:{alias.name}"
        elif isinstance(node, ast.Assign) and isinstance(node.value, _MAY_BE_A_CLASS):
            kind = "class" if isinstance(node.value, ast.Call) else "alias"
            says = f"{kind} {_says(node.value)}"
            found |= {t.id: says for t in node.targets if isinstance(t, ast.Name)}
        elif isinstance(node, ast.If | ast.Try | ast.ExceptHandler):
            todo.extend(ast.iter_child_nodes(node))
    return found


_MAY_BE_A_CLASS = (ast.Name, ast.Attribute, ast.Call)


def _says(*exprs: ast.expr) -> str:
    names = [n.id for expr in exprs for n in ast.walk(expr) if isinstance(n, ast.Name)]
    return " ".join([*(ast.dump(expr).replace(" ", "") for expr in exprs), *names])


class _Import(NamedTuple):
    module: str  # the last part of ``from <module>``, empty when there is none
    name: str
    alias: str


class TakenNames:
    """Imports found by the last part of a module's name: one too many costs a look, and
    no path of the repository has to be resolved."""

    def __init__(self, texts: Mapping[str, bytes]) -> None:
        self._texts = texts
        self._spelling: dict[str, set[str]] = {}
        self._read: dict[str, tuple[list[_Import], list[tuple[str, set[str | None]]]]] = {}

    def follow(
        self, paths: set[str], names: set[str], aliases: set[str]
    ) -> Iterator[tuple[str, dict[str, bool], bool]]:
        """Each file that takes one of *names* from the module at *paths*, at once or through
        others: what it calls them, with whether each is one of *aliases*, and whether it
        has a class under one."""
        todo = [(path, names) for path in paths]
        aliased = set(aliases)
        done: set[tuple[str, str]] = set()
        while todo:
            path, wanted = todo.pop()
            for taker in self._spelling_any(wanted) - paths:
                took = self._taken(taker, path, wanted)
                if not took:
                    continue
                on = {alias: name in aliased for alias, name in took.items()}
                aliased |= {alias for alias, passed in on.items() if passed}
                under = {name for name, bases in self._uses(taker)[1] if took.keys() & bases}
                yield taker, on, bool(under)
                fresh = {name for name in took.keys() | under if (taker, name) not in done}
                done |= {(taker, name) for name in fresh}
                if fresh:
                    todo.append((taker, fresh))

    def _spelling_any(self, names: set[str]) -> set[str]:
        for name in names - self._spelling.keys():
            word = name.encode()
            self._spelling[name] = {path for path, text in self._texts.items() if word in text}
        return set().union(*(self._spelling[name] for name in names))

    def _taken(self, taker: str, path: str, names: set[str]) -> dict[str, str]:
        """The *names* that *taker* takes from the module at *path*, by what it calls them."""
        module = PurePosixPath(path)
        package = module.parent if module.stem == "__init__" else None
        called = package.name if package else module.stem
        # ``from . import x`` does not spell the package.
        inside = package is not None and package in PurePosixPath(taker).parents
        text = self._texts[taker]
        if not inside and called.encode() not in text:
            return {}
        took: dict[str, str] = {}
        for found in self._uses(taker)[0]:
            took |= _names_of(found, called, inside, names)
        return {alias: name for alias, name in took.items() if alias.encode() in text}

    def _uses(self, path: str) -> tuple[list[_Import], list[tuple[str, set[str | None]]]]:
        """A file's imports, and its classes with their bases."""
        if path not in self._read:
            tree = read_tree(self._texts[path])
            nodes = list(ast.walk(tree)) if tree else []
            self._read[path] = (
                [found for node in nodes for found in _imports(node)],
                [(n.name, set(map(_last, n.bases))) for n in nodes if isinstance(n, ast.ClassDef)],
            )
        return self._read[path]


def _names_of(found: _Import, called: str, inside: bool, names: set[str]) -> dict[str, str]:
    from_it = found.module == called if found.module else inside
    if from_it and found.name in names:
        return {found.alias: found.name}
    if found.name == called or (from_it and found.name == "*"):
        return {name: name for name in names}  # spelled as they are
    return {}


def _imports(node: ast.AST) -> Iterator[_Import]:
    if isinstance(node, ast.Import | ast.ImportFrom):
        module = (getattr(node, "module", None) or "").split(".")[-1]
        for alias in node.names:
            name = alias.name.split(".")[-1]
            yield _Import(module, name, alias.asname or name)


def _last(node: ast.expr) -> str | None:
    return getattr(node, "attr", None) or getattr(node, "id", None)
