"""Which files an edit to a model reaches (``perf/model_readers.py``)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from repowise.core.analysis.health.perf import model_readers
from repowise.core.analysis.health.perf.model_readers import files_of_moved_models

_DJANGO = (
    "from django.db import models\n\n\nclass Owner(models.Model):\n    name = models.TextField()\n\n\n"
    "class Ticket(models.Model):\n    owner = {owner}\n\n    def label(self):\n        return {label}\n"
)
_KEY = 'models.ForeignKey(Owner, on_delete=models.CASCADE, related_name="tickets")'
_ALCHEMY = (
    "from db import Base\n\n\nclass Order(Base):\n    __tablename__ = 'orders'\n"
    "    lines = relationship('Line', lazy='{lazy}')\n    {extra}\n\n\n"
    "class Line(Base):\n    __tablename__ = 'lines'\n    order_id = Column(ForeignKey('orders.id'))\n\n\n"
    "class Touched(Base):\n    __tablename__ = 'touched'\n    file_path = Column(String)\n    commit_sha = Column(String)\n"
)
_READERS = {
    "tickets.py": "def owners():\n    return [t.owner for t in Ticket.objects.all()]\n",
    "owners.py": "def tickets():\n    return [o.tickets for o in Owner.objects.all()]\n",
    "urgent.py": "def urgent():\n    return [t.owner for t in UrgentTicket.objects.all()]\n",
    "kinds.py": "from models import Ticket\n\n\nclass UrgentTicket(Ticket):\n    get_queryset = None\n",
    "orders.py": "def lines(db):\n    return [o.lines for o in db.query(Order)]\n",
    "raw.py": "def ids(db):\n    return [r for r in db.execute('SELECT id FROM orders')]\n",
    "names.py": "KIND = 'Ticket'\n",
    "app.ts": "const Ticket = db.query(Order)\n",
}


def _moved(
    before: dict[str, str],
    after: dict[str, str],
    *,
    old_known: bool = True,
    unsure: tuple[str, ...] = (),
    renamed: bool = False,
    **others: str,
) -> set[str]:
    texts = {**_READERS, **{f"{name}.py": text for name, text in others.items()}, **after}
    parsed = [
        SimpleNamespace(
            file_info=SimpleNamespace(
                path=path,
                abs_path=f"/repo/{path}",
                language="python" if path.endswith(".py") else "typescript",
            )
        )
        for path in texts
    ]
    paths = sorted(before.keys() | after.keys())
    changes = [(p if p in before else None, p if p in after else None) for p in paths]
    return files_of_moved_models(
        parsed,
        list(zip(before, after, strict=True)) if renamed else changes,
        lambda path: texts[path.removeprefix("/repo/")].encode(),
        lambda olds: {p: before[p].encode() for p in olds if before[p]} if old_known else None,
        unsure=unsure,
    )


def _django(owner: str = _KEY, label: str = "1") -> dict[str, str]:
    return {"models.py": _DJANGO.format(owner=owner, label=label)}


def _alchemy(lazy: str = "select", extra: str = "note = 1") -> dict[str, str]:
    return {"models.py": _ALCHEMY.format(lazy=lazy, extra=extra)}


# The target gains or loses the accessor, and a subclass elsewhere inherits the field.
_TICKET_READERS = {"tickets.py", "owners.py", "urgent.py"}


def test_a_relation_reaches_the_readers_of_every_model_it_moves() -> None:
    plain = _django("models.IntegerField()")
    assert _moved(_django(), plain) == _TICKET_READERS
    assert _moved(plain, _django()) == _TICKET_READERS


def test_models_that_come_or_go_reach_their_readers() -> None:
    assert _moved(_django(), {}) == _TICKET_READERS
    assert _moved({}, _django()) == _TICKET_READERS


def test_a_rename_into_python_and_out_of_it_is_an_addition_and_a_deletion() -> None:
    text = _django()["models.py"]
    assert _moved({"models.txt": text}, {"models.py": text}, renamed=True) == _TICKET_READERS
    assert _moved({"models.py": text}, {"models.txt": text}, renamed=True) == _TICKET_READERS


def test_a_model_declared_in_a_function_reaches_its_readers() -> None:
    def factory(owner: str) -> dict[str, str]:
        head, ticket = _DJANGO.format(owner=owner, label="1").split("class Ticket")
        inner = f"class Ticket{ticket}".replace("\n", "\n    ").rstrip()
        return {"models.py": f"{head}def make():\n    {inner}\n    return Ticket\n"}

    plain = factory("models.IntegerField()")
    assert _moved(factory(_KEY), plain) == _TICKET_READERS
    assert _moved(plain, factory(_KEY)) == _TICKET_READERS


def test_a_loading_strategy_and_a_table_size_reach_their_readers() -> None:
    assert _moved(_alchemy(), _alchemy(lazy="joined")) == {"orders.py"}
    # Keyed by a file, the table and its child grow with the repository.
    assert _moved(_alchemy(), _alchemy(extra="file_path = Column(String)")) == {
        "orders.py",
        "raw.py",
    }


def test_a_constant_a_relation_reads_moves_its_readers() -> None:
    text = _alchemy()["models.py"].replace("'select'", "MODE")
    before, after = ({"models.py": f"MODE = '{mode}'\n{text}"} for mode in ("select", "joined"))
    assert model_readers._declared(before["models.py"].encode()) != model_readers._declared(
        after["models.py"].encode()
    )


def test_the_file_a_model_moved_from_is_known_by_the_old_text() -> None:
    assert _moved(_django(), {"tables.py": _django()["models.py"]}) == set()


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (_django(), _django(label="2")),
        (_django(), {"models.py": _django()["models.py"] + "PAGE = 20\n"}),
        ({"util.py": "A = 1\n"}, {"util.py": "A = 2\n"}),
        ({"app.ts": "a"}, {"app.ts": "b"}),
    ],
    ids=["a-method", "a-constant", "no-model", "other-language"],
)
def test_an_edit_that_declares_nothing_else_reads_no_other_file(monkeypatch, before, after) -> None:
    monkeypatch.setattr(model_readers, "build_model_index", None)
    assert _moved(before, after) == set()


@pytest.mark.parametrize("how", [{"old_known": False}, {"unsure": ("models.py",)}])
def test_every_loop_over_rows_counts_when_the_old_text_is_unknown(how) -> None:
    # What the models were is not known, so neither is which of them moved.
    for after in (_django(), _django("models.IntegerField()")):
        assert _moved(_django(), after, **how) == {*_TICKET_READERS, "orders.py"}
    assert _moved({"util.py": "A = 1\n"}, {"util.py": "A = 2\n"}, unsure=("util.py",)) == set()


def test_a_model_file_whose_relation_is_in_neither_text_counts_when_it_is_unsure() -> None:
    plain = {"models.py": "class Ticket(models.Model):\n    owner = models.IntegerField()\n"}
    assert _moved(plain, plain, unsure=("models.py",)) == {*_TICKET_READERS, "orders.py"}
    # An uncommitted file that is gone again.
    assert _moved({"gone.py": ""}, {}, unsure=("gone.py",)) == {*_TICKET_READERS, "orders.py"}
    service = {"service.py": "class Refund(BaseMutation):\n    pass\n"}
    assert _moved(service, service, unsure=("service.py",)) == set()


def test_a_base_without_a_model_in_it_moves_the_models_under_it() -> None:
    shared = (
        "class Audited:\n    __abstract__ = True\n    user = relationship('Line', lazy='select')\n"
    )
    plain = "from shared import Audited\n\n\nclass Base(DeclarativeBase):\n    pass\n"
    assert _moved(
        {"db.py": plain},
        {"db.py": plain.replace("(Decl", "(Audited, Decl")},
        shared=shared,
        models=_alchemy()["models.py"],
    ) >= {"orders.py"}


_OLD_AND_NEW = {
    "old": _ALCHEMY.format(lazy="select", extra="note = 1"),
    "new": _ALCHEMY.format(lazy="joined", extra="note = 1"),
}


@pytest.mark.parametrize(
    ("line", "bridge", "reader"),
    [
        ("from {} import Order\n", {}, "from passes import Order\n"),
        ("from {} import Order as Purchase\n", {}, "from passes import Purchase as Order\n"),
        ("from {} import Order\n", {"api": "from passes import Order as Bought\n"}, "from api import Bought\n"),
        ("from {} import Order\n", {}, "import passes\n\nOrder = passes.Order\n"),
    ],
    ids=["same-name", "alias", "two-modules", "by-module"],
)  # fmt: skip
def test_a_module_that_passes_on_another_model_moves_its_readers(line, bridge, reader) -> None:
    loop = "def lines(db):\n    return [o.lines for o in db.query(Order)]\n"
    if "Bought" in reader:
        loop = loop.replace("Order", "Bought")
    assert "mine.py" in _moved(
        {"passes.py": line.format("old")},
        {"passes.py": line.format("new")},
        mine=reader + loop,
        **bridge,
        **_OLD_AND_NEW,
    )


def test_a_base_that_becomes_a_class_and_a_moved_mixin_move_the_models_under_it() -> None:
    shared = "class Audited:\n    user = relationship('Line', lazy='{}')\n"
    base = "from {} import Audited\n\n\nclass Base(Audited, DeclarativeBase):\n    pass\n"
    others = {
        "one": shared.format("select"),
        "two": shared.format("joined"),
        "models": _alchemy()["models.py"],
    }
    made = "Base = declarative_base()\n"
    assert "orders.py" in _moved({"db.py": made}, {"db.py": base.format("one")}, **others)
    assert "orders.py" in _moved(
        {"db.py": base.format("one")}, {"db.py": base.format("two")}, **others
    )


def test_a_model_file_that_moved_reads_its_imports_from_another_place() -> None:
    text = f"from .shared import Audited\n{_alchemy()['models.py']}".replace(
        "Order(Base)", "Order(Audited, Base)"
    )
    shared = "class Audited:\n    user = relationship('Line', lazy='select')\n"
    assert "orders.py" in _moved(
        {"a/models.py": text},
        {"b/models.py": text},
        renamed=True,
        **{"a/shared": shared, "b/shared": "class Audited:\n    pass\n"},
    )


def test_an_import_nobody_takes_from_the_file_builds_no_index(monkeypatch) -> None:
    monkeypatch.setattr(model_readers, "build_model_index", None)
    service = "from {} import Order\n\n\ndef lines(db):\n    return [o.lines for o in db.query(Order)]\n"
    before, after = ({"service.py": service.format(name)} for name in ("old", "new"))
    assert _moved(before, after, uses="from service import lines\n", **_OLD_AND_NEW) == set()


def test_a_package_that_passes_on_another_model_moves_its_readers() -> None:
    models = _alchemy()["models.py"]
    assert _moved(
        {"shop/__init__.py": "from .old import Order\n"},
        {"shop/__init__.py": "from .new import Order\n"},
        old=models,
        new=models.replace("select", "joined"),
        mine=f"from shop import Order\n\n\n{_READERS['orders.py']}",
    ) >= {"mine.py"}
