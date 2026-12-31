"""A loop over a model nobody edited it for is judged by what the model declares now."""

from __future__ import annotations

import pytest

from .test_update_moved_bars import _UPDATE, _Repo, _shown

_DJANGO = (
    "from django.db import models\n\n\nclass Owner(models.Model):\n"
    "    name = models.CharField(max_length=20)\n\n\n"
    "class Ticket(models.Model):\n    owner = {}\n"
)
_ALCHEMY = (
    "from sqlalchemy import Column, ForeignKey, Integer\n"
    "from sqlalchemy.orm import declarative_base, relationship\n\nBase = declarative_base()\n\n\n"
    "class Owner(Base):\n    __tablename__ = 'owners'\n    id = Column(Integer, primary_key=True)\n\n\n"
    "class Ticket(Base):\n    __tablename__ = 'tickets'\n    id = Column(Integer, primary_key=True)\n"
    "    owner_id = Column(ForeignKey('owners.id'))\n    owner = relationship('Owner', lazy='{}')\n"
)


@pytest.mark.parametrize(
    ("models", "lazy", "plain", "rows"),
    [
        (
            _DJANGO,
            "models.ForeignKey(Owner, on_delete=models.CASCADE)",
            "models.IntegerField()",
            "Ticket.objects.all()",
        ),
        (_ALCHEMY, "select", "joined", "db.query(Ticket).all()"),
    ],
    ids=["django", "sqlalchemy"],
)
def test_a_reader_follows_the_model(tmp_path, monkeypatch, models, lazy, plain, rows) -> None:
    repo = _Repo(tmp_path, monkeypatch)
    repo.commit(
        {
            "crm/__init__.py": "",
            "crm/models.py": models.format(lazy),
            "crm/tickets.py": (
                "from crm.models import Ticket\n\n\ndef owners(db):\n    names = []\n"
                f"    for ticket in {rows}:\n        names.append(ticket.owner.name)\n    return names\n"
            ),
        }
    )
    found = ("lazy_load_in_loop", "crm/tickets.py")
    repo.init()

    for relation, stands in ((plain, False), (lazy, True)):
        different, findings = repo.follow({"crm/models.py": models.format(relation)})
        assert (found in findings) is stands
        assert not different, _shown(different)


_TICKETS = (
    "from {} import Ticket\n\n\ndef owners(db):\n    names = []\n"
    "    for ticket in {}:\n        names.append(ticket.owner.name)\n    return names\n"
)
_AUDITED = (
    "from sqlalchemy.orm import declared_attr, relationship\n\n\nclass Audited:\n"
    "    @declared_attr\n    def owner(cls):\n        return relationship('Owner', lazy='{}')\n"
)
_BASE_OF = (
    "from sqlalchemy.orm import DeclarativeBase\nfrom crm.{} import Audited\n\n\n"
    "class Base(Audited, DeclarativeBase):\n    pass\n"
)
_UNDER_BASE = _ALCHEMY.replace("Base = declarative_base()", "from crm.db import Base").replace(
    "    owner = relationship('Owner', lazy='{}')\n", ""
)


@pytest.mark.parametrize(
    ("files", "edit"),
    [
        (
            {
                "crm/one.py": _AUDITED.format("select"),
                "crm/db.py": "from sqlalchemy.orm import declarative_base\n\nBase = declarative_base()\n",
                "crm/models.py": _UNDER_BASE,
            },
            {"crm/db.py": _BASE_OF.format("one")},
        ),
        (
            {
                "crm/one.py": _AUDITED.format("joined"),
                "crm/two.py": _AUDITED.format("select"),
                "crm/db.py": _BASE_OF.format("one"),
                "crm/models.py": _UNDER_BASE,
            },
            {"crm/db.py": _BASE_OF.format("two")},
        ),
        (
            {
                "crm/old.py": _ALCHEMY.format("joined"),
                "crm/new.py": _ALCHEMY.format("select"),
                "crm/models.py": "from crm.old import Ticket\n",
            },
            {"crm/models.py": "from crm.new import Ticket\n"},
        ),
    ],
    ids=["a-base-becomes-a-class", "a-mixin-from-elsewhere", "another-model-of-the-name"],
)
def test_a_file_without_a_model_decides_what_one_is(tmp_path, monkeypatch, files, edit) -> None:
    repo = _Repo(tmp_path, monkeypatch)
    rows = "db.query(Ticket).all()"
    repo.commit({"crm/__init__.py": "", "crm/tickets.py": _TICKETS.format("crm.models", rows), **files})
    repo.init()
    different, _ = repo.follow(edit)
    assert not different, _shown(different)


_SIZED = (
    "from sqlalchemy import Column, Integer, String\nfrom sqlalchemy.orm import declarative_base\n\n"
    "Base = declarative_base()\n\n\n"
    "class File(Base):\n    __tablename__ = 'files'\n    id = Column(Integer, primary_key=True)\n"
    "    file_path = Column(String)\n\n\n"
    "class Team(Base):\n    __tablename__ = 'teams'\n    id = Column(Integer, primary_key=True)\n"
    "    url = Column(String)\n{}"
)


def test_a_reader_follows_the_size_of_the_table(tmp_path, monkeypatch) -> None:
    repo = _Repo(tmp_path, monkeypatch)
    reader = (
        "import requests\nfrom crm.models import Team\n\n\ndef call(db):\n"
        "    for team in db.query(Team).all():\n        requests.get(team.url)\n"
    )
    repo.commit({"crm/__init__.py": "", "crm/models.py": _SIZED.format(""), "crm/teams.py": reader})
    repo.init()
    for column in ("    file_path = Column(String)\n", ""):
        different, _ = repo.follow({"crm/models.py": _SIZED.format(column)})
        assert not different, _shown(different)


def test_an_uncommitted_relation_that_is_undone_leaves_nothing(tmp_path, monkeypatch) -> None:
    """Neither text of the second update declares the relation the index has read."""
    repo = _Repo(tmp_path, monkeypatch)
    plain = _DJANGO.format("models.IntegerField()")
    reader = _TICKETS.format("crm.models", "Ticket.objects.all()")
    repo.commit({"crm/__init__.py": "", "crm/models.py": plain, "crm/tickets.py": reader})
    repo.init()
    repo.write({"crm/models.py": _DJANGO.format("models.ForeignKey(Owner, on_delete=models.CASCADE)")})
    repo.run(repo.path, (*_UPDATE, "--working-tree"))
    repo.write({"crm/models.py": plain})
    different, _ = repo.follow({"crm/other.py": "A = 1\n"})
    assert not different, _shown(different)
