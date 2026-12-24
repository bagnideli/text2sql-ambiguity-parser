"""Проверки устойчивости назначения на вымышленных семьях и временном хранилище."""

import json
import sys
from collections import Counter

import pytest
from fastapi.testclient import TestClient

from ambiguity_parser.baselines.linear.corpus_snapshot import (
    CorpusSnapshot,
    capture_approved_snapshot,
)
from ambiguity_parser.corpus.models import Family, Reference, Review
from ambiguity_parser.corpus.splits.cli import main
from ambiguity_parser.corpus.splits.grouping import group_related_families
from ambiguity_parser.corpus.splits.models import SplitPlan
from ambiguity_parser.corpus.splits.service import export_selection, inspect_splits
from ambiguity_parser.corpus.splits.storage import read_plan
from ambiguity_parser.corpus.storage import ConflictError
from ambiguity_parser.review_app.app import create_app


def add_families(store, record, ids):
    """Добавить принятые примеры с общей DDL и разными запросами."""
    with store.locked():
        corpus = store.load()
        for i in ids:
            if i != 1:
                corpus.families.append(Family(family_id=i, description=f"Заказы {i}"))
            item = record.model_copy(deep=True)
            item.family_id = item.record_id = i
            item.input.query += f" по филиалу {i}"
            item.metadata.status = "approved"
            item.metadata.reviews = [
                Review(
                    reviewer="QA",
                    reviewer_type="human" if i % 2 else "llm",
                    reviewed_at="2026-11-03T12:00:00+03:00",
                    decision="approved",
                    comment="Проверено",
                )
            ]
            corpus.records.append(item)
        store.commit(corpus)


@pytest.fixture
def store(service, record):
    add_families(service.store, record, range(1, 19))
    return service.store


def apply(store):
    preview = inspect_splits(store, preview=True)
    return inspect_splits(store, preview=True, confirm=preview["confirmation"])


def test_preview_is_repeatable_and_assignment_is_incremental(store, record):
    before, original = store.read()
    first = inspect_splits(store, preview=True)
    assert first == inspect_splits(store, preview=True)
    assert not (store.paths.corpus / "splits.json").exists()
    assert first["groups"] == 18
    assert first["after"]["overlap"] == 1
    assert Counter(first["proposed"]["assignments"].values()) == {
        "train": 14,
        "test": 2,
        "validation": 2,
    }
    assert apply(store)["saved"]
    assert store.read() == (before, original)
    with pytest.raises(ConflictError):
        inspect_splits(store, preview=True, confirm=first["confirmation"])
    saved = read_plan(store)
    assert saved.assignments
    with pytest.raises(ValueError, match="seed"):
        inspect_splits(store, preview=True, seed=12)
    add_families(store, record, range(19, 28))
    with pytest.raises(ValueError, match="распределите"):
        capture_approved_snapshot(store)
    preview = inspect_splits(store, preview=True)
    with store.locked():
        corpus = store.load()
        corpus.records[-1].input = corpus.records[0].input
        store.commit(corpus)
    with pytest.raises(ConflictError):
        inspect_splits(store, preview=True, confirm=preview["confirmation"])
    assert read_plan(store) == saved
    apply(store)
    final = read_plan(store)
    assert final.assignments.items() >= saved.assignments.items()
    assert final.assignments[27] == saved.assignments[1]


def test_cross_split_link_blocks_preview_export_and_training(store):
    apply(store)
    plan = read_plan(store)
    left, right = [
        next(k for k, v in plan.assignments.items() if v == part) for part in ("test", "train")
    ]
    with store.locked():
        corpus = store.load()
        corpus.records[right - 1].input = corpus.records[left - 1].input
        store.commit(corpus)
    for operation in (
        lambda: inspect_splits(store, preview=True),
        lambda: export_selection(store, "train"),
        lambda: capture_approved_snapshot(store),
    ):
        with pytest.raises(ValueError, match="разные выборки"):
            operation()
    assert read_plan(store) == plan


def test_confirmed_reference_and_duplicate_input_connect_transitively(store):
    corpus, _ = store.read()
    ref = Reference.model_validate(
        {
            "ref_id": 1,
            "source_id": "demo",
            "file": "tasks.json",
            "locator": {"kind": "index", "value": 2},
            "relation_status": "confirmed",
            "note": "Задание",
        }
    )
    for family in corpus.families[:2]:
        family.references = [ref]
    corpus.families[2].references = [ref.model_copy(update={"relation_status": "candidate"})]
    corpus.records[3].input = corpus.records[1].input
    groups = group_related_families(corpus)
    assert groups[1] == groups[2] == groups[4] != groups[3]


def test_snapshot_development_reviewers_and_no_test(store, tmp_path):
    apply(store)
    plan = read_plan(store)
    human = capture_approved_snapshot(store, reviewer="human")
    llm = capture_approved_snapshot(store, reviewer="llm")
    assert human.examples and llm.examples
    both = capture_approved_snapshot(store)
    assert len(both.examples) == len(human.examples) + len(llm.examples) == 16
    assert all(r.record_id % 2 == 1 for r in human.examples)
    assert all(r.record_id % 2 == 0 for r in llm.examples)
    assert all(plan.assignments[r.family_id] != "test" for r in both.examples)
    snapshot = tmp_path / "dev.json"
    both.write(snapshot)
    restored = CorpusSnapshot.read(snapshot)
    assert restored == both
    restored.check_development()
    assert restored.split_plan is not None
    restored.split_plan.assignments[restored.examples[0].family_id] = "test"
    with pytest.raises(ValueError, match="Development"):
        restored.check_development()
    with pytest.raises(ValueError, match="распределением"):
        CorpusSnapshot("old", both.examples).check_development()


def test_pending_review_prevents_assignment_and_revision_inherits_split(store, service):
    apply(store)
    corpus, token = store.read()
    plan = read_plan(store)
    item = next(r for r in corpus.latest() if plan.assignments[r.family_id] == "train")
    item.metadata.status = "ready_for_review"
    approval = item.metadata.reviews.pop()
    item.revision += 1
    item.input.query += " за год"
    service.save_record(item, token)
    with pytest.raises(ValueError, match="ревью"):
        inspect_splits(store, preview=True)
    assert len(capture_approved_snapshot(store).examples) == 15
    service.review(item.record_id, item.revision, approval, store.read()[1])
    snap = capture_approved_snapshot(store)
    assert snap.split_plan == plan
    assert next(r for r in snap.examples if r.record_id == item.record_id).revision == 2


def test_invalid_manifest_is_not_replaced(store):
    path = store.paths.corpus / "splits.json"
    path.write_text('{"assignments":{"3":"other"}}', encoding="utf-8")
    previous = path.read_bytes()
    with pytest.raises(ValueError):
        apply(store)
    assert path.read_bytes() == previous
    path.write_text(SplitPlan(assignments={999: "test"}).model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="неизвестное"):
        inspect_splits(store)


def test_cli_preview_apply_and_export(store, monkeypatch, capsys, tmp_path):
    def run(*args):
        monkeypatch.setattr(sys, "argv", ["corpus-splits", "--project-root", str(tmp_path), *args])
        main()
        return capsys.readouterr().out

    preview = json.loads(run("preview", "--seed", "3"))
    assert json.loads(run("apply", "--seed", "3", "--confirm", preview["confirmation"]))["saved"]
    assert json.loads(run("status"))["plan"]["seed"] == 3
    target = tmp_path / "train.jsonl"
    run("export", "train", "--output", str(target))
    assert len(target.read_text("utf-8").splitlines()) == 14
    with pytest.raises(SystemExit):
        run("export", "test", "--output", str(target))
    assert len(target.read_text("utf-8").splitlines()) == 14


def test_http_preview_conflict_backup_and_filtered_exports(store, tmp_path):
    app = create_app(tmp_path, store.paths.corpus)
    with TestClient(app) as client:
        preview = client.get("/api/splits?preview=true").json()
        body = {"confirmation": preview["confirmation"]}
        assert client.post("/api/splits", json=body).status_code == 403
        client.headers["X-Corpus-Token"] = app.state.csrf_token
        assert client.post("/api/splits", json=body).status_code == 200
        assert client.post("/api/splits", json=body).status_code == 409
        assert client.get("/api/splits").json()["unassigned"] == []
        assert client.get("/api/backup").json()["splits"] == preview["proposed"]
        for name, n in (("train", 14), ("validation", 2), ("test", 2), ("development", 16)):
            content = client.get(f"/api/splits/export?selection={name}").text
            rows = [json.loads(line) for line in content.splitlines()]
            assert len(rows) == n and set(rows[0]) == {"input", "target"}
        assert client.get("/api/splits/export?selection=bad").status_code == 422
        assert client.get("/api/state").json()["stats"]["unique_ddl"] == 1


def test_distribution_balances_classes_context_and_retains_contrast_pairs(store):
    """Два варианта одного запроса вместе влияют на распределение и сводку."""
    with store.locked():
        corpus = store.load()
        for row in corpus.latest():
            resolved = row.model_copy(deep=True)
            resolved.record_id += 18
            resolved.input.context = ["Недавние заказы оформлены в течение семи дней."]
            resolved.target = []
            resolved.metadata.annotation_notes.items = []
            resolved.metadata.annotation_notes.clear_rationale = "Период задан."
            corpus.records.append(resolved)
        store.commit(corpus)
    summary = apply(store)["after"]["parts"]
    for part in ("train", "validation", "test"):
        counts = summary[part]
        assert counts["families"] * 2 == counts["records"]
        assert counts["effect/полное разрешение"] == counts["context"] == counts["clear"]
        assert counts["class/semantic_ambiguity"] == counts["families"]


def test_on_disk_failure_preserves_split_and_corpus(store, record, monkeypatch):
    """Сбой атомарной замены оставляет старую версию и все редакции целыми."""
    apply(store)
    old = read_plan(store)
    add_families(store, record, [19])
    before = store.read()

    def fail(*args):
        raise OSError("Имитируем сбой файловой системы")

    monkeypatch.setattr("ambiguity_parser.corpus.storage.os.replace", fail)
    with pytest.raises(OSError, match="Имитируем"):
        apply(store)
    assert read_plan(store) == old
    assert store.read() == before
    assert not list(store.paths.corpus.glob(".splits.json.*.tmp"))
