"""Установка и инференс на компактных локальных файлах без загрузки внешних весов."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from ambiguity_parser.corpus.export import VisibleInput
from ambiguity_parser.inference.catalog import Artifact, Catalog, ModelSpec, read_catalog
from ambiguity_parser.inference.install import install
from ambiguity_parser.inference.runtime import InferenceError, Registry

ITEM = VisibleInput(query="Покажи заказы.", ddl="CREATE TABLE orders (id INT)", context=[])


class LocalStub:
    """Предиктор без внешних зависимостей для счётчика загрузок."""

    device = "cpu"

    def predict(self, item: VisibleInput) -> object:
        return []


def spec() -> ModelSpec:
    """Задать контрольную сумму для вымышленного содержимого."""
    artifact = Artifact(
        path="weights.bin",
        url="https://example.org/weights.bin",
        sha256=hashlib.sha256(b"good").hexdigest(),
        size=4,
    )
    return ModelSpec(
        id="tiny",
        adapter="stub",
        display_name="Example",
        version="1.0.0",
        description="Fixture",
        files=(artifact,),
    )


def test_catalog_is_packaged_and_ids_are_checked():
    catalog = read_catalog()
    assert catalog.default_model == "linear_baseline"
    with pytest.raises(ValidationError):
        Catalog(models=(spec(), spec()), default_model="tiny")
    with pytest.raises(ValidationError):
        Catalog(models=(spec(),), default_model="wrong")
    with pytest.raises(ValidationError):
        Artifact.model_validate({**spec().files[0].model_dump(), "path": "../escape.bin"})


def test_installer_is_offline_idempotent_and_rejects_bad_files(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    dest = tmp_path / "storage"
    model = spec()
    weights = model.directory(dest) / "weights.bin"
    with patch("ambiguity_parser.inference.install.urlopen", side_effect=AssertionError):
        with pytest.raises(ValueError, match="отсутствует"):
            install(model, dest, source, offline=True)
        for data in (b"oops", b"toolong", b"x"):
            (source / "weights.bin").write_bytes(data)
            with pytest.raises(ValueError):
                install(model, dest, source, offline=True)
            assert not weights.exists()
        (source / "weights.bin").write_bytes(b"good")
        install(model, dest, source, offline=True)
        before = weights.stat()
        install(model, dest)
        assert weights.stat().st_mtime_ns == before.st_mtime_ns
        assert weights.read_bytes() == b"good"


def test_first_call_lazy_integrity_and_concurrent_loading(tmp_path):
    config = spec()
    file = tmp_path / "weights.bin"
    loaded: list[Path] = []

    def load(directory: Path) -> LocalStub:
        loaded.append(directory)
        return LocalStub()

    registry = Registry(Catalog(models=(config,), default_model="tiny"), tmp_path, {"stub": load})
    model = registry.resolve()
    assert model.device is None and model.status == "not_installed"
    with pytest.raises(InferenceError) as error:
        model.predict(ITEM)
    assert error.value.code == "model_not_installed"
    file.write_bytes(b"good")
    install(config, tmp_path, tmp_path, offline=True)
    assert model.status == "installed" and not loaded
    (config.directory(tmp_path) / file.name).write_bytes(b"oops")
    with pytest.raises(InferenceError) as error:
        model.predict(ITEM)
    assert error.value.code == "integrity_error" and not loaded
    install(config, tmp_path, tmp_path, offline=True)
    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(model.predict, [ITEM] * 12))
    assert all(r.findings == [] for r in results)
    assert loaded == [config.directory(tmp_path)]
    assert model.device == "cpu" and model.status == "loaded"


def test_real_local_model_if_installed():
    """Проверить настоящий комплект по явному пути, не используя данные корпуса."""
    import os

    from ambiguity_parser.inference.linear import LinearPredictor

    location = os.environ.get("TEST_MODEL_STORAGE")
    if not location:
        pytest.skip("Не задан TEST_MODEL_STORAGE.")
    registry = Registry(read_catalog(), Path(location), {"linear": LinearPredictor})
    model = registry.resolve()
    sample = VisibleInput(
        query="Покажи пожилых сотрудников.",
        ddl="CREATE TABLE staff (id INTEGER PRIMARY KEY, age INTEGER, salary REAL, name TEXT);",
        context=[],
    )
    assert model.status == "installed"
    result = model.predict(sample)
    assert [(f.type, f.text) for f in result.findings] == [("semantic_ambiguity", "пожилых")]
    assert model.status == "loaded"
    sample["query"] = "Выведи имена сотрудников старше 60 лет."
    assert model.predict(sample).findings == []
