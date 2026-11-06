"""Единые операции изменения корпуса для интерфейса и программной подготовки.

Каждая операция перечитывает состояние под блокировкой и проверяет ожидаемый
отпечаток перед изменением. HTTP-обработчики не дублируют эти предметные правила.
"""

from typing import Literal

from filelock import FileLock

from .models import Corpus, Diagnostic, Family, Record, Review, Schema, Source
from .paths import rule_filename
from .storage import ConflictError, Store, atomic_write
from .validation import validate


class CorpusValidationError(ValueError):
    """Нарушение обязательных условий с диагностикой для интерфейса и скриптов."""

    def __init__(self, diagnostics: list[Diagnostic]):
        self.diagnostics = diagnostics
        super().__init__("Корпус не прошёл обязательные проверки.")


def ensure_valid(corpus: Corpus, store: Store, *, deep: bool = False) -> list[Diagnostic]:
    """Проверить структуру и инварианты; ошибки блокируют запись, предупреждения возвращаются."""
    # Скрипт может изменить модель после создания, минуя первоначальную проверку.
    # Поэтому перед записью проверяется фактическое содержимое, а не только тип объекта.
    Corpus.model_validate(corpus.model_dump(warnings=False))
    diagnostics = validate(corpus, store.paths, deep=deep)
    if any(item.severity == "error" for item in diagnostics):
        raise CorpusValidationError(diagnostics)
    return diagnostics


class CorpusService:
    """Жизненный цикл записей, реестров и правил без зависимости от веб-интерфейса."""

    def __init__(self, store: Store):
        self.store = store

    def initialize(self, expected: str) -> None:
        """Создать файлы корпуса без сброса данных; правила уже находятся в docs."""
        with self.store.locked():
            self.store.require_token(expected)
            corpus = self.store.load()
            ensure_valid(corpus, self.store)
            self.store.commit(corpus)

    def save_record(self, record: Record, expected: str, review: Review | None = None) -> None:
        """Добавить запись или следующую полную редакцию без наследования старых ревью.

        При переданном review исправление и решение сохраняются одной операцией.
        Прежние редакции не перезаписываются; для простого ревью или смены готовности
        служат отдельные методы без увеличения revision.
        """
        record = Record.model_validate(record.model_dump(warnings=False))
        with self.store.locked():
            self.store.require_token(expected)
            corpus = self.store.load()
            previous = next((r for r in corpus.latest() if r.record_id == record.record_id), None)
            wanted = previous.revision + 1 if previous else 1
            if record.revision != wanted:
                raise ConflictError(f"Новая редакция должна иметь revision={wanted}.")
            if previous and previous.family_id != record.family_id:
                raise ValueError("Исправление не переносит запись в другое семейство.")
            if record.metadata.reviews or record.metadata.status not in {
                "draft",
                "ready_for_review",
            }:
                raise ValueError("Новая редакция начинается без ревью: draft или ready_for_review.")
            if previous:
                # Статус и ревью не считаются новой редакцией содержимого.
                # Сведения подготовки, включая авторство исправлений, считаются.
                before = previous.model_dump(exclude={"revision"})
                after = record.model_dump(exclude={"revision"})
                for content in (before, after):
                    for field in ("status", "reviews"):
                        content["metadata"].pop(field)
                if before == after:
                    raise ValueError(
                        "Содержимое не изменилось. Для смены готовности используйте действие статуса."
                    )
            if review is not None:
                record.metadata.reviews.append(review)
                record.metadata.status = review.decision
            corpus.records.append(record)
            ensure_valid(corpus, self.store)
            self.store.commit(corpus)

    def review(self, record_id: int, revision: int, review: Review, expected: str) -> None:
        """Добавить решение к текущей редакции, сохранив предыдущие проверки этой редакции."""
        with self.store.locked():
            self.store.require_token(expected)
            corpus = self.store.load()
            record = self._current(corpus, record_id, revision)
            record.metadata.reviews.append(review)
            record.metadata.status = review.decision
            ensure_valid(corpus, self.store)
            self.store.commit(corpus)

    def set_status(
        self,
        record_id: int,
        revision: int,
        status: Literal["draft", "ready_for_review"],
        expected: str,
    ) -> None:
        """Изменить готовность без новой редакции; принятие требует отдельного review."""
        with self.store.locked():
            self.store.require_token(expected)
            corpus = self.store.load()
            record = self._current(corpus, record_id, revision)
            record.metadata.status = status
            ensure_valid(corpus, self.store)
            self.store.commit(corpus)

    @staticmethod
    def _current(corpus: Corpus, record_id: int, revision: int) -> Record:
        """Найти актуальную редакцию и запретить изменение старой через устаревшую форму."""
        record = next((r for r in corpus.latest() if r.record_id == record_id), None)
        if record is None:
            raise ValueError("Запись не найдена.")
        if record.revision != revision:
            raise ConflictError("Открыта старая редакция; редактируйте текущую.")
        return record

    def save_registry(self, kind: str, value: dict, expected: str) -> None:
        """Добавить элемент реестра или разрешённое уточнение семейства.

        Схемы и закреплённые источники неизменяемы. В семействе можно добавить ссылки,
        уточнить описание и подтверждение связи, сохранив адреса прежних исходников.
        """
        models = {
            "families": (Family, "family_id"),
            "schemas": (Schema, "schema_id"),
            "sources": (Source, "source_id"),
        }
        if kind not in models:
            raise ValueError("Неизвестный реестр.")
        model, key = models[kind]
        item = model.model_validate(value)
        with self.store.locked():
            self.store.require_token(expected)
            corpus = self.store.load()
            collection = corpus.sources.sources if kind == "sources" else getattr(corpus, kind)
            old = next((row for row in collection if getattr(row, key) == getattr(item, key)), None)
            if old is not None:
                if old == item:
                    return
                if kind != "families":
                    raise ValueError("Схемы и версии источников неизменяемы. Создайте новый ID.")
                old_refs = {ref.ref_id: ref for ref in old.references}
                new_refs = {ref.ref_id: ref for ref in item.references}
                identity_fields = {"note", "relation_status"}
                if any(
                    ref_id not in new_refs
                    or new_refs[ref_id].model_dump(exclude=identity_fields)
                    != ref.model_dump(exclude=identity_fields)
                    for ref_id, ref in old_refs.items()
                ):
                    raise ValueError(
                        "Старые ссылки семейства сохраняются. Добавляйте новые ref_id."
                    )
                collection[collection.index(old)] = item
            else:
                collection.append(item)
            ensure_valid(corpus, self.store, deep=True)
            self.store.commit(corpus)

    def publish_rules(self, version: str, content: str, expected: str) -> None:
        """Создать неизменяемый выпуск в docs/annotation_rules без изменения записей корпуса."""
        if not content.strip():
            raise ValueError("Правила не могут быть пустыми.")
        with self.store.locked():
            path = self.store.paths.rules / rule_filename(version)
            # Разные corpus-dir используют одни правила: блокировка привязана к их папке.
            lock_path = self.store.paths.rules / ".annotation-rules.lock"
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(lock_path, timeout=15):
                self.store.require_token(expected)
                if path.exists():
                    raise ValueError("Выпуск правил уже существует. Укажите новую версию.")
                atomic_write(path, (content.rstrip() + "\n").encode("utf-8"))

    def import_batch(self, batch: Corpus, expected: str, *, preview: bool) -> list[Diagnostic]:
        """Добавить партию без перезаписи истории; preview проверяет без сохранения.

        Проверяется объединённое состояние: ссылки могут вести и на уже существующие,
        и на одновременно импортируемые объекты. При применении проверка повторяется.
        """
        batch = Corpus.model_validate(batch.model_dump(warnings=False))
        with self.store.locked():
            self.store.require_token(expected)
            corpus = self.store.load()
            # Совпадение ID, даже при одинаковом содержимом, не разрешает перезапись.
            for field, key in (("families", "family_id"), ("schemas", "schema_id")):
                existing = {getattr(row, key) for row in getattr(corpus, field)}
                if any(getattr(row, key) in existing for row in getattr(batch, field)):
                    raise ValueError(
                        "Импорт добавляет новые сущности. Для существующего реестра используйте редактор."
                    )
                getattr(corpus, field).extend(getattr(batch, field))
            source_ids = {s.source_id for s in corpus.sources.sources}
            if any(s.source_id in source_ids for s in batch.sources.sources):
                raise ValueError("Импорт содержит существующую версию источника.")
            corpus.sources.sources.extend(batch.sources.sources)
            old_keys = {(r.record_id, r.revision) for r in corpus.records}
            if any((r.record_id, r.revision) in old_keys for r in batch.records):
                raise ValueError("Импорт не может перезаписывать существующие редакции.")
            corpus.records.extend(batch.records)
            diagnostics = validate(corpus, self.store.paths, deep=True)
            if not preview:
                if any(item.severity == "error" for item in diagnostics):
                    raise CorpusValidationError(diagnostics)
                self.store.commit(corpus)
            return diagnostics
