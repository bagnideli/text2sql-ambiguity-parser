"""Предметные операции с корпусом для приложения ревью и скриптов.

Здесь реализованы сохранение редакций, ревью, правка реестров, публикация
правил и импорт партий. Изменяющие операции проверяют отпечаток актуального
состояния и используют одну блокировку хранилища.
"""

from typing import Literal

from filelock import FileLock

from .models import Corpus, Diagnostic, Family, Record, Review, Schema, Source
from .paths import rule_filename
from .storage import ConflictError, Store, atomic_write
from .validation import validate


class CorpusValidationError(ValueError):
    """Ошибки предметной проверки блокируют запись корпуса.

    diagnostics содержит список ошибок и предупреждений, который можно
    показать пользователю или обработать в скрипте.
    """

    def __init__(self, diagnostics: list[Diagnostic]):
        """Сохранить результаты проверки diagnostics вместе с общим сообщением ошибки."""
        self.diagnostics = diagnostics
        super().__init__("Корпус не прошёл обязательные проверки.")


def ensure_valid(corpus: Corpus, store: Store, *, deep: bool = False) -> list[Diagnostic]:
    """Повторно проверить структуру corpus и формальные правила корпуса.

    store предоставляет пути для проверки реестров, правил и источников.
    При deep=True сверяются исходные файлы и локаторы. Если проверка находит
    блокирующие ошибки, выбрасывает CorpusValidationError со всей диагностикой.
    При успехе возвращает список оставшихся предупреждений. Структурные
    ошибки передаются из Pydantic.
    """
    # Скрипт может изменить модель после создания, минуя первоначальную проверку.
    # Поэтому перед записью проверяется фактическое содержимое, а не только тип объекта.
    Corpus.model_validate(corpus.model_dump(warnings=False))
    diagnostics = validate(corpus, store.paths, deep=deep)
    if any(item.severity == "error" for item in diagnostics):
        raise CorpusValidationError(diagnostics)
    return diagnostics


class CorpusService:
    """Управляет жизненным циклом записей, реестров и правил поверх Store.

    Вызывающий код передаёт expected из последнего чтения. Сервис сверяет
    его перед изменением и проверяет новое состояние перед сохранением.
    Предварительный просмотр импорта возвращает диагностику собранной партии.
    """

    def __init__(self, store: Store):
        """Связать предметные операции с конкретным экземпляром store."""
        self.store = store

    def initialize(self, expected: str) -> None:
        """Создать рабочие файлы корпуса, сохранив существующие данные.

        expected — отпечаток, полученный при чтении хранилища. Операция проверяет
        состояние под блокировкой и записывает четыре файла. Правила используются
        из общего каталога проекта.
        """
        with self.store.locked():
            self.store.require_token(expected)
            corpus = self.store.load()
            ensure_valid(corpus, self.store)
            self.store.commit(corpus)

    def save_record(self, record: Record, expected: str, review: Review | None = None) -> None:
        """Сохранить первую или очередную полную редакцию record.

        У новой записи revision начинается с 1. У существующей записи номер
        увеличивается на один, а family_id сохраняется. Внешняя новая редакция
        приходит без ревью и в статусе draft или ready_for_review. При наличии review
        сервис записывает решение вместе с новой редакцией. expected должен быть
        актуальным отпечатком корпуса.

        После проверки новая редакция добавляется к истории. При несовпадении
        отпечатка или номера редакции выбрасывается ConflictError.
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
        """Добавить решение review к актуальной редакции записи.

        record_id и revision указывают на редактируемую запись. expected — отпечаток
        прочитанного корпуса. При успехе сохраняет решение в истории ревью этой
        редакции и выставляет статус из review.decision.
        """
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
        """Перевести актуальную редакцию в draft или ready_for_review.

        record_id и revision выбирают редакцию, expected проверяет состояние
        хранилища. При успехе сохраняет статус в той же редакции. Решения ревью
        применяются отдельным методом review.
        """
        with self.store.locked():
            self.store.require_token(expected)
            corpus = self.store.load()
            record = self._current(corpus, record_id, revision)
            record.metadata.status = status
            ensure_valid(corpus, self.store)
            self.store.commit(corpus)

    @staticmethod
    def _current(corpus: Corpus, record_id: int, revision: int) -> Record:
        """Вернуть актуальную редакцию для пары record_id и revision.

        Отсутствие записи вызывает ValueError, попытка выбрать предыдущую редакцию
        вызывает ConflictError.
        """
        record = next((r for r in corpus.latest() if r.record_id == record_id), None)
        if record is None:
            raise ValueError("Запись не найдена.")
        if record.revision != revision:
            raise ConflictError("Открыта старая редакция; редактируйте текущую.")
        return record

    def save_registry(self, kind: str, value: dict, expected: str) -> None:
        """Добавить или обновить элемент выбранного реестра.

        kind — families, schemas или sources. value — словарь со структурой
        соответствующей модели. expected — актуальный отпечаток. Существующий
        источник закреплён. Для актуальной схемы можно менять связь замены.
        В семействах можно добавлять ссылки и уточнять статус и заметки прежних
        ссылок с сохранением их идентификаторов и адресов.

        При изменении элемент и связи с корпусом проверяются в глубоком режиме.
        При успехе обновлённый реестр сохраняется.
        """
        models: dict[str, tuple[type[Family] | type[Schema] | type[Source], str]] = {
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
            collection: list = (
                corpus.sources.sources if kind == "sources" else getattr(corpus, kind)
            )
            old = next((row for row in collection if getattr(row, key) == getattr(item, key)), None)
            if old is not None and kind == "schemas":
                if not isinstance(old, Schema) or not isinstance(item, Schema):
                    raise ValueError("Схема хранится в истории. Для новой схемы создайте новый ID.")
                if old.ddl != item.ddl or old.origins != item.origins:
                    raise ValueError("DDL и происхождение схемы неизменяемы. Создайте новый ID.")
                metadata = item.model_dump(include={"superseded_by"}, exclude_unset=True)
                item = old.model_copy(update=metadata)
            if old is not None:
                if old == item:
                    return
                if kind == "sources":
                    raise ValueError("Версии источников неизменяемы. Создайте новый ID.")
                if isinstance(item, Family) and isinstance(old, Family):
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
        """Записать новый неизменяемый выпуск правил.

        version задаёт имя отдельного Markdown-файла, content — его текст,
        expected — отпечаток состояния. Сервис защищает папку правил общей для
        разных корпусов блокировкой и записывает файл в UTF-8. Пустой текст
        и уже занятый номер версии отклоняются.
        """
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
        """Проверить или добавить партию batch к актуальному корпусу.

        batch задаётся моделью Corpus и может ссылаться на существующие реестры
        или добавлять новые элементы. Совпадающие идентификаторы реестров или
        редакций отклоняются. expected — отпечаток до импорта.

        Проверяет формат новой партии и сверяет объединённое состояние
        с исходными файлами. При preview=True
        возвращает диагностику, включая ошибки, без записи. При preview=False
        повторяет проверку, отклоняет блокирующие ошибки и сохраняет партию при
        успехе. Возвращает список Diagnostic.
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
            diagnostics = validate(
                corpus,
                self.store.paths,
                deep=True,
                new_records=batch.records,
                new_schemas=batch.schemas,
            )
            if not preview:
                if any(item.severity == "error" for item in diagnostics):
                    raise CorpusValidationError(diagnostics)
                self.store.commit(corpus)
            return diagnostics
