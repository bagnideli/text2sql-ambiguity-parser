"""Проверка связности, происхождения, разметки и готовности корпуса.

Модуль возвращает Diagnostic с уровнем и местом проблемы. Координаты, ссылки
и условия готовности проверяются программно. Смысловую корректность записей
оценивает проверяющий при ревью.
"""

import json
import re
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from typing import Literal

from .export import assemble_input
from .models import Corpus, Diagnostic, HistoricalRecordInput, HistoricalSchema, Record, SchemaEntry
from .paths import Paths, rule_filename, safe_relative
from .source_refs import locate, verify_hashes


def _resolve_schema_replacements(
    schemas: dict[str, SchemaEntry],
) -> tuple[dict[str, str | None], list[Diagnostic]]:
    """Определить актуальный schema_id для каждой известной схемы.

    schemas сопоставляет schema_id актуальным и историческим схемам. Функция проходит цепочки
    superseded_by. Возвращает отображение исходного ID в конечный и список
    диагностики. Для цепочки с циклом или отсутствующим звеном результат
    сопоставления равен None.
    """
    resolved: dict[str, str | None] = {}
    diagnostics: list[Diagnostic] = []
    for schema_id in schemas:
        chain: set[str] = set()
        current = schema_id
        while current not in resolved:
            successor = schemas[current].superseded_by
            if successor is None:
                resolved[current] = current
                break
            if successor not in schemas:
                diagnostics.append(
                    Diagnostic(
                        severity="error",
                        code="schema_successor_missing",
                        path=f"schemas/{current}/superseded_by",
                        message=f"Заменяющая схема «{successor}» для «{current}» не найдена.",
                    )
                )
                resolved[current] = None
                break
            if current in chain:
                diagnostics.append(
                    Diagnostic(
                        severity="error",
                        code="schema_successor_cycle",
                        path=f"schemas/{current}/superseded_by",
                        message=f"Цикл в цепочке замены схемы «{current}».",
                    )
                )
                resolved[current] = None
                break
            chain.add(current)
            current = successor
        for previous in chain:
            resolved[previous] = resolved[current]
    return resolved, diagnostics


def validate(
    corpus: Corpus,
    paths: Paths,
    *,
    deep: bool = False,
    new_records: Sequence[Record] = (),
    new_schemas: Sequence[SchemaEntry] = (),
) -> list[Diagnostic]:
    """Проверить все редакции корпуса и связи с реестрами и правилами.

    corpus — состояние в памяти, paths задаёт корень проекта для файлов правил
    и исходных материалов. Проверяет ID, историю, схемы, источники и формальные
    условия разметки. new_records перечисляет редакции из новой партии, для
    которых также требуется актуальная схема. new_schemas перечисляет схемы
    партии, для которых обязателен формат с DDL. При deep=True читаются
    исходные записи и проверяются закреплённые SHA-256.

    Возвращает список Diagnostic с ошибками и предупреждениями. Состояние corpus
    и файлов при проверке сохраняется.
    """
    findings: list[Diagnostic] = []

    def emit(
        code: str, path: str, message: str, severity: Literal["error", "warning"] = "error"
    ) -> None:
        findings.append(Diagnostic(severity=severity, code=code, path=path, message=message))

    def unique(values: list, path: str) -> None:
        """Добавить диагностику для повторяющихся значений в одном разделе path."""
        for value, count in Counter(values).items():
            if count > 1:
                emit("duplicate_id", path, f"Повтор идентификатора {value}.")

    unique([(r.record_id, r.revision) for r in corpus.records], "records")
    unique([f.family_id for f in corpus.families], "families")
    unique([s.schema_id for s in corpus.schemas], "schemas")
    unique([s.source_id for s in corpus.sources.sources], "sources")
    families = {f.family_id: f for f in corpus.families}
    sources = {s.source_id: s for s in corpus.sources.sources}
    schemas = {s.schema_id: s for s in corpus.schemas}
    records = {(r.record_id, r.revision): r for r in corpus.records}
    for source in corpus.sources.sources:
        path = f"sources/{source.source_id}"
        try:
            safe_relative(paths.project, source.local_root)
            for entry in source.version.files:
                safe_relative(paths.project, entry.path)
        except ValueError as exc:
            emit("source_path", path, str(exc))
        if not source.version.files and not source.version.commit:
            emit("unpinned_source", path, "Нужен полный commit или SHA-256 исходных файлов.")
        if source.version.commit and not re.fullmatch(r"[a-fA-F0-9]{40,64}", source.version.commit):
            emit("source_commit", path, "Нужен полный commit/revision, а не имя ветки.")
        if not source.licenses:
            emit(
                "source_license", path, "Укажите условия или явно запишите, что они не установлены."
            )
        if deep:
            try:
                for message in verify_hashes(paths.project, source):
                    emit("source_hash", path, message)
            except ValueError as exc:
                emit("source_hash", path, str(exc))
    # Совпадения исходных ситуаций между семьями требуют разбора, а не автослияния.
    source_situations: dict[str, int] = {}
    for family in corpus.families:
        path = f"families/{family.family_id}"
        unique([ref.ref_id for ref in family.references], path)
        for ref in family.references:
            ref_path = f"{path}/references/{ref.ref_id}"
            if ref.relation_status == "confirmed":
                identity = json.dumps(
                    [ref.source_id, ref.file, ref.locator.model_dump()], sort_keys=True
                )
                previous_family = source_situations.get(identity)
                if previous_family is not None and previous_family != family.family_id:
                    emit(
                        "shared_source_situation",
                        ref_path,
                        f"Тот же исходник указан в семействе {previous_family}. Проверьте, не нужно ли объединить варианты.",
                        "warning",
                    )
                source_situations[identity] = family.family_id
            if ref.source_id not in sources:
                emit("source_missing", ref_path, "Версия источника не найдена.")
                continue
            try:
                safe_relative(paths.project, ref.file)
                if ref.locator.kind == "index" and (
                    type(ref.locator.value) is not int or ref.locator.value < 0
                ):
                    raise ValueError("Индекс должен быть целым числом от нуля.")
                if ref.locator.kind == "field" and ref.locator.field is None:
                    raise ValueError("Не задано имя поля локатора.")
                if deep:
                    locate(paths.project, sources[ref.source_id], ref)
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                emit("source_locator", ref_path, str(exc))
    imported_schema_ids = {schema.schema_id for schema in new_schemas}
    for schema in corpus.schemas:
        if isinstance(schema, HistoricalSchema):
            text = schema.database
            if schema.schema_id in imported_schema_ids:
                emit(
                    "historical_schema",
                    f"schemas/{schema.schema_id}",
                    "Для новой схемы укажите SQL в поле ddl.",
                )
        else:
            text = schema.ddl
        if not text.strip():
            emit("empty_schema", f"schemas/{schema.schema_id}", "Схема БД не может быть пустой.")
        for origin in schema.origins:
            if origin.source_id not in sources:
                emit("schema_origin", f"schemas/{schema.schema_id}", "Источник схемы не найден.")
    replacements, replacement_diagnostics = _resolve_schema_replacements(schemas)
    findings.extend(replacement_diagnostics)
    latest = corpus.latest()
    current_keys = {(r.record_id, r.revision) for r in latest}
    current_keys.update((r.record_id, r.revision) for r in new_records)
    histories: dict[int, list[Record]] = {}
    for record in corpus.records:
        path = f"records/{record.record_id}/revisions/{record.revision}"
        histories.setdefault(record.record_id, []).append(record)
        record_family = families.get(record.family_id)
        if record_family is None:
            emit("family_missing", path, "Семейство не найдено.")
        schema_id = record.input.schema_id
        record_schema = schemas.get(schema_id)
        historical = isinstance(record.input, HistoricalRecordInput)
        if record_schema is None:
            emit("schema_missing", path, "Схема БД не найдена.")
        elif historical != isinstance(record_schema, HistoricalSchema):
            emit("schema_format", path, "Формат схемы должен соответствовать формату входа.")
        elif (record.record_id, record.revision) in current_keys:
            successor = replacements[schema_id]
            if historical:
                emit(
                    "historical_input",
                    f"{path}/input",
                    "Для актуальной или импортируемой редакции используйте DDL и единый контекст.",
                )
            if successor is not None and successor != schema_id:
                emit(
                    "schema_superseded",
                    f"{path}/input/schema_id",
                    f"Схема «{schema_id}» заменена на «{successor}». "
                    "Выберите актуальную схему и проверьте разметку.",
                )
        try:
            rule_path = paths.rules / rule_filename(record.metadata.annotation_version)
            if not rule_path.is_file():
                emit("rules_missing", path, "Файл указанной версии правил не найден.")
        except ValueError as exc:
            emit("rules_version", path, str(exc))
        references = {ref.ref_id: ref for ref in record_family.references} if record_family else {}
        unique([use.ref_id for use in record.metadata.source_uses], f"{path}/source_uses")
        for use in record.metadata.source_uses:
            if use.ref_id not in references:
                emit("source_use", path, f"ref_id={use.ref_id} отсутствует в семействе.")
            elif references[use.ref_id].relation_status != "confirmed":
                emit(
                    "candidate_used",
                    path,
                    "Неподтверждённый родственник указан как использованный.",
                )
            if not use.used_for:
                emit("source_purpose", path, "Укажите назначение использованного источника.")
        parent = record.metadata.derived_from
        if parent:
            key = (parent.record_id, parent.revision)
            if parent.record_id == record.record_id:
                emit(
                    "self_derivation",
                    path,
                    "derived_from обозначает другую запись, не её редакцию.",
                )
            elif key not in records:
                emit("parent_missing", path, "Родительская запись/редакция не найдена.")
            elif records[key].family_id != record.family_id:
                emit(
                    "parent_family", path, "Связанные варианты должны находиться в одном семействе."
                )
        findings.extend(validate_record(record, path))
    for record_id, history in histories.items():
        revisions = sorted(r.revision for r in history)
        if revisions != list(range(1, max(revisions) + 1)):
            emit(
                "revision_gap",
                f"records/{record_id}",
                "История должна начинаться с 1 без пропусков.",
            )
        if len({r.family_id for r in history}) != 1:
            emit(
                "family_changed",
                f"records/{record_id}",
                "Редакции одной записи имеют разные семьи.",
            )
    # Итеративный обход цепочек происхождения не зависит от предела глубины рекурсии.
    for start in records:
        visited = set()
        key = start
        while key in records:
            if key in visited:
                emit("derivation_cycle", f"records/{start}", "Цикл в derived_from.")
                break
            visited.add(key)
            parent = records[key].metadata.derived_from
            if parent is None:
                break
            key = (parent.record_id, parent.revision)
    # Сравниваем фактические входы модели: разные ID могут обозначать одинаковую схему.
    # Для этой диагностики учитываются текущие записи, а не их прежние редакции.
    seen_inputs: dict[str, Record] = {}
    for record in latest:
        record_schema = schemas.get(record.input.schema_id)
        if record_schema is None or (
            isinstance(record.input, HistoricalRecordInput)
            != isinstance(record_schema, HistoricalSchema)
        ):
            continue
        serialized = json.dumps(assemble_input(record, corpus), ensure_ascii=False, sort_keys=True)
        if previous := seen_inputs.get(serialized):
            equal = previous.target == record.target
            emit(
                "duplicate_input" if equal else "conflicting_targets",
                f"records/{record.record_id}",
                f"Вход совпадает с записью {previous.record_id}; "
                + ("проверьте дублирование." if equal else "ответы различаются — нужен разбор."),
                "warning",
            )
        seen_inputs[serialized] = record
    return findings


def validate_record(record: Record, path: str = "record") -> list[Diagnostic]:
    """Проверить формальные условия разметки и ревью одной редакции.

    record — подготовленная модель Record. path задаёт префикс места проверки
    в диагностике. Функция проверяет координаты, обоснования, порядок находок,
    форму ревью и соответствие статусу. Для ready_for_review и approved нужны
    завершённая разметка и содержательные обоснования.

    Возвращает список ошибок этой редакции. Проверка ссылок на схемы, семейства
    и другие записи выполняется в validate.
    """
    result = []
    metadata = record.metadata
    ready = metadata.status in {"ready_for_review", "approved"}

    def error(code: str, message: str, suffix: str = "") -> None:
        """Записать ошибку текущей редакции с уточнением пути через suffix."""
        result.append(Diagnostic(severity="error", code=code, path=path + suffix, message=message))

    if ready:
        if record.target is None:
            error("unfinished_target", "Незавершённая разметка не готова к ревью.")
        if not record.input.query.strip() or not metadata.domain.strip():
            error("incomplete_record", "Заполните запрос и предметную область.")
        preparation = metadata.preparation
        if not all(
            [preparation.method.strip(), preparation.author.strip(), preparation.changes]
        ) or any(not change.strip() for change in preparation.changes):
            error(
                "preparation_missing", "Заполните способ, автора и описание подготовки/изменений."
            )
    # null — работа не завершена; [] — отдельный содержательный ответ без проблем.
    notes = metadata.annotation_notes
    if record.target is None:
        if notes.items or notes.clear_rationale is not None:
            error("unfinished_notes", "Для target=null обоснования должны оставаться пустыми.")
    elif not record.target:
        if notes.items:
            error("clear_notes", "Для [] нет отдельных находок.")
        if ready and not (notes.clear_rationale or "").strip():
            error("clear_rationale", "Обоснуйте отсутствие целевых проблем во всём запросе.")
    else:
        if notes.clear_rationale is not None:
            error("unexpected_clear", "Обоснование [] не применяется к непустому ответу.")
        note_indices = [note.target_index for note in notes.items]
        if len(set(note_indices)) != len(note_indices):
            error("duplicate_note", "Повторяется обоснование одной находки.")
        if any(index >= len(record.target) for index in note_indices):
            error("note_index", "Обоснование ссылается на отсутствующую находку.")
        if ready and (
            set(note_indices) != set(range(len(record.target)))
            or any(not note.rationale.strip() for note in notes.items)
        ):
            error("rationale_missing", "Каждой находке нужно содержательное обоснование.")
        positions = [(issue.start, issue.end) for issue in record.target]
        if positions != sorted(positions):
            error(
                "finding_order", "Упорядочьте находки по start, затем end вместе с обоснованиями."
            )
        seen = set()
        for index, issue in enumerate(record.target):
            suffix = f"/target/{index}"
            if not 0 <= issue.start < issue.end <= len(record.input.query):
                error("span_bounds", "Недопустимые границы Unicode-фрагмента.", suffix)
            if issue.location_kind == "anchor" and not (issue.missing_information or "").strip():
                error(
                    "missing_information",
                    "Для якоря опишите необходимое отсутствующее сведение.",
                    suffix,
                )
            if issue.location_kind == "problem_span" and issue.missing_information is not None:
                error(
                    "span_information",
                    "Для problem_span missing_information должен быть null.",
                    suffix,
                )
            # Пересечения допустимы. Запрещён повтор всей находки, а не общие координаты.
            signature = (
                issue.start,
                issue.end,
                issue.type,
                issue.location_kind,
                issue.missing_information,
            )
            if signature in seen:
                error("duplicate_finding", "Одинаковая находка повторяется.", suffix)
            seen.add(signature)
    for review in metadata.reviews:
        try:
            timestamp = datetime.fromisoformat(review.reviewed_at)
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                raise ValueError
        except ValueError:
            error("review_time", "Укажите дату ревью ISO 8601 с часовым поясом.")
        if not review.reviewer.strip():
            error("reviewer_missing", "Укажите проверяющего.")
        if review.decision in {"needs_revision", "rejected"} and not review.comment.strip():
            error("review_comment", "Для доработки/отклонения нужна причина.")
    if metadata.status in {"approved", "needs_revision", "rejected"}:
        # Полномочия не выводятся из human/llm: approved от LLM разрешён форматом.
        if not metadata.reviews or metadata.reviews[-1].decision != metadata.status:
            error("review_status", "Статус должен подтверждаться последним ревью этой редакции.")
    return result
