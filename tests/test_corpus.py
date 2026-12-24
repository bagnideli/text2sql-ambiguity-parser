"""Инварианты корпуса, экспорта и файлового восстановления.

Сценарии используют временное хранилище. Ошибки записи имитируются точечно,
а межпроцессные блокировки и аварийное завершение проверяются отдельными процессами.
"""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from ambiguity_parser.corpus.export import (
    LocalizationError,
    assemble_input,
    export_examples,
    quote,
    resolve_quote,
)
from ambiguity_parser.corpus.models import (
    Corpus,
    Finding,
    Locator,
    RecordRef,
    Reference,
    Review,
    Source,
    SourceVersion,
)
from ambiguity_parser.corpus.paths import Paths, safe_relative
from ambiguity_parser.corpus.service import CorpusValidationError
from ambiguity_parser.corpus.source_refs import locate
from ambiguity_parser.corpus.storage import ConflictError, StorageError, Store
from ambiguity_parser.corpus.validation import validate


def token(service):
    """Получить актуальный отпечаток перед отдельной командой сервиса."""
    return service.store.read()[1]


def review(decision="approved", reviewer_type="human"):
    """Создать вымышленное ревью с часовым поясом и причиной отрицательного решения."""
    return Review(
        reviewer="Тестовый проверяющий",
        reviewer_type=reviewer_type,
        reviewed_at=datetime.now().astimezone().isoformat(),
        decision=decision,
        comment="Тестовая проверка" if decision != "approved" else "",
    )


def test_history_review_and_export_latest_only(service, record):
    """Новая редакция сохраняет историю и исключает старый approved из актуальной выгрузки."""
    service.save_record(record, token(service))
    service.review(1, 1, review(), token(service))
    corpus, _ = service.store.read()
    exported = export_examples(corpus)
    assert len(exported) == 1
    assert "metadata" not in exported[0]
    assert set(exported[0]["input"]) == {"query", "ddl", "context"}
    assert exported[0]["target"][0]["text"] == "недавние"
    assert "start" not in exported[0]["target"][0]
    changed = record.model_copy(deep=True)
    changed.revision = 2
    changed.metadata.status = "draft"
    changed.metadata.variant_note = "Исправленное обоснование"
    changed.metadata.preparation.author = "Человек"
    changed.metadata.preparation.author_type = "human"
    service.save_record(changed, token(service))
    corpus, _ = service.store.read()
    assert len(corpus.records) == 2
    assert corpus.records[0].metadata.reviews[0].reviewer_type == "human"
    assert corpus.records[1].metadata.reviews == []
    assert export_examples(corpus) == []  # Старый approved не подставляется вместо черновика.


def test_llm_approval_is_allowed_and_explicit(service, record):
    """LLM может принять запись, но такой результат не проходит фильтр человеческого принятия."""
    service.save_record(record, token(service), review(reviewer_type="llm"))
    corpus, _ = service.store.read()
    assert len(export_examples(corpus)) == 1
    assert export_examples(corpus, human_only=True) == []


def test_atomic_correction_and_approval(service, record):
    """Исправление и принятие относятся к новой редакции, исходная не получает чужое ревью."""
    service.save_record(record, token(service))
    fixed = record.model_copy(deep=True)
    fixed.revision = 2
    fixed.metadata.annotation_notes.items[0].rationale += " Проверено человеком."
    fixed.metadata.preparation.author = "Человек"
    fixed.metadata.preparation.author_type = "human"
    fixed.metadata.preparation.changes = ["Уточнено обоснование."]
    service.save_record(fixed, token(service), review())
    corpus, _ = service.store.read()
    assert corpus.records[0].metadata.reviews == []
    assert corpus.records[1].metadata.status == "approved"
    assert corpus.records[1].metadata.preparation.author == "Человек"


def test_stale_snapshot_including_review_is_rejected(service, record):
    """Команда со старым отпечатком не может добавить ревью поверх изменившегося состояния."""
    old_token = token(service)
    service.save_record(record, old_token)
    with pytest.raises(ConflictError):
        service.review(1, 1, review(), old_token)


def test_old_revision_cannot_be_reviewed(service, record):
    """Даже с актуальным отпечатком нельзя изменить ревью предыдущей редакции."""
    service.save_record(record, token(service))
    changed = record.model_copy(deep=True)
    changed.revision = 2
    changed.metadata.variant_note = "Изменение"
    service.save_record(changed, token(service))
    with pytest.raises(ConflictError):
        service.review(1, 1, review(), token(service))


def test_schema_immutable(service, record):
    """Содержимое используемой схемы не заменяется под прежним schema_id."""
    service.save_record(record, token(service))
    with pytest.raises(ValueError, match="неизменяемы"):
        service.save_registry(
            "schemas", {"schema_id": "test_1", "ddl": "changed", "origins": []}, token(service)
        )


@pytest.mark.parametrize(
    ("successor", "second_successor", "code"),
    [
        ("missing", None, "schema_successor_missing"),
        ("test_1", None, "schema_successor_cycle"),
        ("test_2", "test_1", "schema_successor_cycle"),
    ],
)
def test_invalid_schema_replacement_chain(service, successor, second_successor, code):
    """Проверить диагностику отсутствующего преемника, ссылки схемы на себя и цикла."""
    corpus, _ = service.store.read()
    original = corpus.schemas[0]
    second = original.model_copy(update={"schema_id": "test_2", "superseded_by": second_successor})
    service.save_registry("schemas", second.model_dump(), token(service))
    changed = original.model_copy(update={"superseded_by": successor})
    with pytest.raises(CorpusValidationError) as exc:
        service.save_registry("schemas", changed.model_dump(), token(service))
    assert [item.code for item in exc.value.diagnostics] == [code]


def test_schema_history_and_final_replacement(service, record):
    """Проверить сохранение схемы в истории и ссылку на конечную замену в диагностике."""
    corpus, _ = service.store.read()
    original = corpus.schemas[0]
    service.save_record(record, token(service))
    middle = original.model_copy(update={"schema_id": "test_2"})
    replacement = original.model_copy(
        update={
            "schema_id": "test_3",
            "ddl": "CREATE TABLE orders (id INTEGER, customer_id INTEGER);",
        }
    )
    for schema in (middle, replacement):
        service.save_registry("schemas", schema.model_dump(), token(service))
    record.revision = 2
    record.input.schema_id = replacement.schema_id
    service.save_record(record, token(service))
    for schema, successor in ((original, middle), (middle, replacement)):
        value = schema.model_dump() | {"superseded_by": successor.schema_id}
        service.save_registry("schemas", value, token(service))
    service.save_registry("schemas", original.model_dump(exclude={"superseded_by"}), token(service))

    corpus, _ = service.store.read()
    assert not validate(corpus, service.store.paths)
    assert assemble_input(corpus.records[0], corpus).get("ddl") == original.ddl
    assert corpus.schemas[0].superseded_by == middle.schema_id
    record.record_id = 2
    record.revision = 1
    record.input.schema_id = original.schema_id
    diagnostics = service.import_batch(Corpus(records=[record]), token(service), preview=True)
    assert [item.code for item in diagnostics] == ["schema_superseded"]
    assert "«test_1»" in diagnostics[0].message
    assert "«test_3»" in diagnostics[0].message


def test_review_reason_required(service, record):
    """Возврат на доработку без причины отклоняется, сохраняя прежнее состояние записи."""
    service.save_record(record, token(service))
    bad = review("needs_revision").model_copy(update={"comment": ""})
    with pytest.raises(CorpusValidationError):
        service.review(1, 1, bad, token(service))
    assert service.store.read()[0].records[0].metadata.status == "ready_for_review"


@pytest.mark.parametrize(
    "mutation,code",
    [
        (lambda r: setattr(r.target[0], "end", 999), "span_bounds"),
        (lambda r: setattr(r.target[0], "start", r.target[0].end), "span_bounds"),
        (lambda r: setattr(r.target[0], "location_kind", "anchor"), "missing_information"),
        (lambda r: r.metadata.annotation_notes.items.clear(), "rationale_missing"),
        (lambda r: setattr(r, "target", None), "unfinished_target"),
        (lambda r: setattr(r.metadata, "annotation_version", "9.9"), "rules_missing"),
        (lambda r: setattr(r.input, "schema_id", "absent"), "schema_missing"),
    ],
)
def test_invalid_records_block_save(service, record, mutation, code):
    """Каждое нарушение блокирует сохранение и возвращает ожидаемый код диагностики."""
    mutation(record)
    with pytest.raises(CorpusValidationError) as error:
        service.save_record(record, token(service))
    assert code in {d.code for d in error.value.diagnostics}
    assert service.store.read()[0].records == []


@pytest.mark.parametrize(
    "classification",
    [
        {"types": ["semantic_ambiguity"]},
        {"type": ["semantic_ambiguity"]},
        {"type": "unknown_class"},
    ],
)
def test_finding_requires_one_known_class(classification):
    """Проверить строковый класс и отклонить прежнюю форму со списком."""
    with pytest.raises(ValidationError):
        Finding.model_validate(
            {"start": 0, "end": 1, "location_kind": "problem_span", **classification}
        )


def test_draft_null_is_not_clear_and_can_be_saved(service, record):
    """Незавершённый target допустим в черновике, но не при объявлении готовности к ревью."""
    record.target = None
    record.metadata.annotation_notes.items = []
    record.metadata.status = "draft"
    service.save_record(record, token(service))
    with pytest.raises(CorpusValidationError):
        service.set_status(1, 1, "ready_for_review", token(service))


def test_clear_answer_needs_rationale(service, record):
    """Пустой массив проблем требует собственного обоснования перед принятием и экспортом."""
    record.target = []
    record.metadata.annotation_notes.items = []
    with pytest.raises(CorpusValidationError):
        service.save_record(record, token(service))
    record.metadata.annotation_notes.clear_rationale = (
        "Весь запрос однозначен в тестовом контексте."
    )
    service.save_record(record, token(service), review())
    assert export_examples(service.store.read()[0])[0]["target"] == []


def test_overlap_and_distinct_repeated_spans_allowed(service, record):
    """Реальные пересечения разных находок допустимы и не считаются дублями автоматически."""
    record.target.append(
        Finding(start=7, end=21, location_kind="problem_span", type="intent_ambiguity")
    )
    note = record.metadata.annotation_notes.items[0].model_copy(deep=True)
    note.target_index = 1
    record.metadata.annotation_notes.items.append(note)
    service.save_record(record, token(service))


def test_import_preview_does_not_mutate(service, record):
    """Предпросмотр не меняет файлы; применение добавляет данные без права перезаписи редакций."""
    before = token(service)
    assert service.import_batch(Corpus(records=[record]), before, preview=True) == []
    assert token(service) == before
    service.import_batch(Corpus(records=[record]), before, preview=False)
    with pytest.raises(ValueError, match="перезаписывать"):
        service.import_batch(Corpus(records=[record]), token(service), preview=False)


def test_no_coercion_or_unknown_fields(record):
    """Числовые строки и поля вне текущего формата не исправляются неявно при разборе."""
    data = record.model_dump()
    data["revision"] = "1"
    with pytest.raises(ValidationError):
        type(record).model_validate(data)
    data["revision"] = 1
    data["metadata"]["recipe_ref"] = None
    with pytest.raises(ValidationError):
        type(record).model_validate(data)


@pytest.mark.parametrize(
    "query,text,index",
    [
        ("😀 недавние и недавние", "недавние", 1),
        ("a\u0301\nнедавние\nнедавние", "недавние", 0),
        ("x" * 100 + " слово " + "x" * 100 + " слово " + "x" * 100, "слово", 1),
    ],
)
def test_quotes_round_trip_unicode_and_repeats(query, text, index):
    """Окружение восстанавливает выбранное вхождение при emoji, комбинируемых символах и повторах."""
    start = -1
    for _ in range(index + 1):
        start = query.index(text, start + 1)
    issue = Finding(
        start=start,
        end=start + len(text),
        location_kind="problem_span",
        type="semantic_ambiguity",
    )
    value = quote(query, issue, window=2)
    assert resolve_quote(query, value["text"], value["prefix"], value["suffix"]) == (
        start,
        start + len(text),
    )


def test_ambiguous_and_absent_quotes_are_errors():
    """Ноль и несколько совпадений дают ошибку локализации, а не пустой или случайный ответ."""
    for text in ("a", "no"):
        with pytest.raises(LocalizationError):
            resolve_quote("a a", text, "", "")


def test_input_preserves_complete_context(service, record):
    """DDL и список сведений подставляются целиком, в исходном порядке и с пробелами."""
    record.input.context = ["Полное определение", "Первое предложение.\nВторое.  "]
    corpus, _ = service.store.read()
    result = assemble_input(record, corpus)
    assert result == {
        "query": record.input.query,
        "ddl": corpus.schemas[0].ddl,
        "context": ["Полное определение", "Первое предложение.\nВторое.  "],
    }


@pytest.mark.parametrize("path", ["../secret", "/absolute", "C:/secret", "a\\b"])
def test_nonportable_paths_rejected(tmp_path, path):
    """В метаданных запрещены абсолютные пути, обратные слеши и выход за корень."""
    with pytest.raises(ValueError):
        safe_relative(tmp_path, path)


def test_source_csv_multiline_locator_and_field(tmp_path):
    """Индекс CSV означает запись таблицы, а безымянный столбец может служить точным ID."""
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "source.csv").write_text(
        ',question\n0,"a\nb"\n1,second\n', encoding="utf-8", newline="\n"
    )
    source = Source(
        source_id="v1",
        name="Test",
        urls=[],
        local_root="raw",
        version=SourceVersion(commit="a" * 40),
        licenses=[],
    )
    reference = Reference(
        ref_id=1,
        source_id="v1",
        file="source.csv",
        locator=Locator(kind="index", value=1),
        relation_status="confirmed",
        note="Test",
    )
    assert locate(tmp_path, source, reference)["question"] == "second"
    reference.locator = reference.locator.model_validate(
        {"kind": "field", "field": "", "value": "0"}
    )
    assert locate(tmp_path, source, reference)["question"] == "a\nb"


def test_cycle_is_rejected(service, record):
    """Цикл между вариантами по derived_from блокирует импорт всей партии."""
    other = record.model_copy(deep=True)
    other.record_id = 2
    record.metadata.derived_from = RecordRef(record_id=2, revision=1)
    other.metadata.derived_from = RecordRef(record_id=1, revision=1)
    batch = Corpus.model_validate({"records": [record.model_dump(), other.model_dump()]})
    with pytest.raises(CorpusValidationError) as error:
        service.import_batch(batch, token(service), preview=False)
    assert any(d.code == "derivation_cycle" for d in error.value.diagnostics)


def test_corrupt_xlsx_produces_validation_error(tmp_path):
    """Повреждённый XLSX даёт диагностируемую ошибку вместо необработанного сбоя ZIP-парсера."""
    (tmp_path / "broken.xlsx").write_bytes(b"not an xlsx archive")
    source = Source(
        source_id="xlsx",
        name="Fixture",
        urls=[],
        local_root=".",
        version=SourceVersion(commit="a" * 40),
        licenses=[],
    )
    reference = Reference(
        ref_id=1,
        source_id="xlsx",
        file="broken.xlsx",
        locator=Locator(kind="index", value=1, path=["Sheet1"]),
        relation_status="confirmed",
        note="Test",
    )
    with pytest.raises(ValueError, match="XLSX повреждён"):
        locate(tmp_path, source, reference)


def test_source_xlsx_locator_preserves_row_number_and_formula(tmp_path):
    """XLSX-индекс включает заголовок и пустые строки; формула не исполняется."""
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.title = "Sheet1"
    sheet.append(["id", "query"])
    sheet.append(["A", "😀 Русский вопрос"])
    sheet.append([None, None])
    sheet.append(["B", "=1+1"])
    path = tmp_path / "rows.xlsx"
    workbook.save(path)
    workbook.close()
    source = Source(
        source_id="xlsx",
        name="Fixture",
        urls=[],
        local_root=".",
        version=SourceVersion(commit="a" * 40),
        licenses=[],
    )
    reference = Reference(
        ref_id=1,
        source_id="xlsx",
        file="rows.xlsx",
        locator=Locator(kind="index", value=1, path=["Sheet1"]),
        relation_status="confirmed",
        note="Test",
    )
    assert locate(tmp_path, source, reference) == ["A", "😀 Русский вопрос"]
    reference.locator.value = 2
    assert locate(tmp_path, source, reference) == [None, None]
    reference.locator.value = 3
    assert locate(tmp_path, source, reference) == ["B", "=1+1"]
    reference.locator.value = 4
    with pytest.raises(ValueError, match="Строка"):
        locate(tmp_path, source, reference)
    reference.locator.value = 1
    reference.locator.path = ["Missing"]
    with pytest.raises(ValueError, match="Лист"):
        locate(tmp_path, source, reference)


def test_duplicate_input_is_warning_not_silent_acceptance(service, record):
    """Совпадающие входы требуют разбора; проверка не удаляет записи и не выбирает эталон."""
    other = record.model_copy(deep=True)
    other.record_id = 2
    service.import_batch(Corpus(records=[record, other]), token(service), preview=False)
    diagnostics = validate(service.store.read()[0], service.store.paths)
    assert any(d.code == "duplicate_input" and d.severity == "warning" for d in diagnostics)


def test_rules_immutable(service):
    """Существующий выпуск не перезаписывается; новый получает отдельный файл версии."""
    with pytest.raises(ValueError, match="существует"):
        service.publish_rules("0.1", "replacement", token(service))
    service.publish_rules("0.2", "New complete rules", token(service))
    assert (service.store.paths.rules / "0.2.md").read_text("utf-8").startswith("New")


def test_initialization_only_creates_data_files(service):
    """Повторная инициализация сохраняет правила в docs без копирования в data."""
    rules = service.store.paths.project / "docs" / "annotation_rules"
    assert service.store.paths.rules == rules
    original = (rules / "0.1.md").read_bytes()
    service.initialize(token(service))
    assert (rules / "0.1.md").read_bytes() == original
    assert not (service.store.paths.project / "data" / "annotation_rules").exists()


def test_custom_corpus_uses_same_project_rules(service):
    """Изменение corpus-dir не создаёт независимую копию правил этого же проекта."""
    other = Store(
        Paths(service.store.paths.project, service.store.paths.project / "data/pilot/interim")
    )
    assert other.paths.rules == service.store.paths.rules
    service.publish_rules("0.2", "New shared rules", token(service))
    assert (other.paths.rules / "0.2.md").read_text("utf-8") == "New shared rules\n"
    assert not (other.paths.corpus.parent / "annotation_rules").exists()


def test_parallel_rule_publication_uses_one_project_lock(service):
    """Два хранилища не могут одновременно опубликовать одну версию общих правил."""
    from ambiguity_parser.corpus.service import CorpusService

    second = CorpusService(
        Store(
            Paths(service.store.paths.project, service.store.paths.project / "data/pilot/interim")
        )
    )
    first_token = token(service)
    second_token = token(second)

    def publish(args):
        """Вернуть исход попытки публикации одной версии через отдельное хранилище."""
        writer, expected, content = args
        try:
            writer.publish_rules("0.2", content, expected)
            return "saved"
        except ConflictError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                publish, [(service, first_token, "First"), (second, second_token, "Second")]
            )
        )
    assert sorted(results) == ["conflict", "saved"]
    assert (service.store.paths.rules / "0.2.md").read_text("utf-8") in {"First\n", "Second\n"}


def test_corruption_never_becomes_empty(service):
    """Повреждённый JSONL вызывает явную ошибку вместо подмены корпуса пустым состоянием."""
    (service.store.paths.corpus / "records.jsonl").write_text("{broken", encoding="utf-8")
    with pytest.raises(StorageError):
        service.store.read()


def test_partial_set_is_error(tmp_path):
    """Отсутствие части четырёх обязательных файлов отличается от пустого неинициализированного корпуса."""
    paths = Paths(tmp_path, tmp_path / "interim")
    paths.corpus.mkdir()
    (paths.corpus / "sources.json").write_text("{}", encoding="utf-8")
    with pytest.raises(StorageError):
        Store(paths).read()


def test_multi_file_failure_rolls_back(service, record, monkeypatch):
    """Сбой после первой замены файла возвращает весь корпус к прежнему состоянию."""
    import ambiguity_parser.corpus.storage as storage

    before, before_token = service.store.read()
    real_write = storage.atomic_write
    failed = False

    def fail_once(path: Path, content: bytes):
        """Остановить первую замену families.jsonl после записи первого файла корпуса."""
        nonlocal failed
        if path == service.store.paths.corpus / "families.jsonl" and not failed:
            failed = True
            raise OSError("Simulated interruption after first replacement")
        return real_write(path, content)

    monkeypatch.setattr(storage, "atomic_write", fail_once)
    with pytest.raises(OSError):
        service.save_record(record, before_token)
    after, after_token = service.store.read()
    assert before == after
    assert before_token == after_token
    assert not (service.store.paths.corpus / ".pending.json").exists()
    assert not (service.store.paths.corpus / ".transaction").exists()


def test_recovery_of_legacy_pending_save(service):
    """Незавершённое сохранение прежнего формата восстанавливается при переходе на новую версию."""
    root = service.store.paths.corpus
    operation = "a" * 32
    backup = root / ".snapshots" / operation
    backup.mkdir(parents=True)
    existed = {}
    for name in ("records.jsonl", "families.jsonl", "sources.json", "schemas.jsonl"):
        existed[name] = True
        (backup / name).write_bytes((root / name).read_bytes())
    original = (root / "sources.json").read_bytes()
    (root / ".pending.json").write_text(
        json.dumps({"transaction": operation, "existed": existed}), encoding="utf-8"
    )
    (root / "sources.json").write_text("{half written", encoding="utf-8")
    service.store.read()
    assert (root / "sources.json").read_bytes() == original


def test_successful_saves_leave_no_snapshot_archive(service, record):
    """Сохранение, ревью и смена готовности не накапливают временные копии файлов."""
    root = service.store.paths.corpus
    service.save_record(record, token(service))
    service.review(1, 1, review(), token(service))
    service.set_status(1, 1, "ready_for_review", token(service))
    assert len(service.store.read()[0].records[0].metadata.reviews) == 1
    assert not (root / ".transaction").exists()
    assert not (root / ".snapshots").exists()
    assert not (root / ".pending.json").exists()


def test_crashed_process_rolls_back_on_next_read(service, record):
    """Настоящая авария после первого файла оставляет журнал, из которого восстанавливается корпус."""
    root = service.store.paths.corpus
    before, before_token = service.store.read()
    # os._exit завершает процесс без except/finally, имитируя потерю процесса во время записи.
    code = """
import os
import sys
from pathlib import Path
import ambiguity_parser.corpus.storage as storage
from ambiguity_parser.corpus.models import Record
from ambiguity_parser.corpus.paths import Paths
from ambiguity_parser.corpus.service import CorpusService
root = Path(sys.argv[1])
service = CorpusService(storage.Store(Paths(Path(sys.argv[2]), root)))
real_write = storage.atomic_write
def crash(path, content):
    real_write(path, content)
    if path == root / 'records.jsonl':
        os._exit(19)
storage.atomic_write = crash
service.save_record(Record.model_validate_json(sys.stdin.read()), service.store.read()[1])
"""
    child = subprocess.run(
        [sys.executable, "-c", code, str(root), str(service.store.paths.project)],
        input=record.model_dump_json(),
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert child.returncode == 19, child.stderr
    assert (root / ".transaction/journal.json").is_file()
    assert (root / ".transaction/backup/records.jsonl").is_file()
    after, after_token = service.store.read()
    assert after == before
    assert after_token == before_token
    assert not (root / ".transaction").exists()


def test_failed_preparation_cleans_up_without_changing_corpus(service, record, monkeypatch):
    """Ошибка подготовки резервных файлов не должна менять рабочие файлы корпуса."""
    import ambiguity_parser.corpus.storage as storage

    before, expected = service.store.read()
    real_write = storage.atomic_write

    def fail_backup(path, content):
        """Имитировать сбой при подготовке резервной копии до изменения файлов корпуса."""
        if path.parent.name == "backup":
            raise OSError("Simulated backup preparation failure")
        real_write(path, content)

    monkeypatch.setattr(storage, "atomic_write", fail_backup)
    with pytest.raises(OSError):
        service.save_record(record, expected)
    assert service.store.read()[0] == before
    assert not (service.store.paths.corpus / ".transaction").exists()


def test_interrupted_commit_cleanup_keeps_new_data(service, record, monkeypatch):
    """Прерванная очистка committed дочищается без отката уже сохранённых новых данных."""
    root = service.store.paths.corpus

    def stop_cleanup(transaction):
        """Удалить одну копию и прервать очистку уже сохранённой транзакции."""
        (transaction / "backup/records.jsonl").unlink()
        raise OSError("Simulated interruption during cleanup")

    monkeypatch.setattr(service.store, "_discard_transaction", stop_cleanup)
    with pytest.raises(StorageError, match="Данные сохранены"):
        service.save_record(record, token(service))
    journal = json.loads((root / ".transaction/journal.json").read_text("utf-8"))
    assert journal["state"] == "committed"
    # Новый экземпляр дочищает операцию, даже если часть старых копий уже удалена.
    corpus, _ = Store(service.store.paths).read()
    assert corpus.records == [record]
    assert not (root / ".transaction").exists()


def test_interrupted_rollback_cleanup_does_not_repeat_restore(service, record, monkeypatch):
    """После rolled_back повторная очистка не требует уже удалённые резервные файлы."""
    import ambiguity_parser.corpus.storage as storage

    root = service.store.paths.corpus
    before, expected = service.store.read()
    real_write = storage.atomic_write
    failed = False

    def fail_once(path, content):
        """Имитировать сбой при первой замене families.jsonl."""
        nonlocal failed
        if path == root / "families.jsonl" and not failed:
            failed = True
            raise OSError("Simulated write failure")
        real_write(path, content)

    def stop_cleanup(transaction):
        """Прервать очистку после завершённого отката и удаления одной копии."""
        (transaction / "backup/records.jsonl").unlink()
        raise OSError("Simulated cleanup failure after rollback")

    monkeypatch.setattr(storage, "atomic_write", fail_once)
    monkeypatch.setattr(service.store, "_discard_transaction", stop_cleanup)
    with pytest.raises(StorageError):
        service.save_record(record, expected)
    journal = json.loads((root / ".transaction/journal.json").read_text("utf-8"))
    assert journal["state"] == "rolled_back"
    assert Store(service.store.paths).read()[0] == before
    assert not (root / ".transaction").exists()


def test_incomplete_backup_is_preserved_without_partial_restore(service, record, monkeypatch):
    """Повреждение одной копии обнаруживается до отката; данные и журнал остаются для разбора."""
    import ambiguity_parser.corpus.storage as storage

    root = service.store.paths.corpus
    expected = token(service)
    real_write = storage.atomic_write

    def fail_write(path, content):
        """Имитировать сбой при записи families.jsonl в ходе сохранения корпуса."""
        if path == root / "families.jsonl":
            raise OSError("Simulated crash")
        real_write(path, content)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "atomic_write", fail_write)
        # Имитируем исчезновение процесса до выполнения его обработчика восстановления.
        patch.setattr(service.store, "recover", lambda: None)
        with pytest.raises(OSError):
            service.save_record(record, expected)
    (root / ".transaction/backup/schemas.jsonl").write_bytes(b"corrupted")
    names = ("records.jsonl", "families.jsonl", "sources.json", "schemas.jsonl")
    current = {name: (root / name).read_bytes() for name in names}
    with pytest.raises(StorageError):
        service.store.read()
    assert current == {name: (root / name).read_bytes() for name in names}
    assert (root / ".transaction/journal.json").exists()


def test_abandoned_preparation_without_journal_is_cleaned(service):
    """Подготовка без опубликованного журнала prepared удаляется без изменения корпуса."""
    root = service.store.paths.corpus
    before, expected = service.store.read()
    backup = root / ".transaction/backup"
    backup.mkdir(parents=True)
    (backup / "records.jsonl").write_bytes(b"incomplete staging")
    assert service.store.read() == (before, expected)
    assert not (root / ".transaction").exists()


def test_transaction_cleanup_rejects_external_symlink(service, tmp_path):
    """Подмена .transaction символической ссылкой не разрешает удаление внешних файлов."""
    root = service.store.paths.corpus
    outside = tmp_path / "outside-corpus"
    outside.mkdir()
    marker = outside / "keep.txt"
    marker.write_text("Must remain", encoding="utf-8")
    try:
        (root / ".transaction").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks are not available on this system")
    with pytest.raises(StorageError):
        service.store.read()
    assert marker.read_text("utf-8") == "Must remain"


def test_failed_first_initialization_removes_partial_files(tmp_path, monkeypatch):
    """Сбой первой записи возвращает отсутствие файлов, а не оставляет неполный корпус."""
    import ambiguity_parser.corpus.storage as storage

    store = Store(Paths(tmp_path, tmp_path / "interim"))
    real_write = storage.atomic_write
    failed = False

    def fail_once(path, content):
        """Прервать первую инициализацию на записи families.jsonl."""
        nonlocal failed
        if path == store.paths.corpus / "families.jsonl" and not failed:
            failed = True
            raise OSError("Simulated first save failure")
        real_write(path, content)

    monkeypatch.setattr(storage, "atomic_write", fail_once)
    with pytest.raises(OSError), store.locked():
        store.commit(Corpus())
    assert store.read()[0] == Corpus()
    assert not any((store.paths.corpus / name).exists() for name in storage.FILES)
    assert not (store.paths.corpus / ".transaction").exists()


def test_portability_independent_of_cwd(tmp_path, monkeypatch):
    """Относительный путь корпуса вычисляется от проекта независимо от текущего каталога."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    root = tmp_path / "clone"
    paths = Paths.resolve(root, Path("data/interim"))
    assert paths.corpus == root / "data" / "interim"


def test_parallel_writers_cannot_lose_a_record(service, record):
    """Из двух команд с одним отпечатком сохранится одна; вторая получит конфликт без потери данных."""
    expected = token(service)
    other = record.model_copy(deep=True)
    other.record_id = 2

    def save(item):
        """Попытаться записать item с общим отпечатком двух конкурирующих команд."""
        try:
            service.save_record(item, expected)
            return "saved"
        except ConflictError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(save, [record, other]))
    assert sorted(results) == ["conflict", "saved"]
    assert len(service.store.read()[0].records) == 1


def test_lock_excludes_another_process(service):
    """Файловая блокировка исключает запись другого процесса, а не только соседнего потока."""
    code = """
import sys
from filelock import FileLock, Timeout
try:
    with FileLock(sys.argv[1], timeout=0.15):
        print('UNEXPECTED')
except Timeout:
    print('LOCKED')
"""
    with service.store.locked():
        child = subprocess.run(
            [sys.executable, "-c", code, str(service.store.paths.corpus / ".corpus.lock")],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    assert child.stdout.strip() == "LOCKED"


def test_preparation_correction_is_substantive(service, record):
    """Исправление авторства подготовки считается изменением содержимого и создаёт редакцию."""
    service.save_record(record, token(service))
    record = record.model_copy(deep=True)
    record.revision = 2
    record.metadata.preparation.author = "Исправленное имя автора"
    record.metadata.preparation.changes = ["Исправлено авторство."]
    service.save_record(record, token(service))
    assert len(service.store.read()[0].records) == 2


def test_rules_change_invalidates_open_form(service, record):
    """Новый выпуск правил меняет отпечаток даже без изменения записей корпуса."""
    old = token(service)
    service.publish_rules("0.2", "Новый полный выпуск", old)
    with pytest.raises(ConflictError):
        service.save_record(record, old)


def test_confirm_candidate_keeps_exact_locator(service, tmp_path):
    """Подтверждение родственника допускается, подмена его прежнего исходного адреса — нет."""
    root = tmp_path / "raw"
    root.mkdir()
    (root / "rows.json").write_text('[{"id": "a"}]', encoding="utf-8")
    source = {
        "source_id": "test-source",
        "name": "Fixture",
        "urls": [],
        "local_root": "raw",
        "version": {"commit": "a" * 40, "files": []},
        "licenses": [{"scope": "data", "name": "Not established", "url": None, "note": "Test"}],
    }
    service.save_registry("sources", source, token(service))
    family: dict = {
        "family_id": 2,
        "description": "Second fixture family",
        "references": [
            {
                "ref_id": 1,
                "source_id": "test-source",
                "file": "rows.json",
                "locator": {"kind": "field", "field": "id", "value": "a"},
                "db_id": None,
                "relation_status": "candidate",
                "note": "To check",
            }
        ],
    }
    service.save_registry("families", family, token(service))
    family["references"][0]["relation_status"] = "confirmed"
    family["references"][0]["note"] = "Checked exact pair"
    service.save_registry("families", family, token(service))
    assert service.store.read()[0].families[-1].references[0].relation_status == "confirmed"
    family["references"][0]["locator"]["value"] = "different"
    with pytest.raises(ValueError, match="Старые ссылки"):
        service.save_registry("families", family, token(service))


def test_service_rechecks_types_after_script_mutation(service, record):
    """Сервис повторно проверяет модель, которую скрипт мог изменить после создания."""
    record.revision = "1"
    with pytest.raises(ValidationError):
        service.save_record(record, token(service))


def test_exact_source_in_two_families_warns(service, tmp_path):
    """Одинаковая исходная запись в разных семьях выдаёт предупреждение о возможном разделении ситуации."""
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw/rows.json").write_text('[{"id":"a"}]', encoding="utf-8")
    batch = Corpus.model_validate(
        {
            "sources": {
                "sources": [
                    {
                        "source_id": "fixed",
                        "name": "Fixture",
                        "urls": [],
                        "local_root": "raw",
                        "version": {"commit": "a" * 40},
                        "licenses": [
                            {
                                "scope": "data",
                                "name": "Unknown",
                                "url": None,
                                "note": "Test fixture",
                            }
                        ],
                    }
                ]
            },
            "families": [
                {
                    "family_id": i,
                    "description": "Test",
                    "references": [
                        {
                            "ref_id": 1,
                            "source_id": "fixed",
                            "file": "rows.json",
                            "locator": {"kind": "index", "value": 0},
                            "db_id": None,
                            "relation_status": "confirmed",
                            "note": "Same row",
                        }
                    ],
                }
                for i in (2, 3)
            ],
        }
    )
    diagnostics = service.import_batch(batch, token(service), preview=True)
    assert any(d.code == "shared_source_situation" and d.severity == "warning" for d in diagnostics)


def test_source_hash_mismatch_blocks_import(service, tmp_path):
    """Материал с несовпадающим SHA-256 не может попасть в применённую партию."""
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw/rows.json").write_text("[]", encoding="utf-8")
    batch = Corpus.model_validate(
        {
            "sources": {
                "sources": [
                    {
                        "source_id": "bad-hash",
                        "name": "Fixture",
                        "urls": [],
                        "local_root": "raw",
                        "version": {"files": [{"path": "rows.json", "sha256": "0" * 64}]},
                        "licenses": [
                            {"scope": "data", "name": "Unknown", "url": None, "note": "Test"}
                        ],
                    }
                ]
            }
        }
    )
    with pytest.raises(CorpusValidationError) as error:
        service.import_batch(batch, token(service), preview=False)
    assert any(d.code == "source_hash" for d in error.value.diagnostics)
