"""Структура четырёх файлов корпуса и контракты их вложенных объектов.

Pydantic проверяет типы и состав полей без неявного преобразования значений.
Ссылки между объектами, координаты и требования готовности проверяет validation.py:
структурно корректный черновик может иметь незавершённую разметку.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

PositiveID = Annotated[int, Field(ge=1)]
NonEmpty = Annotated[str, Field(min_length=1)]
Status = Literal["draft", "ready_for_review", "needs_revision", "approved", "rejected"]
ReviewerType = Literal["human", "llm"]
IssueType = Literal[
    "lexical_ambiguity",
    "syntactic_ambiguity",
    "semantic_ambiguity",
    "schema_linking",
    "intent_ambiguity",
    "business_knowledge_linking",
    "missing_knowledge",
]
ISSUE_LABELS = {
    "lexical_ambiguity": "Лексическая",
    "syntactic_ambiguity": "Синтаксическая",
    "semantic_ambiguity": "Смысловая",
    "schema_linking": "Привязка к схеме",
    "intent_ambiguity": "Намерение пользователя",
    "business_knowledge_linking": "Привязка к бизнес-знаниям",
    "missing_knowledge": "Нехватка необходимого знания",
}
STATUS_LABELS = {
    "draft": "Черновик",
    "ready_for_review": "Готово к ревью",
    "needs_revision": "Нужна доработка",
    "approved": "Принято",
    "rejected": "Отклонено",
}


class Model(BaseModel):
    """Общая строгая модель: опечатки в полях и неверные типы считаются ошибками."""

    model_config = ConfigDict(extra="forbid", strict=True)


class Context(Model):
    """Хранимый контекст; полный текст схемы подставляется по schema_id при сборке входа."""

    schema_id: NonEmpty
    business: str = ""
    additional: list[str] = Field(default_factory=list)


class RecordInput(Model):
    """Точный запрос и предоставленный контекст до преобразования в модельный пример."""

    query: str
    context: Context


class Finding(Model):
    """Одна локализация проблемы: координаты Unicode, end не включён, классы и вид фрагмента.

    text, prefix и suffix вычисляются из запроса при просмотре или экспорте;
    их копии не хранятся, чтобы не расходиться с исходным текстом и координатами.
    """

    start: Annotated[int, Field(ge=0)]
    end: Annotated[int, Field(ge=0)]
    location_kind: Literal["problem_span", "anchor"]
    types: list[IssueType]
    missing_information: str | None = None


class Review(Model):
    """Решение по редакции-контейнеру; тип проверяющего не выводится из имени или статуса."""

    reviewer: NonEmpty
    reviewer_type: ReviewerType
    reviewed_at: NonEmpty
    decision: Literal["approved", "needs_revision", "rejected"]
    comment: str


class SourceUse(Model):
    """Назначение непосредственно использованного ref_id внутри своего семейства."""

    ref_id: PositiveID
    used_for: list[NonEmpty]


class RecordRef(Model):
    """Ссылка на конкретную сохранённую редакцию другого варианта записи."""

    record_id: PositiveID
    revision: PositiveID


class Preparation(Model):
    """Авторство и способ подготовки; changes описывает создание или очередное исправление."""

    method: str
    author: str
    author_type: Literal["human", "llm", "mixed"]
    changes: list[str]


class AnnotationNote(Model):
    """Смысловое обоснование находки по её индексу в текущем массиве target."""

    target_index: Annotated[int, Field(ge=0)]
    rationale: str
    alternatives: list[str] = Field(default_factory=list)


class AnnotationNotes(Model):
    """Обоснования находок либо единое объяснение отсутствия проблем для target=[]."""

    items: list[AnnotationNote] = Field(default_factory=list)
    clear_rationale: str | None = None


class Metadata(Model):
    """Происхождение, готовность и проверки записи; эти поля не подаются модели."""

    status: Status = "draft"
    reviews: list[Review] = Field(default_factory=list)
    annotation_version: str = "0.1"
    domain: str = ""
    source_uses: list[SourceUse] = Field(default_factory=list)
    derived_from: RecordRef | None = None
    variant_note: str = ""
    preparation: Preparation
    annotation_notes: AnnotationNotes = Field(default_factory=AnnotationNotes)


class Record(Model):
    """Полная редакция записи, уникальная по паре record_id и revision.

    target=None означает незавершённую разметку; target=[] — явный ответ
    об отсутствии целевых проблем. Эти состояния не взаимозаменяемы.
    """

    record_id: PositiveID
    family_id: PositiveID
    revision: PositiveID
    input: RecordInput
    target: list[Finding] | None
    metadata: Metadata


class Locator(Model):
    """Точный адрес строки в закреплённом источнике: индекс или значение поля."""

    kind: Literal["index", "field"]
    value: str | int
    field: str | None = None
    # Путь до массива JSON либо один элемент с именем листа XLSX.
    path: list[str | int] = Field(default_factory=list)


class Reference(Model):
    """Исходный пример или предполагаемый родственник; ref_id уникален внутри семьи."""

    ref_id: PositiveID
    source_id: NonEmpty
    file: NonEmpty
    locator: Locator
    db_id: str | None = None
    relation_status: Literal["confirmed", "candidate"]
    note: str


class Family(Model):
    """Связанные варианты одной ситуации и общие ссылки на их происхождение."""

    family_id: PositiveID
    description: NonEmpty
    references: list[Reference] = Field(default_factory=list)


class Origin(Model):
    """Исходная БД в конкретной закреплённой версии источника."""

    source_id: NonEmpty
    db_id: NonEmpty


class Schema(Model):
    """Неизменяемое описание БД: изменение текста требует нового schema_id."""

    schema_id: NonEmpty
    database: NonEmpty
    origins: list[Origin] = Field(default_factory=list)


class FileHash(Model):
    """Контрольная сумма файла; path задаётся относительно local_root источника."""

    path: NonEmpty
    sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class SourceVersion(Model):
    """Фиксация исходного материала через полный commit, хеши файлов или оба способа."""

    commit: str | None = None
    files: list[FileHash] = Field(default_factory=list)


class License(Model):
    """Условия использования отдельного слоя: данных, кода или дополнительной разметки."""

    scope: NonEmpty
    name: NonEmpty
    url: str | None = None
    note: str


class Source(Model):
    """Одна закреплённая версия источника с относительным local_root и условиями использования."""

    source_id: NonEmpty
    name: NonEmpty
    urls: list[str]
    local_root: NonEmpty
    version: SourceVersion
    licenses: list[License]


class SourceRegistry(Model):
    """Корневой объект sources.json; версия структуры отделена от версии правил разметки."""

    format_version: Literal["0.1"] = "0.1"
    sources: list[Source] = Field(default_factory=list)


class Corpus(Model):
    """Состояние всех четырёх реестров в памяти, включая предыдущие редакции записей."""

    records: list[Record] = Field(default_factory=list)
    families: list[Family] = Field(default_factory=list)
    sources: SourceRegistry = Field(default_factory=SourceRegistry)
    schemas: list[Schema] = Field(default_factory=list)

    def latest(self) -> list[Record]:
        """Вернуть последние редакции по ID без фильтра статуса и отката к старому approved."""
        result: dict[int, Record] = {}
        for record in self.records:
            if (
                record.record_id not in result
                or record.revision > result[record.record_id].revision
            ):
                result[record.record_id] = record
        return sorted(result.values(), key=lambda record: record.record_id)


class Diagnostic(Model):
    """Результат проверки с кодом, адресом поля и уровнем: ошибка или предупреждение."""

    severity: Literal["error", "warning"]
    code: str
    path: str
    message: str
