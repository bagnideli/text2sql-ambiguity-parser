"""Структура записей и реестров рабочего корпуса.

Модели Pydantic строго проверяют поля и типы значений. Отдельная проверка
в validation.py связывает их с реестрами и проверяет требования к границам,
ревью и готовности записи.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

PositiveID = Annotated[int, Field(ge=1)]
NonEmpty = Annotated[str, Field(min_length=1)]
Status = Literal["draft", "ready_for_review", "needs_revision", "approved", "rejected"]
ReviewerType = Literal["human", "llm"]
DescriptionProfile = Literal["ddl_only", "brief", "uniform_detailed", "mixed_detail"]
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
    """Базовая модель строгого чтения структур корпуса.

    Pydantic отклоняет неизвестные поля и значения неверного типа. Правила,
    которые требуют нескольких объектов или исходного запроса, проверяются
    отдельным валидатором.
    """

    model_config = ConfigDict(extra="forbid", strict=True)


class HistoricalContext(Model):
    """Сохранённый контекст редакции до объединения полей.

    schema_id ссылается на описание БД в реестре. business хранит одну строку
    бизнес-контекста, additional — упорядоченный список текстовых дополнений.
    Эти поля позволяют прочитать прежний вход и проверить историю ревью.
    """

    schema_id: NonEmpty
    business: str = ""
    additional: list[str] = Field(default_factory=list)


class HistoricalRecordInput(Model):
    """Вход исторической редакции с раздельными полями контекста."""

    query: str
    context: HistoricalContext

    @property
    def schema_id(self) -> str:
        """Вернуть ID схемы из вложенного поля исторического контекста."""
        return self.context.schema_id


class RecordInput(Model):
    """Исходный запрос, ссылка на DDL и сведения, доступные парсеру.

    query хранится дословно и задаёт координаты находок. schema_id ссылается
    на DDL в реестре. context — упорядоченный список сведений, включая правила
    из справочника и уточнения пользователя. При отсутствии сведений это [].
    """

    query: str
    schema_id: NonEmpty
    context: list[str] = Field(default_factory=list)


class Finding(Model):
    """Координатный эталон или внутреннее представление одной находки.

    start и end — полуоткрытые индексы Unicode в исходном query. type содержит
    один строковый код класса. location_kind выбирает проблемный фрагмент
    (problem_span) или якорь недостающего сведения (anchor).

    Для anchor записывается missing_information с описанием недостающего
    сведения. Для problem_span используется None. При экспорте из координат
    вычисляются text, prefix и suffix.
    """

    start: Annotated[int, Field(ge=0)]
    end: Annotated[int, Field(ge=0)]
    location_kind: Literal["problem_span", "anchor"]
    type: IssueType
    missing_information: str | None = None


class Review(Model):
    """Одно решение проверяющего по конкретной редакции.

    reviewer — отображаемое имя, reviewer_type — human или llm. reviewed_at
    содержит дату и время ISO 8601 с часовым поясом. decision задаёт решение
    по редакции, а comment объясняет его. Для доработки и отклонения причина
    обязательна.
    """

    reviewer: NonEmpty
    reviewer_type: ReviewerType
    reviewed_at: NonEmpty
    decision: Literal["approved", "needs_revision", "rejected"]
    comment: str


class SourceUse(Model):
    """Фактическое использование одной подтверждённой ссылки семейства.

    ref_id адресует элемент Family.references в той же семье. used_for хранит
    назначения, например использование исходной схемы или адаптацию запроса.
    """

    ref_id: PositiveID
    used_for: list[NonEmpty]


class RecordRef(Model):
    """Ссылка на запись по двум идентификаторам record_id и revision.

    Позволяет указать конкретную редакцию исходного варианта даже после появления
    более новой редакции.
    """

    record_id: PositiveID
    revision: PositiveID


class Preparation(Model):
    """Авторство и способ подготовки конкретной редакции.

    method указывает способ подготовки, author — автора или исполнителя, author_type
    различает человека, LLM и смешанную подготовку. changes описывает создание
    или содержательные правки редакции.
    """

    method: str
    author: str
    author_type: Literal["human", "llm", "mixed"]
    changes: list[str]


class AnnotationNote(Model):
    """Обоснование одной находки для человеческой проверки.

    target_index — индекс соответствующей Finding в target с нуля. rationale
    объясняет решение по видимому входу. alternatives перечисляет возможные
    трактовки, если они уместны.
    """

    target_index: Annotated[int, Field(ge=0)]
    rationale: str
    alternatives: list[str] = Field(default_factory=list)


class AnnotationNotes(Model):
    """Обоснования разметки одной редакции.

    items хранит заметки по отдельным находкам. Для пустого target общий вывод
    записывается в clear_rationale. Черновик с target=None ещё не содержит
    обоснования разметки.
    """

    items: list[AnnotationNote] = Field(default_factory=list)
    clear_rationale: str | None = None


class Metadata(Model):
    """Служебные сведения о редакции для работы с корпусом.

    status и reviews показывают готовность и результаты проверки.
    annotation_version указывает на выпуск правил. domain, source_uses,
    derived_from и variant_note описывают область, происхождение и роль варианта.
    preparation и annotation_notes хранят авторство и обоснования для ревью.
    """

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
    """Полное состояние одной редакции запроса в корпусе.

    Пара record_id и revision идентифицирует редакцию. family_id объединяет
    варианты ситуации. input содержит запрос и доступный контекст, metadata
    хранит происхождение и ревью.

    target=None означает незавершённую разметку. target=[] означает явный вывод
    об отсутствии проблем. Непустой target перечисляет эталонные Finding.
    """

    record_id: PositiveID
    family_id: PositiveID
    revision: PositiveID
    input: RecordInput | HistoricalRecordInput
    target: list[Finding] | None
    metadata: Metadata


class Locator(Model):
    """Адрес элемента исходного файла для Reference.

    kind=index использует целочисленный индекс с нуля. kind=field ищет ровно
    один объект со значением value в поле field. path задаёт шаги к массиву
    внутри JSON или, для XLSX, имя листа в единственном элементе списка.
    """

    kind: Literal["index", "field"]
    value: str | int
    field: str | None = None
    # Путь до массива JSON либо один элемент с именем листа XLSX.
    path: list[str | int] = Field(default_factory=list)


class Reference(Model):
    """Связь семейства с конкретным примером закреплённого источника.

    ref_id уникален внутри семьи. source_id выбирает закреплённую версию, file
    считается от её local_root, locator задаёт положение записи внутри файла.
    relation_status различает подтверждённую связь и кандидата. db_id и note
    дают дополнительный контекст о найденном исходнике.
    """

    ref_id: PositiveID
    source_id: NonEmpty
    file: NonEmpty
    locator: Locator
    db_id: str | None = None
    relation_status: Literal["confirmed", "candidate"]
    note: str


class Family(Model):
    """Группа вариантов одной ситуации с общими ссылками на источники.

    Записи ссылаются на family_id. references хранит подтверждённые и возможные
    родственные примеры этой группы.
    """

    family_id: PositiveID
    description: NonEmpty
    references: list[Reference] = Field(default_factory=list)


class Origin(Model):
    """Идентификаторы исходной БД и закреплённого источника для Schema."""

    source_id: NonEmpty
    db_id: NonEmpty


class HistoricalSchema(Model):
    """Прежнее описание БД, сохранённое для исторических редакций.

    schema_id используется в записях. database хранит полный текст для модели,
    origins перечисляет исходные БД. description_profile описывает полноту
    пояснений, superseded_by указывает на заменившее описание, если оно создано.
    """

    schema_id: NonEmpty
    database: NonEmpty
    origins: list[Origin] = Field(default_factory=list)
    description_profile: DescriptionProfile | None = None
    superseded_by: NonEmpty | None = None


class Schema(Model):
    """DDL, подставляемый во вход по schema_id.

    ddl хранит исходные объявления структуры вместе с комментариями источника.
    origins перечисляет исходные БД, superseded_by указывает замену в реестре.
    """

    schema_id: NonEmpty
    ddl: NonEmpty
    origins: list[Origin] = Field(default_factory=list)
    superseded_by: NonEmpty | None = None


type SchemaEntry = Schema | HistoricalSchema


class FileHash(Model):
    """Ожидаемый SHA-256 исходного файла.

    path указан относительно Source.local_root, sha256 хранит 64 строчных
    шестнадцатеричных символа.
    """

    path: NonEmpty
    sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class SourceVersion(Model):
    """Идентификация одной версии исходного материала.

    commit содержит полный идентификатор версии. files перечисляет контрольные
    суммы закреплённых файлов. Проверка корпуса требует один из этих способов
    фиксации или оба сразу.
    """

    commit: str | None = None
    files: list[FileHash] = Field(default_factory=list)


class License(Model):
    """Условия использования области источника, заданной в scope.

    name и url указывают на лицензию или заявление об условиях. note позволяет
    отдельно записать ограничения для данных, кода или слоя разметки.
    """

    scope: NonEmpty
    name: NonEmpty
    url: str | None = None
    note: str


class Source(Model):
    """Закреплённая версия внешнего набора данных.

    source_id — ключ реестра, local_root — переносимый путь от корня проекта.
    version фиксирует содержимое, urls и licenses описывают происхождение
    и условия использования источника.
    """

    source_id: NonEmpty
    name: NonEmpty
    urls: list[str]
    local_root: NonEmpty
    version: SourceVersion
    licenses: list[License]


class SourceRegistry(Model):
    """Содержимое файла sources.json со списком закреплённых версий источников.

    format_version относится к структуре реестра. Правила конкретной редакции
    записи определяет Metadata.annotation_version.
    """

    format_version: Literal["0.1"] = "0.1"
    sources: list[Source] = Field(default_factory=list)


class Corpus(Model):
    """Содержимое четырёх рабочих файлов корпуса в памяти.

    records хранит все редакции, включая исторические. Семейства, источники
    и схемы позволяют разрешить ссылки из записей. latest выбирает актуальные
    редакции для очереди и модельного экспорта.
    """

    records: list[Record] = Field(default_factory=list)
    families: list[Family] = Field(default_factory=list)
    sources: SourceRegistry = Field(default_factory=SourceRegistry)
    schemas: list[SchemaEntry] = Field(default_factory=list)

    def latest(self) -> list[Record]:
        """Вернуть редакцию с наибольшим номером revision для каждого record_id.

        Статусы на выбор не влияют. Результат отсортирован по record_id.
        """
        result: dict[int, Record] = {}
        for record in self.records:
            if (
                record.record_id not in result
                or record.revision > result[record.record_id].revision
            ):
                result[record.record_id] = record
        return sorted(result.values(), key=lambda record: record.record_id)

    def approvals_before_context_migration(self) -> dict[int, int]:
        """Вернуть ID принятых записей и их редакции непосредственно до переноса.

        Для каждого ID берётся последняя редакция со старой структурой входа.
        В результат входят записи, у которых эта редакция принята. Дальнейшие
        ревью на новом входе не меняют сведения о прежнем принятии.
        """
        previous: dict[int, Record] = {}
        for record in self.records:
            if isinstance(record.input, HistoricalRecordInput) and (
                record.record_id not in previous
                or record.revision > previous[record.record_id].revision
            ):
                previous[record.record_id] = record
        return {
            record_id: record.revision
            for record_id, record in previous.items()
            if record.metadata.status == "approved"
        }


class Diagnostic(Model):
    """Одна диагностическая запись проверки корпуса.

    severity различает блокирующую ошибку и предупреждение. code подходит для
    машинной обработки, path указывает место в корпусе, message объясняет проблему.
    """

    severity: Literal["error", "warning"]
    code: str
    path: str
    message: str
