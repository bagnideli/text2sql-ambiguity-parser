"""Общие вымышленные данные тестов, изолированные от рабочего корпуса.

pytest создаёт отдельный tmp_path для каждого теста: изменения схем, записей,
правил и файлов восстановления не затрагивают реальные материалы проекта.
"""

import pytest

from ambiguity_parser.corpus.models import Corpus, Record
from ambiguity_parser.corpus.paths import Paths
from ambiguity_parser.corpus.service import CorpusService
from ambiguity_parser.corpus.storage import Store


@pytest.fixture
def project_rules(tmp_path):
    """Создать выпуск 0.1 в tmp_path и вернуть каталог правил временного проекта."""
    rules = tmp_path / "docs" / "annotation_rules"
    rules.mkdir(parents=True)
    (rules / "0.1.md").write_text("# Test annotation rules 0.1\n", encoding="utf-8")
    return rules


@pytest.fixture
def service(tmp_path, project_rules):
    """Вернуть файловый CorpusService для отдельного теста.

    Файлы находятся в tmp_path. Сервис инициализирует корпус и импортирует
    одну вымышленную семью и описание схемы.
    """
    service = CorpusService(Store(Paths(tmp_path, tmp_path / "data" / "interim")))
    _, token = service.store.read()
    service.initialize(token)
    _, token = service.store.read()
    batch = Corpus.model_validate(
        {
            "families": [{"family_id": 1, "description": "Тестовая ситуация", "references": []}],
            "schemas": [
                {
                    "schema_id": "test_1",
                    "ddl": "CREATE TABLE orders (id INTEGER, created_at TEXT, paid_at TEXT);",
                    "origins": [],
                }
            ],
        }
    )
    service.import_batch(batch, token, preview=False)
    return service


@pytest.fixture
def record():
    """Вернуть свежую редакцию 1 с одной смысловой находкой.

    Запись использует семью и схему из фикстуры service. Начальный статус —
    ready_for_review, список ревью пуст. Каждый тест получает независимый
    объект и может изменить отдельное поле для проверки отказа.
    """
    return Record.model_validate(
        {
            "record_id": 1,
            "family_id": 1,
            "revision": 1,
            "input": {
                "query": "Покажи недавние заказы",
                "schema_id": "test_1",
                "context": [],
            },
            "target": [
                {
                    "start": 7,
                    "end": 15,
                    "location_kind": "problem_span",
                    "type": "semantic_ambiguity",
                    "missing_information": None,
                }
            ],
            "metadata": {
                "status": "ready_for_review",
                "reviews": [],
                "annotation_version": "0.1",
                "domain": "Тест",
                "source_uses": [],
                "derived_from": None,
                "variant_note": "Без периода",
                "preparation": {
                    "method": "synthetic",
                    "author": "test fixture",
                    "author_type": "llm",
                    "changes": ["Вымышленная фикстура для проверки кода."],
                },
                "annotation_notes": {
                    "items": [
                        {
                            "target_index": 0,
                            "rationale": "Период не определён.",
                            "alternatives": ["7 дней", "30 дней"],
                        }
                    ],
                    "clear_rationale": None,
                },
            },
        }
    )
