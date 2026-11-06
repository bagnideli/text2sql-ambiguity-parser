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
    """Минимальный выпуск правил внутри временного проекта, отдельно от файлов корпуса."""
    rules = tmp_path / "docs" / "annotation_rules"
    rules.mkdir(parents=True)
    (rules / "0.1.md").write_text("# Test annotation rules 0.1\n", encoding="utf-8")
    return rules


@pytest.fixture
def service(tmp_path, project_rules):
    """Подготовить настоящий файловый сервис с одной вымышленной семьёй и схемой БД."""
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
                    "database": "orders(id, created_at, paid_at)",
                    "origins": [],
                }
            ],
        }
    )
    service.import_batch(batch, token, preview=False)
    return service


@pytest.fixture
def record():
    """Завершённая, но ещё не проверенная запись с одной смысловой неоднозначностью.

    Каждый тест получает собственный объект и может намеренно нарушить отдельное
    условие, чтобы проверить точную причину отказа без влияния на соседние тесты.
    """
    return Record.model_validate(
        {
            "record_id": 1,
            "family_id": 1,
            "revision": 1,
            "input": {
                "query": "Покажи недавние заказы",
                "context": {"schema_id": "test_1", "business": "", "additional": []},
            },
            "target": [
                {
                    "start": 7,
                    "end": 15,
                    "location_kind": "problem_span",
                    "types": ["semantic_ambiguity"],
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
