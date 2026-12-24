"""Чтение и согласованное сохранение четырёх рабочих файлов корпуса.

При записи резервные копии и журнал помещаются в .transaction. Общая
блокировка закрывает чтение и запись на время операции. Незавершённое
сохранение обнаруживается и обрабатывается при следующем открытии.
Состояния committed и rolled_back позволяют продолжить прерванную очистку.
"""

import hashlib
import json
import os
import shutil
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from filelock import FileLock
from pydantic import TypeAdapter

from .models import Corpus, Family, Record, SchemaEntry, SourceRegistry
from .paths import Paths

FILES = ("records.jsonl", "families.jsonl", "sources.json", "schemas.jsonl")
_SCHEMA_ENTRY = TypeAdapter(SchemaEntry)


class ConflictError(ValueError):
    """Запрошенная операция опирается на устаревший отпечаток или редакцию корпуса."""


class StorageError(ValueError):
    """Ошибка чтения, восстановления или завершения файловой операции корпуса.

    Текст сообщения уточняет, когда рабочие данные уже сохранены, а очистку
    служебных файлов предстоит завершить при следующем обращении.
    """


def serialized(corpus: Corpus) -> dict[str, bytes]:
    """Подготовить четыре файла из модели corpus для файловой транзакции.

    Возвращает отображение имени файла в байты UTF-8. Записи, семьи и схемы
    кодируются как JSONL, реестр источников — как JSON. Переводы строк
    внутри значений остаются экранированными.
    """

    def lines(items: list) -> bytes:
        return "".join(item.model_dump_json() + "\n" for item in items).encode("utf-8")

    return {
        "records.jsonl": lines(corpus.records),
        "families.jsonl": lines(corpus.families),
        "sources.json": (corpus.sources.model_dump_json(indent=2) + "\n").encode("utf-8"),
        "schemas.jsonl": lines(corpus.schemas),
    }


def atomic_write(path: Path, content: bytes) -> None:
    """Записать байты content по path, атомарно заменив один файл.

    Создаёт недостающие родительские папки. Временный файл записывается
    и синхронизируется в том же каталоге, затем os.replace заменяет целевой
    файл. Согласованность нескольких файлов обеспечивается журналом Store.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def sync_directory(path: Path) -> None:
    """Синхронизировать метаданные каталога path на POSIX.

    Вызов нужен после создания, замены или удаления файла. На остальных
    платформах функция сразу возвращает управление.
    """
    if os.name == "posix":
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


class Store:
    """Низкоуровневое хранилище рабочих файлов в Paths.corpus.

    read возвращает корпус и его отпечаток под общей блокировкой. Для составных
    операций вызывающий код входит в locked и использует load, token и commit
    внутри этого контекста. CorpusService добавляет предметные проверки.
    """

    def __init__(self, paths: Paths):
        """Привязать хранилище к разрешённым путям paths. Чтение выполняется позже."""
        self.paths = paths

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Войти в контекст межпроцессной блокировки выбранного корпуса.

        Создаёт каталог при необходимости, захватывает .corpus.lock и завершает
        восстановление перед передачей управления. Блокировка удерживается
        до выхода из контекста. Ожидание ограничено 15 секундами.
        """
        self.paths.corpus.mkdir(parents=True, exist_ok=True)
        with FileLock(self.paths.corpus / ".corpus.lock", timeout=15):
            self.recover()
            yield

    def recover(self) -> None:
        """Завершить прерванное сохранение при уже удерживаемой блокировке.

        Из prepared восстанавливает прежние файлы. Состояния committed и rolled_back
        требуют только очистки. При проблеме восстановления остатки служебных
        файлов сохраняются и выбрасывается StorageError.
        """
        self._recover_legacy()
        transaction = self.paths.corpus / ".transaction"
        if not transaction.exists():
            return
        try:
            self._check_transaction_directory(transaction)
            journal = transaction / "journal.json"
            if not journal.exists():
                # До появления prepared исходные файлы ещё не менялись.
                # При очистке журнал удаляется последним; его отсутствие тоже безопасно.
                self._discard_transaction(transaction)
                return
            operation = json.loads(journal.read_text("utf-8"))
            state = operation["state"]
            if state == "prepared":
                self._restore_backup(operation, transaction / "backup", check_hashes=True)
                # Сначала отмечаем завершённый откат, затем удаляем резервные файлы.
                # Повторное восстановление не должно требовать уже удалённые копии.
                operation["state"] = "rolled_back"
                atomic_write(journal, json.dumps(operation).encode("utf-8"))
            elif state not in {"committed", "rolled_back"}:
                raise ValueError("Неизвестное состояние сохранения.")
            self._discard_transaction(transaction)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise StorageError(
                "Не удалось завершить восстановление или очистку .transaction. "
                "Оставшиеся служебные файлы сохранены."
            ) from exc

    def _check_transaction_directory(self, transaction: Path) -> None:
        """Исключить подмену служебной папки ссылкой за пределы выбранного корпуса."""
        if (
            transaction.is_symlink()
            or not transaction.is_dir()
            or transaction.resolve().parent != self.paths.corpus.resolve()
        ):
            raise StorageError("Недопустимая служебная папка транзакции.")

    def _discard_transaction(self, transaction: Path) -> None:
        """Удалить завершённую транзакцию или подготовку, не дошедшую до prepared."""
        self._check_transaction_directory(transaction)
        # Журнал удаляется последним: при прерывании остаётся признак состояния.
        # Терминальный журнал и отсутствие журнала допускают очистку без отката данных.
        for entry in transaction.iterdir():
            if entry.name == "journal.json":
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()
        (transaction / "journal.json").unlink(missing_ok=True)
        transaction.rmdir()
        sync_directory(self.paths.corpus)

    def _restore_backup(self, operation: dict, backup: Path, *, check_hashes: bool) -> None:
        """Восстановить прежние файлы по журналу operation и папке backup.

        Сначала читает все нужные копии. При check_hashes сверяет их SHA-256
        с журналом. Затем заменяет файлы корпуса сохранёнными копиями. Файлы,
        которых до операции не было, удаляются.
        """
        existed = operation["existed"]
        if not isinstance(existed, dict) or set(existed) != set(FILES):
            raise ValueError("Неполный список файлов в журнале.")
        if any(type(present) is not bool for present in existed.values()):
            raise ValueError("Некорректные признаки существования файлов.")
        if backup.is_symlink() or not backup.resolve().is_relative_to(self.paths.corpus.resolve()):
            raise ValueError("Недопустимое расположение резервной копии.")
        # Сначала читаем и проверяем все копии. Иначе повреждение одной из них
        # могло бы обнаружиться уже после частичного отката рабочего корпуса.
        contents = {}
        for name in FILES:
            if not existed[name]:
                continue
            path = backup / name
            if path.is_symlink():
                raise ValueError("Резервная копия не должна быть символической ссылкой.")
            contents[name] = path.read_bytes()
            if (
                check_hashes
                and hashlib.sha256(contents[name]).hexdigest() != operation["sha256"][name]
            ):
                raise ValueError(f"Повреждена резервная копия {name}.")
        for name in FILES:
            if existed[name]:
                atomic_write(self.paths.corpus / name, contents[name])
            else:
                (self.paths.corpus / name).unlink(missing_ok=True)
        sync_directory(self.paths.corpus)

    def _recover_legacy(self) -> None:
        """Восстановить незавершённую запись предыдущего формата .pending.json."""
        journal = self.paths.corpus / ".pending.json"
        if not journal.exists():
            return
        try:
            operation = json.loads(journal.read_text("utf-8"))
            identifier = operation["transaction"]
            if not isinstance(identifier, str) or len(identifier) != 32:
                raise ValueError("Недопустимый идентификатор операции.")
            int(identifier, 16)
            backup = self.paths.corpus / ".snapshots" / identifier
            self._restore_backup(operation, backup, check_hashes=False)
            journal.unlink()
            sync_directory(self.paths.corpus)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise StorageError(
                "Не удалось восстановить запись прежней версии; журнал сохранён."
            ) from exc

    def token(self) -> str:
        """Вернуть SHA-256 состояния файлов корпуса и выпусков правил.

        Вызывающий код удерживает блокировку. Изменение любого из четырёх файлов
        корпуса или файла правил меняет этот отпечаток. Он проверяется при записи,
        чтобы обработать команды из устаревших форм.
        """
        digest = hashlib.sha256()
        for name in FILES:
            path = self.paths.corpus / name
            digest.update(name.encode())
            digest.update(b"present" + path.read_bytes() if path.exists() else b"absent")
        # Изменение правил значимо для разметки даже при прежних четырёх файлах данных.
        if self.paths.rules.is_dir():
            for path in sorted(self.paths.rules.glob("*.md")):
                digest.update(path.name.encode())
                digest.update(path.read_bytes())
        return digest.hexdigest()

    def load(self) -> Corpus:
        """Прочитать Corpus при уже удерживаемой блокировке.

        Отсутствие всех четырёх файлов даёт пустой Corpus. При частичном наборе,
        ошибке чтения или нарушении структуры JSON/JSONL выбрасывается StorageError.
        """
        present = [(self.paths.corpus / name).exists() for name in FILES]
        if not any(present):
            return Corpus()
        if not all(present):
            raise StorageError("Набор файлов корпуса неполон. Восстановите недостающие файлы.")

        def read_lines[Entry](name: str, validate_line: Callable[[str], Entry]) -> list[Entry]:
            """Разобрать непустые строки файла name указанным валидатором JSON.

            Возвращает список объектов. Ошибка JSONL содержит имя файла и номер строки.
            """
            rows = []
            for number, line in enumerate(
                (self.paths.corpus / name).read_text("utf-8").splitlines(), 1
            ):
                if line.strip():
                    try:
                        rows.append(validate_line(line))
                    except ValueError as exc:
                        raise StorageError(f"{name}, строка {number}: {exc}") from exc
            return rows

        try:
            return Corpus(
                records=read_lines("records.jsonl", Record.model_validate_json),
                families=read_lines("families.jsonl", Family.model_validate_json),
                schemas=read_lines("schemas.jsonl", _SCHEMA_ENTRY.validate_json),
                sources=SourceRegistry.model_validate_json(
                    (self.paths.corpus / "sources.json").read_bytes()
                ),
            )
        except (ValueError, OSError) as exc:
            raise StorageError(str(exc)) from exc

    def commit(self, corpus: Corpus) -> None:
        """Сохранить проверенный corpus при уже удерживаемой блокировке.

        Записывает прежнее состояние и журнал prepared до замены файлов. После
        сохранения всех четырёх файлов фиксирует committed. Сбой до этой отметки
        запускает восстановление. Если после записи не удалось очистить журнал,
        StorageError сообщает об ошибке очистки уже сохранённого состояния.
        """
        content = serialized(corpus)
        transaction = self.paths.corpus / ".transaction"
        transaction.mkdir()
        sync_directory(self.paths.corpus)
        backup = transaction / "backup"
        journal = transaction / "journal.json"
        existed: dict[str, bool] = {}
        checksums: dict[str, str] = {}
        operation = {"state": "prepared", "existed": existed, "sha256": checksums}
        try:
            backup.mkdir()
            for name in FILES:
                original = self.paths.corpus / name
                existed[name] = original.exists()
                if original.exists():
                    previous = original.read_bytes()
                    checksums[name] = hashlib.sha256(previous).hexdigest()
                    atomic_write(backup / name, previous)
            atomic_write(journal, json.dumps(operation).encode("utf-8"))
            for name, data in content.items():
                atomic_write(self.paths.corpus / name, data)
            # Устойчивый маркер завершения нужен до начала удаления резервных файлов.
            operation["state"] = "committed"
            atomic_write(journal, json.dumps(operation).encode("utf-8"))
        except BaseException:
            self.recover()
            raise
        try:
            self._discard_transaction(transaction)
        except OSError as exc:
            raise StorageError(
                "Данные сохранены, но временную папку .transaction не удалось удалить. "
                "Приложение повторит очистку при следующем обращении."
            ) from exc

    def read(self) -> tuple[Corpus, str]:
        """Вернуть согласованную пару (Corpus, отпечаток SHA-256).

        Захватывает блокировку, выполняет восстановление при необходимости
        и читает данные и их отпечаток в рамках одной операции.
        """
        with self.locked():
            return self.load(), self.token()

    def require_token(self, expected: str) -> None:
        """Сверить expected с актуальным отпечатком при удерживаемой блокировке.

        expected берётся из предыдущего чтения корпуса. При несовпадении выбрасывает
        ConflictError до изменения данных.
        """
        if expected != self.token():
            raise ConflictError(
                "Корпус изменился после открытия формы. Перечитайте данные перед сохранением."
            )
