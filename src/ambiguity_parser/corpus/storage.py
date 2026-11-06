"""Файловое хранилище с блокировкой, обнаружением конфликтов и восстановлением.

Перед заменой четырёх файлов прежние данные и журнал сохраняются в .transaction.
Чтение и запись используют общую блокировку; незавершённая операция обрабатывается
до чтения корпуса. Перед очисткой фиксируется committed или rolled_back: это
исключает повторный откат, если удаление резервных файлов прервётся посередине.
"""

import hashlib
import json
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from filelock import FileLock

from .models import Corpus, Family, Record, Schema, SourceRegistry
from .paths import Paths

FILES = ("records.jsonl", "families.jsonl", "sources.json", "schemas.jsonl")


class ConflictError(ValueError):
    """Клиент изменял устаревшее состояние; сохранение требует перечитать корпус."""


class StorageError(ValueError):
    """Повреждённое хранилище или сбой восстановления, требующий явного разбора."""


def serialized(corpus: Corpus) -> dict[str, bytes]:
    """Подготовить содержимое четырёх файлов в UTF-8 до начала файловой транзакции.

    Каждый объект JSONL занимает одну физическую строку; переводы строк внутри
    запросов и контекста экранируются JSON-сериализатором.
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
    """Заменить один файл через временный файл в том же каталоге и синхронизацию.

    os.replace заменяет один файл целиком. Согласованность нескольких файлов
    обеспечивается отдельно журналом Store, а не последовательностью rename.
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
    """Синхронизировать метаданные каталога на POSIX после замены или удаления файла."""
    if os.name == "posix":
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


class Store:
    """Хранилище четырёх файлов; составные операции выполняются внутри locked().

    Внешний код обычно использует CorpusService. Методы load, commit и token
    предполагают, что вызывающий уже удерживает общую блокировку.
    """

    def __init__(self, paths: Paths):
        self.paths = paths

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Захватить межпроцессную блокировку и завершить восстановление до операции."""
        self.paths.corpus.mkdir(parents=True, exist_ok=True)
        with FileLock(self.paths.corpus / ".corpus.lock", timeout=15):
            self.recover()
            yield

    def recover(self) -> None:
        """Восстановить или дочистить операцию под блокировкой; повторный запуск безопасен.

        prepared требует отката, committed и rolled_back — только очистки.
        При неудаче восстановления служебные файлы остаются для следующей попытки.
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
        """Проверить полный набор копий, затем восстановить прежние файлы корпуса.

        Отсутствовавшие до первой инициализации файлы удаляются. Для нового формата
        журнала проверяются SHA-256; старый формат таких сумм не содержит.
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
        """Вычислить отпечаток файлов и правил для обнаружения устаревшей формы.

        Это версия состояния, а не токен авторизации. Добавление ревью или нового
        выпуска правил тоже делает ранее открытые формы устаревшими.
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
        """Прочитать корпус под блокировкой, различая пустое и повреждённое хранилище.

        Отсутствие всех четырёх файлов допустимо до инициализации. Отсутствие части
        файлов или ошибка разбора не маскируются пустым корпусом.
        """
        present = [(self.paths.corpus / name).exists() for name in FILES]
        if not any(present):
            return Corpus()
        if not all(present):
            raise StorageError("Набор файлов корпуса неполон. Восстановите недостающие файлы.")

        def read_lines(name: str, model: type) -> list:
            rows = []
            for number, line in enumerate(
                (self.paths.corpus / name).read_text("utf-8").splitlines(), 1
            ):
                if line.strip():
                    try:
                        rows.append(model.model_validate_json(line))
                    except ValueError as exc:
                        raise StorageError(f"{name}, строка {number}: {exc}") from exc
            return rows

        try:
            return Corpus(
                records=read_lines("records.jsonl", Record),
                families=read_lines("families.jsonl", Family),
                schemas=read_lines("schemas.jsonl", Schema),
                sources=SourceRegistry.model_validate_json(
                    (self.paths.corpus / "sources.json").read_bytes()
                ),
            )
        except (ValueError, OSError) as exc:
            raise StorageError(str(exc)) from exc

    def commit(self, corpus: Corpus) -> None:
        """Сохранить корпус под блокировкой с временной копией до завершения операции.

        prepared публикуется после готовности всех копий, committed — после записи
        всех новых файлов. Ошибка до завершения запускает восстановление. Ошибка
        последующей очистки сообщается отдельно: новые данные уже сохранены.
        """
        content = serialized(corpus)
        transaction = self.paths.corpus / ".transaction"
        transaction.mkdir()
        sync_directory(self.paths.corpus)
        backup = transaction / "backup"
        journal = transaction / "journal.json"
        operation = {"state": "prepared", "existed": {}, "sha256": {}}
        try:
            backup.mkdir()
            for name in FILES:
                original = self.paths.corpus / name
                operation["existed"][name] = original.exists()
                if original.exists():
                    previous = original.read_bytes()
                    operation["sha256"][name] = hashlib.sha256(previous).hexdigest()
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
        """Прочитать состояние и его отпечаток в пределах одной блокировки."""
        with self.locked():
            return self.load(), self.token()

    def require_token(self, expected: str) -> None:
        """Отклонить запись, если состояние изменилось после его получения клиентом."""
        if expected != self.token():
            raise ConflictError(
                "Корпус изменился после открытия формы. Перечитайте данные перед сохранением."
            )
