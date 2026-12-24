"""Локальное кодирование текста публичными замороженными весами multilingual E5."""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
EMBEDDING_SIZE = 384


class E5Encoder:
    """Кодирует тексты фиксированной ревизией multilingual E5 на CPU.

    При создании загружает токенизатор и ONNX-веса. encode добавляет роль ко входу
    модели и возвращает нормированные векторы. Кэш действует в пределах экземпляра
    и позволяет схеме и контексту переиспользовать представления.
    """

    def __init__(self, cache_dir: Path, *, threads: int = 4, local_files_only: bool = False):
        """Подготовить токенизатор, сессию ONNX и кэш векторов.

        cache_dir задаёт каталог файлов модели. local_files_only требует уже
        загруженных весов. threads задаёт число потоков ONNX для отдельной операции.
        Длина входа токенизатора ограничена 512 токенами.
        """

        def resolve(name: str) -> str:
            return hf_hub_download(
                MODEL_ID,
                name,
                revision=MODEL_REVISION,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                token=False,
            )

        self._initialize(resolve("tokenizer.json"), resolve("onnx/model.onnx"), threads)

    @classmethod
    def from_directory(cls, directory: Path, *, threads: int = 4) -> "E5Encoder":
        """Открыть проверенные файлы установки напрямую, без обращения к Hub."""
        encoder = cls.__new__(cls)
        encoder._initialize(
            str(directory / "tokenizer.json"), str(directory / "onnx/model.onnx"), threads
        )
        return encoder

    def _initialize(self, tokenizer_file: str, model_file: str, threads: int) -> None:
        """Подготовить токенизатор и ONNX для обоих способов получения файлов."""
        self.tokenizer = Tokenizer.from_file(tokenizer_file)
        pad = next(t for t in ("<pad>", "[PAD]") if self.tokenizer.token_to_id(t) is not None)
        self.tokenizer.enable_padding(pad_token=pad, pad_id=self.tokenizer.token_to_id(pad))
        self.tokenizer.enable_truncation(max_length=512)
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            model_file, sess_options=session_options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {item.name for item in self.session.get_inputs()}
        self.cache: dict[str, np.ndarray] = {}

    def _encode_prefixed_batch(self, texts: list[str]) -> np.ndarray:
        """Преобразовать непустую пачку строк с добавленной ролью в матрицу E5.

        После одного вызова ONNX усредняет представления токенов с учётом attention mask.
        Возвращает по одной строке единичной длины на входной текст.
        """
        encoding = self.tokenizer.encode_batch(texts)
        mask = np.array([tokens.attention_mask for tokens in encoding], dtype=np.int64)
        available = {
            "input_ids": np.array([tokens.ids for tokens in encoding], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([tokens.type_ids for tokens in encoding], dtype=np.int64),
        }
        inputs = {name: available[name] for name in self.input_names}
        (hidden,) = self.session.run(["last_hidden_state"], inputs)
        # Как в карточке E5: среднее по настоящим токенам, затем L2-нормировка.
        mask = mask.astype(np.float32)
        means = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(1, keepdims=True)
        return means / np.linalg.norm(means, axis=1, keepdims=True)

    def encode(self, texts: Sequence[str], role: Literal["query", "passage"]) -> np.ndarray:
        """Получить векторы для текстов из texts в исходном порядке.

        role — query для поисковой фразы либо passage для колонки или предложения.
        Роль добавляется к строке и входит в ключ кэша. Новые строки кодируются
        пачками, повторы сохраняют по одной строке в результате.

        Возвращает numpy-массив формы (len(texts), EMBEDDING_SIZE). Векторы
        L2-нормированы, поэтому их можно сравнивать скалярным произведением.
        """
        if not texts:
            return np.empty((0, EMBEDDING_SIZE), dtype=np.float32)
        inputs = [f"{role}: {text}" for text in texts]
        pending = list(dict.fromkeys(text for text in inputs if text not in self.cache))
        batch_size = 64
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            self.cache.update(zip(batch, self._encode_prefixed_batch(batch), strict=True))
        return np.stack([self.cache[text] for text in inputs])
