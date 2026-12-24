"""Адаптер обученного линейного бейслайна для общего реестра."""

from pathlib import Path

from ambiguity_parser.corpus.export import VisibleInput


class LinearPredictor:
    """Локальный CPU-бейслайн. Тяжёлые библиотеки и веса нужны только при первом вызове."""

    device = "cpu"

    def __init__(self, directory: Path):
        import joblib

        from ambiguity_parser.baselines.linear.e5_encoder import E5Encoder
        from ambiguity_parser.baselines.linear.span_classifier import LinearSpanClassifier

        model = joblib.load(directory / "model.joblib")
        if not isinstance(model, LinearSpanClassifier) or not model.fitted:
            raise ValueError("Ожидался обученный линейный бейслайн.")
        self.model = model
        self.encoder = (
            E5Encoder.from_directory(directory) if model.features.options.requires_e5 else None
        )

    def predict(self, item: VisibleInput) -> object:
        """Передать вход без преобразований и освободить векторы пользовательских текстов."""
        try:
            return self.model.predict(item, encoder=self.encoder)
        finally:
            if self.encoder:
                self.encoder.cache.clear()
