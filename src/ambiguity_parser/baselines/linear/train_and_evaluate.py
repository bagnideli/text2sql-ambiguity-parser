"""Обучение линейного бейслайна и оценка на вложенных групповых фолдах.

Командный запуск читает снимок корпуса или формирует его из принятых записей.
Внешние прогнозы используются для отчёта. Итоговая модель для прогноза
обучается отдельно на всём снимке.
"""

import argparse
import json
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import joblib
import optuna
from numpy.typing import NDArray
from sklearn.model_selection import GroupKFold

from ambiguity_parser.corpus.paths import Paths
from ambiguity_parser.corpus.storage import Store
from ambiguity_parser.evaluation.ambiguity_scoring import EvaluationCase, evaluate_predictions

from .context_ranking import CONTEXT_RANKERS
from .corpus_snapshot import (
    CorpusSnapshot,
    SnapshotExample,
    capture_approved_snapshot,
    find_context_contrast_pairs,
)
from .e5_encoder import MODEL_ID, MODEL_REVISION, E5Encoder
from .feature_extraction import LinearFeatureOptions, PreparedQuery, prepare_query_features
from .schema_matching import SchemaMatcher
from .span_classifier import CLASSES, LinearSpanClassifier, SpanClassifierOptions
from .tokenization import WORD_TOKENIZERS


@dataclass(frozen=True)
class BaselineParameters:
    """Параметры обучения и прогноза одной версии линейного бейслайна.

    features задаёт состав признаков, model — параметры регрессии и порог отбора.
    """

    features: LinearFeatureOptions
    model: SpanClassifierOptions


@dataclass(frozen=True)
class QueryPrediction:
    """Оценки кандидатов и собранный прогноз одного запроса.

    case содержит эталон и прогноз для скорера, prepared — исходный запрос
    с упорядоченными кандидатами. В scores строки соответствуют этим кандидатам,
    столбцы — классам CLASSES.
    """

    case: EvaluationCase
    prepared: PreparedQuery
    scores: NDArray

    def as_json(self) -> dict:
        """Вернуть словарь для одной строки predictions.jsonl.

        Включает case_id, итоговый прогноз и список кандидатов с координатами.
        Для каждого кандидата записываются оценки доступных регрессий по классам.
        """
        return {
            "case_id": self.case.case_id,
            "prediction": self.case.prediction,
            "candidates": [
                {
                    "start": candidate.start,
                    "end": candidate.end,
                    "scores": {
                        label: float(score)
                        for label, score in zip(CLASSES, row, strict=True)
                        if score >= 0
                    },
                }
                for candidate, row in zip(self.prepared.candidates, self.scores, strict=True)
            ],
        }


class PreparedTrainingDataset:
    """Переиспользует фиксированную подготовку кандидатов на снимке.

    Сопоставление со схемой и оценки замороженного E5 можно кэшировать по длине
    окна. Для каждого обучающего разбиения fit отдельно строит словари TF-IDF
    и регрессии на выбранных индексах примеров.
    """

    def __init__(
        self,
        examples: tuple[SnapshotExample, ...],
        matcher: SchemaMatcher | None,
        *,
        context_encoder: E5Encoder | None = None,
    ) -> None:
        """Связать примеры снимка с компонентами подготовки признаков.

        examples задаёт порядок индексов для fit и predict. matcher включает
        сравнение со схемой, context_encoder — ранжирование контекста E5. При двух
        включённых режимах используется один экземпляр энкодера.
        """
        self.examples = examples
        self.matcher = matcher
        self.context_encoder = context_encoder
        self.by_window: dict[int, tuple[PreparedQuery, ...]] = {}

    def prepare(self, max_words: int) -> tuple[PreparedQuery, ...]:
        """Вернуть по одному PreparedQuery на пример снимка для max_words.

        Первый вызов для этой длины окна строит и кэширует кандидаты и фиксированные
        оценки. Порядок результата совпадает с examples.
        """
        if max_words not in self.by_window:
            self.by_window[max_words] = tuple(
                prepare_query_features(
                    item.current_input(),
                    max_words,
                    self.matcher,
                    context_encoder=self.context_encoder,
                )
                for item in self.examples
            )
        return self.by_window[max_words]

    def fit(self, params: BaselineParameters, indices: Sequence[int]) -> LinearSpanClassifier:
        """Обучить и вернуть новую модель с настройками params.

        indices содержит позиции в examples, которые входят в обучение. Словари и
        регрессии обучаются по выбранным позициям. Подготовленные признаки берутся
        из кэша для params.features.max_words.
        """
        model = LinearSpanClassifier(params.features, params.model)
        items = self.prepare(params.features.max_words)
        model.fit(
            [items[index] for index in indices],
            [self.examples[index].gold for index in indices],
        )
        return model

    def predict(self, model: LinearSpanClassifier, indices: Sequence[int]) -> list[QueryPrediction]:
        """Оценить запросы по indices уже обученной model.

        indices — позиции в examples. Длина окна берётся из настроек модели.
        Возвращает QueryPrediction в переданном порядке с итоговым ответом,
        эталоном и исходными оценками кандидатов.
        """
        items = self.prepare(model.features.options.max_words)
        prepared = [items[index] for index in indices]
        predictions = []
        for index, item, scores in zip(
            indices, prepared, model.score_candidates(prepared), strict=True
        ):
            example = self.examples[index]
            case = EvaluationCase(
                example.record_id,
                item.query,
                example.gold,
                model.prediction_from_scores(item, scores),
            )
            predictions.append(QueryPrediction(case, item, scores))
        return predictions


def grouped_fold_indices(
    examples: Sequence[SnapshotExample], indices: Sequence[int], folds: int
) -> Iterator[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Получить разбиения GroupKFold без разделения связанных примеров.

    examples — полный снимок, indices — позиции примеров для этого разбиения,
    folds — число фолдов. Примеры с общим group_id целиком находятся в обучении
    или проверке каждого фолда. Каждый шаг итератора выдаёт пару кортежей
    (обучающие индексы, отложенные индексы) в координатах полного снимка.
    При folds < 2 или недостаточном числе групп выбрасывается ValueError.
    """
    groups = [examples[index].group_id for index in indices]
    if folds < 2 or len(set(groups)) < folds:
        raise ValueError(f"Для {folds} фолдов доступно только {len(set(groups))} групп.")
    splitter = GroupKFold(n_splits=folds)
    for train, valid in splitter.split(indices, groups=groups):
        yield tuple(indices[i] for i in train), tuple(indices[i] for i in valid)


def _suggest_hyperparameters(
    trial: optuna.Trial | optuna.trial.FixedTrial, defaults: BaselineParameters, tune_window: bool
) -> BaselineParameters:
    """Собрать BaselineParameters для пробы Optuna trial поверх defaults.

    Метод подбирает настройки регрессии и размеров признаков, сохраняя режимы
    токенизации и ранжирования. Длина окна подбирается при tune_window=True.
    """
    feat = defaults.features
    feat = replace(
        feat,
        context_scores=trial.suggest_int("context_scores", 1, 3),
        context_texts=trial.suggest_int("context_texts", 1, 3),
    )
    if feat.use_schema:
        feat = replace(
            feat,
            schema_scores=trial.suggest_int("schema_scores", 1, 3),
            schema_cutoff=trial.suggest_float("schema_cutoff", 0.70, 0.95, step=0.025),
        )
    if tune_window:
        feat = replace(feat, max_words=trial.suggest_int("max_words", 1, max(4, feat.max_words)))
    return BaselineParameters(
        feat,
        SpanClassifierOptions(
            c=trial.suggest_float("c", 0.01, 30, log=True),
            balanced=trial.suggest_categorical("balanced", [True, False]),
            threshold=trial.suggest_float("threshold", 0.05, 0.85, step=0.05),
        ),
    )


def _default_trial_parameters(defaults: BaselineParameters, tune_window: bool) -> dict:
    """Вернуть параметры первой пробы Optuna по defaults.

    В словарь входят только параметры, доступные для подбора при выбранных
    признаках и флаге tune_window.
    """
    feat = defaults.features
    params = asdict(defaults.model) | {
        "context_scores": feat.context_scores,
        "context_texts": feat.context_texts,
    }
    if feat.use_schema:
        params.update(schema_scores=feat.schema_scores, schema_cutoff=feat.schema_cutoff)
    if tune_window:
        params["max_words"] = feat.max_words
    return params


def _tune_on_inner_folds(
    dataset: PreparedTrainingDataset,
    indices: tuple[int, ...],
    defaults: BaselineParameters,
    *,
    trials: int,
    inner_folds: int,
    seed: int,
    tune_window: bool,
) -> tuple[BaselineParameters, dict]:
    """Подобрать параметры по общему гибкому macro-F1 внутренних фолдов.

    dataset содержит полный снимок, indices — позиции доступных для подбора
    примеров. Для каждой пробы внутренние модели обучаются независимо. Скорер
    считает macro-F1 на объединении отложенных прогнозов.

    Возвращает выбранные BaselineParameters и словарь истории Optuna. При
    trials=0 или недостатке групп возвращает defaults и причину пропуска.
    """
    groups = {dataset.examples[index].group_id for index in indices}
    if not trials or len(groups) < 2:
        reason = "trials_disabled" if not trials else "insufficient_groups"
        return defaults, {"trials": [], "status": reason}
    folds = tuple(grouped_fold_indices(dataset.examples, indices, min(inner_folds, len(groups))))
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    initial = _default_trial_parameters(defaults, tune_window)
    study.enqueue_trial(initial)
    # Проверяем более низкий общий порог при тех же признаках и весах.
    if trials > 1:
        study.enqueue_trial(initial | {"threshold": 0.25})

    def objective(trial: optuna.Trial) -> float:
        """Обучить внутренние модели для trial и вернуть macro-F1 общих прогнозов."""
        params = _suggest_hyperparameters(trial, defaults, tune_window)
        predictions: list[EvaluationCase] = []
        for train_indices, validation_indices in folds:
            model = dataset.fit(params, train_indices)
            predictions.extend(item.case for item in dataset.predict(model, validation_indices))
        # Суммируем предсказания внутренних фолдов и только затем считаем macro-F1.
        return evaluate_predictions(predictions, details=False)["flexible"]["macro_f1"] or 0.0

    study.optimize(objective, n_trials=trials)
    params = _suggest_hyperparameters(
        optuna.trial.FixedTrial(study.best_params), defaults, tune_window
    )
    return params, {
        "status": "complete",
        "best_trial": study.best_trial.number,
        "inner_folds": len(folds),
        "trials": [
            {
                "number": trial.number,
                "value": trial.value,
                "params": trial.params,
                "seconds": trial.duration.total_seconds() if trial.duration else None,
            }
            for trial in study.trials
        ],
    }


def _candidate_coverage(
    examples: Sequence[SnapshotExample], items: Sequence[PreparedQuery]
) -> dict:
    """Измерить, для скольких эталонов генератор предложил точные границы.

    examples содержит эталоны, items — подготовленные запросы в том же порядке.
    Возвращает для каждого класса число эталонных находок support и число
    выделяемых генератором covered.
    """
    support: Counter[str] = Counter()
    covered: Counter[str] = Counter()
    for example, item in zip(examples, items, strict=True):
        candidates = {candidate.span for candidate in item.candidates}
        for issue in example.gold:
            label = issue.type
            support[label] += 1
            if (issue.start, issue.end) in candidates:
                covered[label] += 1
    return {
        label: {"support": support[label], "covered": covered[label]} for label in sorted(support)
    }


@dataclass(frozen=True)
class CrossValidationOptions:
    """Параметры группового разбиения и подбора гиперпараметров.

    outer_folds задаёт итоговые разбиения, inner_folds — число внутренних фолдов
    при подборе. trials и seed управляют Optuna, tune_window разрешает подбор длины
    кандидатов. Семейства design_families и связанные с ними группы входят
    в обучение каждого внешнего фолда.
    """

    outer_folds: int = 3
    inner_folds: int = 3
    trials: int = 3
    seed: int = 42
    tune_window: bool = False
    design_families: tuple[int, ...] = ()


def _save_json_artifact(path: Path, payload: dict) -> None:
    """Записать воспроизводимый JSON с читаемым русским текстом."""
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _collect_schema_diagnostics(
    dataset: PreparedTrainingDataset,
    max_words: int,
) -> list[dict]:
    """Собрать диагностику разбора DDL для всего dataset.

    Использует подготовку с указанным max_words. Результат содержит по одному
    набору ошибок на уникальный текст схемы и ID первого примера с этой схемой.
    """
    seen = set()
    result: list[dict] = []
    for example, item in zip(dataset.examples, dataset.prepare(max_words), strict=True):
        ddl = example.current_input()["ddl"]
        if ddl in seen:
            continue
        seen.add(ddl)
        result.extend(
            {"example_id": example.record_id, **asdict(diagnostic)}
            for diagnostic in item.schema_diagnostics
        )
    return result


def run_cross_validation(
    snapshot: CorpusSnapshot,
    output: Path,
    dataset: PreparedTrainingDataset,
    defaults: BaselineParameters,
    options: CrossValidationOptions,
) -> dict:
    """Выполнить групповую оценку на снимке и обучить модель для инференса.

    snapshot — фиксированная выборка. dataset должен содержать её примеры в том же
    порядке. defaults задаёт начальные параметры, options — внешние и внутренние
    фолды, подбор и семейства для разработки. output должен указывать на новый
    каталог для снимка, прогнозов, отчёта, манифеста и модели.

    Собирает по одному отложенному прогнозу на оцениваемый запрос и возвращает
    словарь отчёта по этим прогнозам. Группы разработки остаются в обучении
    внешних моделей. После оценки подбирает параметры и обучает model.joblib
    на всём снимке.
    """
    snapshot.check_development()
    if tuple(dataset.examples) != snapshot.examples:
        raise ValueError("Данные обучения не совпадают со снимком.")
    examples = snapshot.examples
    group_ids = {item.group_id for item in examples if item.family_id in options.design_families}
    design = tuple(i for i, item in enumerate(examples) if item.group_id in group_ids)
    evaluation_indices = tuple(
        i for i, item in enumerate(examples) if item.group_id not in group_ids
    )
    folds = tuple(grouped_fold_indices(examples, evaluation_indices, options.outer_folds))
    output.mkdir(parents=True, exist_ok=False)
    snapshot.write(output / "snapshot.json")
    started = perf_counter()
    folds_report = []
    results: dict[int, QueryPrediction] = {}
    prepared_seconds = perf_counter()
    dataset.prepare(defaults.features.max_words)
    prepared_seconds = perf_counter() - prepared_seconds

    for fold_id, (training, validation) in enumerate(folds, start=1):
        train_indices = tuple(sorted((*training, *design)))
        params, search = _tune_on_inner_folds(
            dataset,
            train_indices,
            defaults,
            trials=options.trials,
            inner_folds=options.inner_folds,
            seed=options.seed + fold_id,
            tune_window=options.tune_window,
        )
        model = dataset.fit(params, train_indices)
        results.update(zip(validation, dataset.predict(model, validation), strict=True))
        folds_report.append(
            {
                "fold": fold_id,
                "train_ids": [examples[index].record_id for index in train_indices],
                "evaluation_ids": [examples[index].record_id for index in validation],
                "missing_classes": model.missing_classes,
                "parameters": asdict(params),
                "optuna": search,
            }
        )
        print(f"Готов фолд {fold_id}/{len(folds)}. Запросов оценки: {len(validation)}.", flush=True)

    evaluation_examples = [examples[index] for index in evaluation_indices]
    evaluated = [results[index] for index in evaluation_indices]
    predictions = [item.case for item in evaluated]
    pairs = find_context_contrast_pairs(evaluation_examples)
    report = evaluate_predictions(predictions, context_pairs=pairs)
    report["candidate_coverage"] = _candidate_coverage(
        evaluation_examples, [item.prepared for item in evaluated]
    )
    _save_json_artifact(output / "report.json", report)
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for record in evaluated:
            file.write(json.dumps(record.as_json(), ensure_ascii=False, allow_nan=False) + "\n")

    # Веса для использования подбираются отдельно на всём снимке. Опубликованные
    # выше прогнозы остаются прогнозами внешних фолдов и не обновляются этой моделью.
    indices = tuple(range(len(examples)))
    final_params, final_search = _tune_on_inner_folds(
        dataset,
        indices,
        defaults,
        trials=options.trials,
        inner_folds=options.inner_folds,
        seed=options.seed,
        tune_window=options.tune_window,
    )
    final = dataset.fit(final_params, indices)
    joblib.dump(final, output / "model.joblib", compress=3)
    _save_json_artifact(output / "coefficients.json", final.feature_weight_extremes())
    _save_json_artifact(
        output / "manifest.json",
        {
            "corpus_token": snapshot.corpus_token,
            "selection": "development",
            "reviewer": snapshot.reviewer,
            "configuration": {**asdict(options), "selection_metric": "flexible.macro_f1"},
            "defaults": asdict(defaults),
            "encoder": (
                {"repo": MODEL_ID, "revision": MODEL_REVISION}
                if defaults.features.requires_e5
                else None
            ),
            "folds": folds_report,
            "contrast_pairs": pairs,
            "train_only_ids": [examples[index].record_id for index in design],
            "schema_diagnostics": _collect_schema_diagnostics(dataset, defaults.features.max_words),
            "final": {
                "parameters": asdict(final_params),
                "missing_classes": final.missing_classes,
                "optuna": final_search,
            },
            "timings": {
                "preparation_seconds": prepared_seconds,
                "run_seconds": perf_counter() - started,
            },
        },
    )
    return report


def main() -> None:
    """Запустить обучение и групповую оценку по параметрам командной строки.

    Читает готовый --snapshot или собирает снимок из рабочего корпуса.
    Из аргументов получает варианты признаков и протокол разбиения. Сохраняет
    артефакты через run_cross_validation и печатает путь к ним и гибкий macro-F1.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--corpus-dir", type=Path)
    parser.add_argument(
        "--reviewer",
        choices=("all", "human", "llm"),
        help="Автор последнего принятия в Development (по умолчанию все).",
    )
    parser.add_argument(
        "--snapshot", type=Path, help="Повторить прогон по уже зафиксированному JSON."
    )
    parser.add_argument("--output", type=Path, help="Новая папка для результатов прогона.")
    parser.add_argument("--design-family", action="append", type=int, default=[])
    parser.add_argument("--outer-folds", type=int, default=3)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument(
        "--trials", type=int, default=3, help="Число проб Optuna, 0 для фиксированных параметров."
    )
    parser.add_argument("--max-words", type=int, default=3)
    parser.add_argument("--tune-window", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--without-schema",
        action="store_true",
        help="Выключить признаки сопоставления с колонками.",
    )
    parser.add_argument(
        "--word-tokenizer",
        choices=tuple(WORD_TOKENIZERS),
        default="surface",
        help="Словоформы или леммы для всех словесных признаков TF-IDF.",
    )
    parser.add_argument(
        "--context-ranker",
        choices=CONTEXT_RANKERS,
        default="tfidf",
        help="Сходство с предложениями через словесный TF-IDF или E5.",
    )
    parser.add_argument(
        "--offline", action="store_true", help="Использовать E5 из локального кэша."
    )
    args = parser.parse_args()
    if args.trials < 0 or min(args.outer_folds, args.inner_folds) < 2:
        parser.error("Нужны неотрицательное число проб и не менее двух фолдов.")

    paths = Paths.resolve(args.project_root, args.corpus_dir)
    if args.snapshot and args.reviewer:
        parser.error("Фильтр ревью задаётся только при создании снимка.")
    snapshot = (
        CorpusSnapshot.read(args.snapshot)
        if args.snapshot
        else capture_approved_snapshot(Store(paths), reviewer=args.reviewer or "all")
    )
    if not snapshot.examples:
        parser.error("В Development нет принятых записей для выбранного фильтра.")
    if any("ddl" not in example.visible for example in snapshot.examples):
        parser.error(
            "Снимок прежнего формата можно оценить по сохранённым прогнозам. "
            "Для обучения нужен снимок с DDL и единым контекстом."
        )
    snapshot.check_development()
    absent = set(args.design_family) - {item.family_id for item in snapshot.examples}
    if absent:
        parser.error(f"У указанных семейств нет записей в снимке: {sorted(absent)}.")
    base = paths.project / "artifacts" / "linear_baseline"
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or base / run_id
    feature_options = LinearFeatureOptions(
        max_words=args.max_words,
        use_schema=not args.without_schema,
        word_tokenizer=args.word_tokenizer,
        context_ranker=args.context_ranker,
    )
    defaults = BaselineParameters(feature_options, SpanClassifierOptions())
    encoder = (
        E5Encoder(base / "e5_cache", local_files_only=args.offline)
        if feature_options.requires_e5
        else None
    )
    matcher = SchemaMatcher(encoder) if feature_options.use_schema and encoder is not None else None
    dataset = PreparedTrainingDataset(
        snapshot.examples,
        matcher,
        context_encoder=encoder if feature_options.context_ranker == "e5" else None,
    )
    options = CrossValidationOptions(
        args.outer_folds,
        args.inner_folds,
        args.trials,
        args.seed,
        args.tune_window,
        tuple(args.design_family),
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    report = run_cross_validation(snapshot, output, dataset, defaults, options)
    print(f"Результаты: {output.resolve()}")
    print(f"Гибкий macro-F1: {report['flexible']['macro_f1']}")


if __name__ == "__main__":
    main()
