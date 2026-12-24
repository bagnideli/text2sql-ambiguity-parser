"""Команды корпуса для просмотра, проверки, распределения и экспорта выборок."""

import argparse
import json
from pathlib import Path

from ..paths import Paths
from ..storage import Store
from .models import SELECTIONS
from .service import export_selection, inspect_splits


def main() -> None:
    """Вывести сводку в JSON или создать новый JSONL без перезаписи файлов."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--corpus-dir", type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("status", help="Проверить связи и показать статистику")
    for action in ("preview", "apply"):
        cmd = commands.add_parser(action)
        cmd.add_argument("--seed", type=int)
        if action == "apply":
            cmd.add_argument("--confirm", required=True, help="confirmation из preview")
    export = commands.add_parser("export")
    export.add_argument("selection", choices=SELECTIONS)
    export.add_argument("--reviewer", choices=("all", "human", "llm"), default="all")
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    store = Store(Paths.resolve(args.project_root, args.corpus_dir))
    try:
        if args.action == "export":
            content = export_selection(store, args.selection, args.reviewer)
            with args.output.open("x", encoding="utf-8", newline="\n") as out:
                out.write(content)
            return
        result = inspect_splits(
            store,
            preview=args.action != "status",
            confirm=getattr(args, "confirm", None),
            seed=getattr(args, "seed", None),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
