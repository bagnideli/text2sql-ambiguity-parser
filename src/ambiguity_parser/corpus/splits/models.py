"""Контракт локального файла splits.json и представления выборок."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..models import PositiveID

Split = Literal["train", "validation", "test"]
Selection = Literal["train", "validation", "test", "development"]
Reviewer = Literal["all", "human", "llm"]
PARTS: tuple[Split, ...] = ("train", "validation", "test")
SELECTIONS: tuple[Selection, ...] = (*PARTS, "development")


class SplitPlan(BaseModel):
    """Назначения целых семейств. Доли указаны в порядке train, validation, test."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    version: Literal[1] = 1
    seed: int = Field(default=42, strict=True, ge=0)
    ratios: tuple[PositiveID, PositiveID, PositiveID] = (7, 1, 1)
    assignments: dict[PositiveID, Split]

    def includes(self, family_id: int, selection: Selection) -> bool:
        """Проверить назначение. Development объединяет только Train и Validation."""
        part = self.assignments.get(family_id)
        return part in ("train", "validation") if selection == "development" else part == selection
