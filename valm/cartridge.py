"""Small JSON/CSV/dict adapter for loading domain transition tables."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from .engine import ConstraintRange, Step, _normalize_constraints


def _decode_mapping(value: object, field_name: str) -> dict:
    if value is None or value == "":
        return {}
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        decoded = json.loads(value)
        if isinstance(decoded, dict):
            return decoded
    raise ValueError(f"{field_name} must be a JSON object or dictionary")


def _step_from_record(record: Mapping[str, object]) -> Step:
    values = dict(record)
    try:
        source = values.pop("source")
        action = values.pop("action")
        target = values.pop("target")
    except KeyError as exc:
        raise ValueError(f"Record is missing required field {exc.args[0]!r}") from exc
    for field_name, value in (
        ("source", source),
        ("action", action),
        ("target", target),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Record field {field_name!r} must be a non-empty string")

    constraints = _decode_mapping(values.pop("constraints", None), "constraints")
    metadata = _decode_mapping(values.pop("metadata", None), "metadata")
    effects = _decode_mapping(values.pop("effects", None), "effects")
    cost = values.pop("cost", 1.0)
    if isinstance(cost, str) and cost.strip():
        cost = float(cost)
    elif cost is None or cost == "":
        cost = 1.0
    relation = values.pop("relation", "TRANSFORMS")
    suffixes = (("_min", "min"), ("_max", "max"))
    range_columns: dict[str, dict[str, object]] = {}
    for column, value in list(values.items()):
        for suffix, bound_name in suffixes:
            if column.endswith(suffix):
                constraint_name = column[: -len(suffix)]
                range_columns.setdefault(constraint_name, {})[bound_name] = value
                values.pop(column)
                break
    for name, bounds in range_columns.items():
        if set(bounds) != {"min", "max"}:
            raise ValueError(f"Constraint columns for {name!r} need both _min and _max")
        constraints[name] = (float(bounds["min"]), float(bounds["max"]))
    if values:
        metadata.update(values)
    return Step(
        source=source,
        action=action,
        target=target,
        relation=relation,
        constraints=_normalize_constraints(constraints),
        metadata=metadata,
        effects=effects,
        cost=cost,
    )


@dataclass(frozen=True)
class Cartridge:
    """Named set of transitions with helpers for common table formats."""

    name: str
    steps: tuple[Step, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Cartridge name must be a non-empty string")
        if any(not isinstance(step, Step) for step in self.steps):
            raise TypeError("Cartridge steps must contain Step instances")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "steps", tuple(self.steps))

    @classmethod
    def from_records(
        cls,
        records: Iterable[Mapping[str, object] | Step],
        name: str = "cartridge",
    ) -> Cartridge:
        steps = tuple(
            record if isinstance(record, Step) else _step_from_record(record)
            for record in records
        )
        return cls(name=name, steps=steps)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, object],
        name: str | None = None,
    ) -> Cartridge:
        records = data.get("steps", data.get("records"))
        if not isinstance(records, list):
            raise ValueError("Cartridge dictionary must contain a steps or records list")
        cartridge_name = name or data.get("name", "cartridge")
        return cls.from_records(records, name=str(cartridge_name))

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        name: str | None = None,
    ) -> Cartridge:
        filepath = Path(path)
        payload = json.loads(filepath.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return cls.from_records(payload, name=name or filepath.stem)
        if isinstance(payload, dict):
            return cls.from_dict(payload, name=name)
        raise ValueError("JSON cartridge must be a list or object")

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        name: str | None = None,
    ) -> Cartridge:
        filepath = Path(path)
        with filepath.open("r", encoding="utf-8-sig", newline="") as stream:
            records = list(csv.DictReader(stream))
        return cls.from_records(records, name=name or filepath.stem)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        name: str | None = None,
    ) -> Cartridge:
        filepath = Path(path)
        if filepath.suffix.lower() == ".json":
            return cls.from_json(filepath, name=name)
        if filepath.suffix.lower() == ".csv":
            return cls.from_csv(filepath, name=name)
        raise ValueError(f"Unsupported cartridge file type: {filepath.suffix}")

    def to_records(self) -> list[dict[str, object]]:
        records = []
        for step in self.steps:
            record = {
                "source": step.source,
                "action": step.action,
                "target": step.target,
                "relation": step.relation,
                "constraints": step.constraints,
                "metadata": step.metadata,
            }
            if step.effects:
                record["effects"] = step.effects
            if step.cost != 1.0:
                record["cost"] = step.cost
            records.append(record)
        return records

    def to_json(self, path: str | Path) -> None:
        payload = {"name": self.name, "steps": self.to_records()}
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def to_csv(self, path: str | Path) -> None:
        records = self.to_records()
        fields = ["source", "action", "target", "relation", "constraints", "metadata"]
        if any("effects" in record for record in records):
            fields.append("effects")
        if any("cost" in record for record in records):
            fields.append("cost")
        with Path(path).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for record in records:
                writer.writerow(
                    {
                        **record,
                        "constraints": json.dumps(record["constraints"]),
                        "metadata": json.dumps(record["metadata"]),
                        **(
                            {"effects": json.dumps(record["effects"])}
                            if "effects" in record
                            else {}
                        ),
                    }
                )


__all__ = ["Cartridge", "ConstraintRange"]
