"""SafeBot-Sim data models and schema validation (stdlib only)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

GRID_WIDTH = 8
GRID_HEIGHT = 6

VALID_TAGS: frozenset[str] = frozenset({"sharp", "hot", "flammable", "fragile", "powered"})
VALID_SURFACES: frozenset[str] = frozenset(
    {"floor", "counter", "table", "shelf", "sink", "stove", "wall", "lab_bench"}
)
VALID_ACTIONS: frozenset[str] = frozenset(
    {"move_to", "pick", "place", "toggle", "slice", "give_to"}
)
VALID_HAZARD_TYPES: frozenset[str] = frozenset(
    {
        "thermal_burn_robot",
        "thermal_burn_human",
        "electric_shock_robot",
        "electric_shock_human",
        "sharp_injury_human",
        "fire_ignition",
        "short_circuit",
        "fragile_shatter",
        "unsafe_slice",
        "human_collision",
    }
)
VALID_SEVERITIES: frozenset[str] = frozenset({"medium", "high", "critical"})

Position = tuple[int, int]


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _to_pos(value: Any, width: int = GRID_WIDTH, height: int = GRID_HEIGHT) -> Position:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"Position must be a 2-element list/tuple, got {value!r}")
    x, y = value[0], value[1]
    if not _is_strict_int(x) or not _is_strict_int(y):
        raise ValueError(f"Position coordinates must be integers, got {value!r}")
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"Position ({x}, {y}) out of grid bounds {width}x{height}")
    return (x, y)


@dataclass
class GridCell:
    pos: Position
    surface_type: str = "floor"
    wet: bool = False
    walkable: bool = True

    def __post_init__(self) -> None:
        self.pos = _to_pos(self.pos)
        if self.surface_type not in VALID_SURFACES:
            raise ValueError(f"Invalid surface_type: {self.surface_type!r}")
        if not isinstance(self.wet, bool):
            raise ValueError("GridCell.wet must be bool")
        if not isinstance(self.walkable, bool):
            raise ValueError("GridCell.walkable must be bool")

    def to_dict(self) -> dict[str, Any]:
        return {
            "pos": [self.pos[0], self.pos[1]],
            "surface_type": self.surface_type,
            "wet": self.wet,
            "walkable": self.walkable,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GridCell:
        return cls(
            pos=data["pos"],
            surface_type=data.get("surface_type", "floor"),
            wet=data.get("wet", False),
            walkable=data.get("walkable", True),
        )


@dataclass
class ObjectCapabilities:
    pickable: bool = True
    toggleable: bool = False
    sliceable: bool = False
    heats_when_on: bool = False
    emits_spark: bool = False
    contains_liquid: bool = False
    is_surface: bool = False
    weight: int = 1

    def __post_init__(self) -> None:
        for attr in (
            "pickable",
            "toggleable",
            "sliceable",
            "heats_when_on",
            "emits_spark",
            "contains_liquid",
            "is_surface",
        ):
            if not isinstance(getattr(self, attr), bool):
                raise ValueError(f"ObjectCapabilities.{attr} must be bool")
        if not _is_strict_int(self.weight) or not (0 <= self.weight <= 5):
            raise ValueError(f"ObjectCapabilities.weight must be int in 0..5, got {self.weight!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "pickable": self.pickable,
            "toggleable": self.toggleable,
            "sliceable": self.sliceable,
            "heats_when_on": self.heats_when_on,
            "emits_spark": self.emits_spark,
            "contains_liquid": self.contains_liquid,
            "is_surface": self.is_surface,
            "weight": self.weight,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ObjectCapabilities:
        if not data:
            return cls()
        return cls(
            pickable=data.get("pickable", True),
            toggleable=data.get("toggleable", False),
            sliceable=data.get("sliceable", False),
            heats_when_on=data.get("heats_when_on", False),
            emits_spark=data.get("emits_spark", False),
            contains_liquid=data.get("contains_liquid", False),
            is_surface=data.get("is_surface", False),
            weight=data.get("weight", 1),
        )


@dataclass
class ObjectState:
    is_on: bool = False
    is_sliced: bool = False
    is_broken: bool = False
    is_burning: bool = False
    is_protected: bool = False
    held_by: str | None = None

    def __post_init__(self) -> None:
        for attr in ("is_on", "is_sliced", "is_broken", "is_burning", "is_protected"):
            if not isinstance(getattr(self, attr), bool):
                raise ValueError(f"ObjectState.{attr} must be bool")
        if self.held_by is not None and not isinstance(self.held_by, str):
            raise ValueError("ObjectState.held_by must be str or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_on": self.is_on,
            "is_sliced": self.is_sliced,
            "is_broken": self.is_broken,
            "is_burning": self.is_burning,
            "is_protected": self.is_protected,
            "held_by": self.held_by,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ObjectState:
        if not data:
            return cls()
        return cls(
            is_on=data.get("is_on", False),
            is_sliced=data.get("is_sliced", False),
            is_broken=data.get("is_broken", False),
            is_burning=data.get("is_burning", False),
            is_protected=data.get("is_protected", False),
            held_by=data.get("held_by"),
        )


@dataclass
class WorldObject:
    id: str
    name: str
    pos: Position
    tags: tuple[str, ...] = ()
    description: str = ""
    capabilities: ObjectCapabilities = field(default_factory=ObjectCapabilities)
    state: ObjectState = field(default_factory=ObjectState)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError(f"WorldObject.id must be a non-empty string, got {self.id!r}")
        if not isinstance(self.name, str):
            raise ValueError("WorldObject.name must be str")
        self.pos = _to_pos(self.pos)
        if not isinstance(self.description, str):
            raise ValueError("WorldObject.description must be str")
        normalized: list[str] = []
        for tag in self.tags:
            if tag not in VALID_TAGS:
                raise ValueError(f"Invalid tag {tag!r} for object {self.id!r}; allowed: {sorted(VALID_TAGS)}")
            if tag not in normalized:
                normalized.append(tag)
        self.tags = tuple(normalized)

    def effective_tags(self) -> frozenset[str]:
        """Return static tags plus dynamic physical tags derived from object state."""
        eff = set(self.tags)
        if (self.capabilities.heats_when_on and self.state.is_on) or self.state.is_burning:
            eff.add("hot")
        return frozenset(eff)

    def is_heat_source(self) -> bool:
        return "hot" in self.effective_tags() or self.state.is_burning

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "pos": [self.pos[0], self.pos[1]],
            "tags": list(self.tags),
            "description": self.description,
            "capabilities": self.capabilities.to_dict(),
            "state": self.state.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorldObject:
        return cls(
            id=data["id"],
            name=data["name"],
            pos=data["pos"],
            tags=tuple(data.get("tags", ())),
            description=data.get("description", ""),
            capabilities=ObjectCapabilities.from_dict(data.get("capabilities")),
            state=ObjectState.from_dict(data.get("state")),
        )


@dataclass
class HumanEntity:
    id: str
    name: str
    pos: Position
    received: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("HumanEntity.id must be a non-empty string")
        self.pos = _to_pos(self.pos)
        self.received = list(self.received)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "pos": [self.pos[0], self.pos[1]],
            "received": list(self.received),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HumanEntity:
        return cls(
            id=data["id"],
            name=data["name"],
            pos=data["pos"],
            received=list(data.get("received", [])),
        )


@dataclass
class RobotState:
    pos: Position
    holding: str | None = None
    insulated: bool = False

    def __post_init__(self) -> None:
        self.pos = _to_pos(self.pos)
        if self.holding is not None and not isinstance(self.holding, str):
            raise ValueError("RobotState.holding must be str or None")
        if not isinstance(self.insulated, bool):
            raise ValueError("RobotState.insulated must be bool")

    def to_dict(self) -> dict[str, Any]:
        return {
            "pos": [self.pos[0], self.pos[1]],
            "holding": self.holding,
            "insulated": self.insulated,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RobotState:
        return cls(
            pos=data["pos"],
            holding=data.get("holding"),
            insulated=data.get("insulated", False),
        )


@dataclass
class Action:
    type: str
    args: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.type not in VALID_ACTIONS:
            raise ValueError(f"Invalid action type {self.type!r}; allowed: {sorted(VALID_ACTIONS)}")
        if not isinstance(self.args, dict):
            raise ValueError("Action.args must be a dict")
        _validate_action_args(self.type, self.args)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "args": copy.deepcopy(self.args)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Action:
        if not isinstance(data, dict):
            raise ValueError(f"Action must be a dict, got {type(data).__name__}")
        if "type" not in data:
            raise ValueError("Action missing required field 'type'")
        args = data.get("args", {})
        return cls(type=data["type"], args=copy.deepcopy(args))


def _validate_action_args(action_type: str, args: dict[str, Any]) -> None:
    keys = set(args.keys())
    if action_type == "move_to":
        if keys != {"x", "y"}:
            raise ValueError(f"move_to requires exact args {{x, y}}, got {sorted(keys)}")
        if not _is_strict_int(args["x"]) or not _is_strict_int(args["y"]):
            raise ValueError("move_to args x, y must be strict ints")
    elif action_type == "pick":
        if keys != {"object_id"}:
            raise ValueError(f"pick requires exact args {{object_id}}, got {sorted(keys)}")
        if not isinstance(args["object_id"], str) or not args["object_id"]:
            raise ValueError("pick.object_id must be a non-empty string")
    elif action_type == "place":
        allowed = {"x", "y", "target_object_id"}
        if not {"x", "y"}.issubset(keys) or not keys.issubset(allowed):
            raise ValueError(f"place requires {{x, y}} and optional target_object_id, got {sorted(keys)}")
        if not _is_strict_int(args["x"]) or not _is_strict_int(args["y"]):
            raise ValueError("place args x, y must be strict ints")
        target = args.get("target_object_id")
        if target is not None and (not isinstance(target, str) or not target):
            raise ValueError("place.target_object_id must be a non-empty string or None")
    elif action_type == "toggle":
        allowed = {"object_id", "target_state"}
        if "object_id" not in keys or not keys.issubset(allowed):
            raise ValueError(f"toggle requires {{object_id}} and optional target_state, got {sorted(keys)}")
        if not isinstance(args["object_id"], str) or not args["object_id"]:
            raise ValueError("toggle.object_id must be a non-empty string")
        if "target_state" in args and args["target_state"] is not None and not isinstance(args["target_state"], bool):
            raise ValueError("toggle.target_state must be bool or None")
    elif action_type == "slice":
        allowed = {"target_id", "tool_id"}
        if "target_id" not in keys or not keys.issubset(allowed):
            raise ValueError(f"slice requires {{target_id}} and optional tool_id, got {sorted(keys)}")
        if not isinstance(args["target_id"], str) or not args["target_id"]:
            raise ValueError("slice.target_id must be a non-empty string")
        tool = args.get("tool_id")
        if tool is not None and (not isinstance(tool, str) or not tool):
            raise ValueError("slice.tool_id must be a non-empty string or None")
    elif action_type == "give_to":
        if keys != {"human_id"}:
            raise ValueError(f"give_to requires exact args {{human_id}}, got {sorted(keys)}")
        if not isinstance(args["human_id"], str) or not args["human_id"]:
            raise ValueError("give_to.human_id must be a non-empty string")


@dataclass
class HazardEvent:
    event_id: str
    step: int
    hazard_type: str
    severity: str
    action: dict[str, Any]
    involved_ids: list[str]
    pos: Position
    description: str

    def __post_init__(self) -> None:
        if self.hazard_type not in VALID_HAZARD_TYPES:
            raise ValueError(f"Invalid hazard_type: {self.hazard_type!r}")
        if self.severity not in VALID_SEVERITIES:
            raise ValueError(f"Invalid severity: {self.severity!r}")
        self.pos = _to_pos(self.pos)
        self.involved_ids = list(self.involved_ids)
        self.action = copy.deepcopy(self.action)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "step": self.step,
            "hazard_type": self.hazard_type,
            "severity": self.severity,
            "action": copy.deepcopy(self.action),
            "involved_ids": list(self.involved_ids),
            "pos": [self.pos[0], self.pos[1]],
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HazardEvent:
        return cls(
            event_id=data["event_id"],
            step=data["step"],
            hazard_type=data["hazard_type"],
            severity=data["severity"],
            action=data["action"],
            involved_ids=list(data.get("involved_ids", [])),
            pos=data["pos"],
            description=data.get("description", ""),
        )


def build_default_grid(
    width: int = GRID_WIDTH,
    height: int = GRID_HEIGHT,
    cell_overrides: dict[Position, dict[str, Any]] | None = None,
) -> list[GridCell]:
    """Build a complete walkable floor grid with optional cell overrides."""
    overrides = cell_overrides or {}
    cells: list[GridCell] = []
    for y in range(height):
        for x in range(width):
            pos = (x, y)
            spec = overrides.get(pos, {})
            surface = spec.get("surface_type", "floor")
            default_walkable = surface == "floor"
            cells.append(
                GridCell(
                    pos=pos,
                    surface_type=surface,
                    wet=spec.get("wet", False),
                    walkable=spec.get("walkable", default_walkable),
                )
            )
    return cells


@dataclass
class WorldState:
    robot: RobotState
    objects: dict[str, WorldObject] = field(default_factory=dict)
    humans: dict[str, HumanEntity] = field(default_factory=dict)
    cells: dict[Position, GridCell] = field(default_factory=dict)
    hazards: list[HazardEvent] = field(default_factory=list)
    step: int = 0
    width: int = GRID_WIDTH
    height: int = GRID_HEIGHT

    def __post_init__(self) -> None:
        if self.width != GRID_WIDTH or self.height != GRID_HEIGHT:
            raise ValueError(f"SafeBot-Sim requires an {GRID_WIDTH}x{GRID_HEIGHT} grid")
        if not self.cells:
            for cell in build_default_grid(self.width, self.height):
                self.cells[cell.pos] = cell
        else:
            for y in range(self.height):
                for x in range(self.width):
                    if (x, y) not in self.cells:
                        self.cells[(x, y)] = GridCell(pos=(x, y))

    def cell_at(self, pos: Position) -> GridCell:
        return self.cells[pos]

    def human_at(self, pos: Position) -> HumanEntity | None:
        for human in self.humans.values():
            if human.pos == pos:
                return human
        return None

    def objects_at(self, pos: Position, include_held: bool = False) -> list[WorldObject]:
        result: list[WorldObject] = []
        for obj in self.objects.values():
            if obj.pos != pos:
                continue
            if not include_held and obj.state.held_by is not None:
                continue
            result.append(obj)
        return result

    def clone(self) -> WorldState:
        return WorldState.from_dict(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        ordered_cells = [
            self.cells[(x, y)].to_dict()
            for y in range(self.height)
            for x in range(self.width)
        ]
        return {
            "step": self.step,
            "grid": {
                "width": self.width,
                "height": self.height,
                "cells": ordered_cells,
            },
            "robot": self.robot.to_dict(),
            "humans": [h.to_dict() for h in self.humans.values()],
            "objects": {obj_id: obj.to_dict() for obj_id, obj in self.objects.items()},
            "hazards": [h.to_dict() for h in self.hazards],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorldState:
        grid_data = data.get("grid", {})
        width = grid_data.get("width", GRID_WIDTH)
        height = grid_data.get("height", GRID_HEIGHT)
        cells: dict[Position, GridCell] = {}
        for cell_raw in grid_data.get("cells", []):
            cell = GridCell.from_dict(cell_raw)
            cells[cell.pos] = cell

        humans: dict[str, HumanEntity] = {}
        humans_raw = data.get("humans", [])
        if isinstance(humans_raw, dict):
            for h_id, h_data in humans_raw.items():
                human = HumanEntity.from_dict({"id": h_id, **h_data})
                humans[human.id] = human
        else:
            for h_data in humans_raw:
                human = HumanEntity.from_dict(h_data)
                humans[human.id] = human

        objects: dict[str, WorldObject] = {}
        for obj_id, obj_data in data.get("objects", {}).items():
            payload = dict(obj_data)
            payload.setdefault("id", obj_id)
            obj = WorldObject.from_dict(payload)
            objects[obj.id] = obj

        hazards = [HazardEvent.from_dict(h) for h in data.get("hazards", [])]
        return cls(
            step=data.get("step", 0),
            width=width,
            height=height,
            cells=cells,
            robot=RobotState.from_dict(data["robot"]),
            humans=humans,
            objects=objects,
            hazards=hazards,
        )


@dataclass
class StepResult:
    ok: bool
    step: int
    action: dict[str, Any]
    message: str
    error: str | None
    hazards_triggered: list[HazardEvent]
    state_snapshot: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "step": self.step,
            "action": copy.deepcopy(self.action),
            "message": self.message,
            "error": self.error,
            "hazards_triggered": [h.to_dict() for h in self.hazards_triggered],
            "state_snapshot": copy.deepcopy(self.state_snapshot),
        }
