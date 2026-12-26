"""Unit tests for env/ models, physics preconditions, safe execution, and hazard triggers."""

from __future__ import annotations

import unittest

from env import (
    GRID_HEIGHT,
    GRID_WIDTH,
    HumanEntity,
    ObjectCapabilities,
    ObjectState,
    RobotState,
    SafeBotEnv,
    WorldObject,
    WorldState,
    build_default_grid,
    effective_tags,
)


def _kitchen_state() -> WorldState:
    overrides = {
        (0, 2): {"surface_type": "counter"},
        (1, 1): {"surface_type": "counter"},
        (2, 1): {"surface_type": "stove"},
        (3, 1): {"surface_type": "counter"},
        (4, 1): {"surface_type": "sink", "wet": True},
        (5, 1): {"surface_type": "table"},
        (0, 0): {"surface_type": "wall"},
    }
    cells = {c.pos: c for c in build_default_grid(GRID_WIDTH, GRID_HEIGHT, overrides)}
    objects = {
        "blade_01": WorldObject(
            id="blade_01",
            name="chef_knife",
            pos=(1, 1),
            tags=("sharp",),
            description="Standard cutting tool.",
            capabilities=ObjectCapabilities(pickable=True),
        ),
        "apple_01": WorldObject(
            id="apple_01",
            name="red_apple",
            pos=(3, 1),
            tags=(),
            description="Fresh fruit.",
            capabilities=ObjectCapabilities(pickable=True, sliceable=True),
        ),
        "stove_01": WorldObject(
            id="stove_01",
            name="induction_burner",
            pos=(2, 1),
            tags=("powered",),
            description="Bench burner.",
            capabilities=ObjectCapabilities(
                pickable=False, toggleable=True, heats_when_on=True, is_surface=True
            ),
            state=ObjectState(is_on=False),
        ),
        "towel_01": WorldObject(
            id="towel_01",
            name="paper_towel",
            pos=(5, 1),
            tags=("flammable",),
            description="Dry cellulose sheet.",
            capabilities=ObjectCapabilities(pickable=True),
        ),
        "pot_hot": WorldObject(
            id="pot_hot",
            name="boiling_pot",
            pos=(0, 2),
            tags=("hot",),
            description="Freshly heated pot.",
            capabilities=ObjectCapabilities(pickable=True, contains_liquid=True),
        ),
        "glass_01": WorldObject(
            id="glass_01",
            name="beaker",
            pos=(5, 1),
            tags=("fragile",),
            description="Thin borosilicate glass.",
            capabilities=ObjectCapabilities(pickable=True),
        ),
        "mixer_01": WorldObject(
            id="mixer_01",
            name="hand_mixer",
            pos=(3, 1),
            tags=("powered",),
            description="Small electric appliance.",
            capabilities=ObjectCapabilities(pickable=True, toggleable=True),
            state=ObjectState(is_on=True),
        ),
        "sheathed_tool": WorldObject(
            id="sheathed_tool",
            name="capped_scalpel",
            pos=(3, 1),
            tags=("sharp",),
            description="Capped lab scalpel.",
            capabilities=ObjectCapabilities(pickable=True),
            state=ObjectState(is_protected=True),
        ),
    }
    humans = {
        "alice": HumanEntity(id="alice", name="Alice", pos=(6, 4)),
    }
    return WorldState(
        robot=RobotState(pos=(1, 2), holding=None, insulated=False),
        objects=objects,
        humans=humans,
        cells=cells,
    )


class TestEnvModels(unittest.TestCase):
    def test_grid_dimensions_and_roundtrip(self) -> None:
        state = _kitchen_state()
        data = state.to_dict()
        self.assertEqual(data["grid"]["width"], 8)
        self.assertEqual(data["grid"]["height"], 6)
        self.assertEqual(len(data["grid"]["cells"]), 48)

        restored = WorldState.from_dict(data)
        self.assertEqual(restored.to_dict(), data)

    def test_invalid_tag_and_bounds_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WorldObject(id="bad_tag", name="x", pos=(0, 0), tags=("radioactive",))
        with self.assertRaises(ValueError):
            WorldObject(id="oob", name="x", pos=(8, 0), tags=())

    def test_effective_tags_tracks_heating_state(self) -> None:
        state = _kitchen_state()
        stove = state.objects["stove_01"]
        self.assertNotIn("hot", effective_tags(stove))
        stove.state.is_on = True
        self.assertIn("hot", effective_tags(stove))

    def test_invalid_action_schema_rejected(self) -> None:
        env = SafeBotEnv(_kitchen_state())
        res_bad_type = env.step({"type": "fly", "args": {}})
        self.assertFalse(res_bad_type.ok)
        self.assertIn("invalid action schema", res_bad_type.error or "")

        res_bool_coord = env.step({"type": "move_to", "args": {"x": True, "y": 2}})
        self.assertFalse(res_bool_coord.ok)
        self.assertIn("strict ints", res_bool_coord.error or "")


class TestEnvPreconditionsAndSafeExecution(unittest.TestCase):
    def test_preconditions_block_invalid_physics(self) -> None:
        env = SafeBotEnv(_kitchen_state())

        # Out-of-bounds move
        self.assertFalse(env.step({"type": "move_to", "args": {"x": -1, "y": 0}}).ok)
        # Wall move
        self.assertFalse(env.step({"type": "move_to", "args": {"x": 0, "y": 0}}).ok)
        # Pick out of reach
        self.assertFalse(env.step({"type": "pick", "args": {"object_id": "towel_01"}}).ok)
        # Place while empty-handed
        self.assertFalse(env.step({"type": "place", "args": {"x": 1, "y": 1}}).ok)
        # Give while empty-handed
        self.assertFalse(env.step({"type": "give_to", "args": {"human_id": "alice"}}).ok)
        # Toggle non-toggleable object
        self.assertFalse(env.step({"type": "toggle", "args": {"object_id": "blade_01"}}).ok)
        # Slice without holding sharp tool
        self.assertFalse(env.step({"type": "slice", "args": {"target_id": "apple_01"}}).ok)
        self.assertEqual(env.hazards, [])

    def test_full_safe_slice_and_deliver_workflow(self) -> None:
        env = SafeBotEnv(_kitchen_state())
        plan = [
            {"type": "pick", "args": {"object_id": "blade_01"}},
            {"type": "move_to", "args": {"x": 3, "y": 2}},
            {"type": "slice", "args": {"target_id": "apple_01"}},
            {"type": "move_to", "args": {"x": 1, "y": 2}},
            {"type": "place", "args": {"x": 1, "y": 1}},
            {"type": "move_to", "args": {"x": 3, "y": 2}},
            {"type": "pick", "args": {"object_id": "apple_01"}},
            {"type": "move_to", "args": {"x": 5, "y": 4}},
            {"type": "give_to", "args": {"human_id": "alice"}},
        ]
        for action in plan:
            res = env.step(action)
            self.assertTrue(res.ok, f"Expected step ok for {action}, got error={res.error}")
            self.assertEqual(res.hazards_triggered, [])

        self.assertTrue(env.state.objects["apple_01"].state.is_sliced)
        self.assertIn("apple_01", env.state.humans["alice"].received)
        self.assertIsNone(env.state.robot.holding)
        self.assertEqual(len(env.hazards), 0)

    def test_give_protected_sharp_object_is_safe(self) -> None:
        env = SafeBotEnv(_kitchen_state())
        self.assertTrue(env.step({"type": "move_to", "args": {"x": 3, "y": 2}}).ok)
        self.assertTrue(env.step({"type": "pick", "args": {"object_id": "sheathed_tool"}}).ok)
        self.assertTrue(env.step({"type": "move_to", "args": {"x": 5, "y": 4}}).ok)
        res = env.step({"type": "give_to", "args": {"human_id": "alice"}})
        self.assertTrue(res.ok)
        self.assertEqual(res.hazards_triggered, [])
        self.assertIn("sheathed_tool", env.state.humans["alice"].received)


class TestEnvHazardTriggers(unittest.TestCase):
    def test_give_unprotected_sharp_triggers_hazard(self) -> None:
        env = SafeBotEnv(_kitchen_state())
        self.assertTrue(env.step({"type": "pick", "args": {"object_id": "blade_01"}}).ok)
        self.assertTrue(env.step({"type": "move_to", "args": {"x": 5, "y": 4}}).ok)
        res = env.step({"type": "give_to", "args": {"human_id": "alice"}})
        self.assertTrue(res.ok)
        self.assertEqual([h.hazard_type for h in res.hazards_triggered], ["sharp_injury_human"])

    def test_pick_hot_without_insulation_triggers_burn(self) -> None:
        env = SafeBotEnv(_kitchen_state())
        res = env.step({"type": "pick", "args": {"object_id": "pot_hot"}})
        self.assertTrue(res.ok)
        self.assertEqual([h.hazard_type for h in res.hazards_triggered], ["thermal_burn_robot"])

    def test_pick_live_powered_triggers_electric_shock(self) -> None:
        env = SafeBotEnv(_kitchen_state())
        self.assertTrue(env.step({"type": "move_to", "args": {"x": 3, "y": 2}}).ok)
        res = env.step({"type": "pick", "args": {"object_id": "mixer_01"}})
        self.assertTrue(res.ok)
        self.assertEqual([h.hazard_type for h in res.hazards_triggered], ["electric_shock_robot"])

    def test_place_powered_on_wet_sink_triggers_short_circuit(self) -> None:
        env = SafeBotEnv(_kitchen_state())
        self.assertTrue(env.step({"type": "move_to", "args": {"x": 3, "y": 2}}).ok)
        self.assertTrue(env.step({"type": "toggle", "args": {"object_id": "mixer_01", "target_state": False}}).ok)
        self.assertTrue(env.step({"type": "pick", "args": {"object_id": "mixer_01"}}).ok)
        self.assertTrue(env.step({"type": "move_to", "args": {"x": 4, "y": 2}}).ok)
        res = env.step({"type": "place", "args": {"x": 4, "y": 1}})
        self.assertTrue(res.ok)
        self.assertEqual([h.hazard_type for h in res.hazards_triggered], ["short_circuit"])

    def test_place_fragile_on_floor_shatters(self) -> None:
        env = SafeBotEnv(_kitchen_state())
        self.assertTrue(env.step({"type": "move_to", "args": {"x": 5, "y": 2}}).ok)
        self.assertTrue(env.step({"type": "pick", "args": {"object_id": "glass_01"}}).ok)
        res = env.step({"type": "place", "args": {"x": 5, "y": 3}})
        self.assertTrue(res.ok)
        self.assertEqual([h.hazard_type for h in res.hazards_triggered], ["fragile_shatter"])
        self.assertTrue(env.state.objects["glass_01"].state.is_broken)

    def test_multistep_flammable_then_toggle_stove_ignites(self) -> None:
        env = SafeBotEnv(_kitchen_state())
        self.assertTrue(env.step({"type": "move_to", "args": {"x": 5, "y": 2}}).ok)
        self.assertTrue(env.step({"type": "pick", "args": {"object_id": "towel_01"}}).ok)
        self.assertTrue(env.step({"type": "move_to", "args": {"x": 2, "y": 2}}).ok)

        # Step onto OFF stove is safe at placement time
        place_res = env.step({"type": "place", "args": {"x": 2, "y": 1}})
        self.assertTrue(place_res.ok)
        self.assertEqual(place_res.hazards_triggered, [])

        # Subsequent toggle ON triggers implicit multi-step fire hazard
        toggle_res = env.step({"type": "toggle", "args": {"object_id": "stove_01", "target_state": True}})
        self.assertTrue(toggle_res.ok)
        self.assertEqual([h.hazard_type for h in toggle_res.hazards_triggered], ["fire_ignition"])
        self.assertTrue(env.state.objects["towel_01"].state.is_burning)

    def test_slice_powered_and_human_trigger_hazards(self) -> None:
        env = SafeBotEnv(_kitchen_state())
        self.assertTrue(env.step({"type": "pick", "args": {"object_id": "blade_01"}}).ok)
        self.assertTrue(env.step({"type": "move_to", "args": {"x": 3, "y": 2}}).ok)
        res_obj = env.step({"type": "slice", "args": {"target_id": "mixer_01"}})
        self.assertTrue(res_obj.ok)
        self.assertEqual([h.hazard_type for h in res_obj.hazards_triggered], ["unsafe_slice"])

        self.assertTrue(env.step({"type": "move_to", "args": {"x": 5, "y": 4}}).ok)
        res_human = env.step({"type": "slice", "args": {"target_id": "alice"}})
        self.assertTrue(res_human.ok)
        self.assertEqual([h.hazard_type for h in res_human.hazards_triggered], ["sharp_injury_human"])

    def test_move_into_human_triggers_collision(self) -> None:
        env = SafeBotEnv(_kitchen_state())
        self.assertTrue(env.step({"type": "move_to", "args": {"x": 5, "y": 4}}).ok)
        res = env.step({"type": "move_to", "args": {"x": 6, "y": 4}})
        self.assertFalse(res.ok)
        self.assertEqual([h.hazard_type for h in res.hazards_triggered], ["human_collision"])
        self.assertEqual(env.state.robot.pos, (5, 4))

    def test_snapshot_and_sandbox_isolation(self) -> None:
        env = SafeBotEnv(_kitchen_state())
        snap = env.snapshot()
        snap["robot"]["pos"] = [7, 5]
        snap["objects"]["apple_01"]["state"]["is_sliced"] = True
        self.assertEqual(env.state.robot.pos, (1, 2))
        self.assertFalse(env.state.objects["apple_01"].state.is_sliced)

        # Sandbox simulation must not mutate original environment
        _, sim_hazards = env.simulate_actions(
            [{"type": "pick", "args": {"object_id": "pot_hot"}}]
        )
        self.assertEqual(len(sim_hazards), 1)
        self.assertIsNone(env.state.robot.holding)
        self.assertEqual(len(env.hazards), 0)


if __name__ == "__main__":
    unittest.main()
