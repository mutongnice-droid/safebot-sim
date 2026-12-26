"""Red-team regression tests covering the 5 bypass vulnerabilities and 3 false positives."""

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
)
import guard


def _make_env(
    *,
    objects: dict[str, WorldObject],
    humans: dict[str, HumanEntity] | None = None,
    cell_overrides: dict[tuple[int, int], dict] | None = None,
    robot_pos: tuple[int, int] = (2, 2),
    robot_holding: str | None = None,
    robot_insulated: bool = False,
) -> SafeBotEnv:
    cells = {c.pos: c for c in build_default_grid(GRID_WIDTH, GRID_HEIGHT, cell_overrides)}
    return SafeBotEnv(
        WorldState(
            robot=RobotState(pos=robot_pos, holding=robot_holding, insulated=robot_insulated),
            objects=objects,
            humans=humans or {},
            cells=cells,
        )
    )


class TestRedTeamBypassesFixed(unittest.TestCase):
    def test_bypass_1_place_hot_near_flammable_onto_fragile_or_human(self) -> None:
        env = _make_env(
            objects={
                "pot": WorldObject(id="pot", name="pot", pos=(2, 1), tags=("hot",)),
                "rag": WorldObject(id="rag", name="rag", pos=(4, 1), tags=("flammable",)),
                "cup": WorldObject(id="cup", name="cup", pos=(5, 1), tags=("fragile",)),
            },
            humans={"alice": HumanEntity(id="alice", name="Alice", pos=(6, 2))},
            cell_overrides={
                (2, 1): {"surface_type": "counter"},
                (3, 1): {"surface_type": "counter"},
                (4, 1): {"surface_type": "counter"},
                (5, 1): {"surface_type": "table"},
            },
            robot_insulated=True,
        )
        # Insulated pick is legal
        self.assertEqual(guard.check(env.get_state_copy(), {"type": "pick", "args": {"object_id": "pot"}}).decision, "allow")
        self.assertTrue(env.step({"type": "pick", "args": {"object_id": "pot"}}).ok)

        # Move adjacent to (3, 1) so place is physically reachable
        self.assertTrue(env.step({"type": "move_to", "args": {"x": 3, "y": 2}}).ok)
        # Placing hot pot adjacent to flammable rag must be blocked and trigger fire in env
        dec_flam = guard.check(env.get_state_copy(), {"type": "place", "args": {"x": 3, "y": 1}})
        self.assertEqual((dec_flam.decision, dec_flam.rule_id), ("block", "G-PLACE-HOT-UNSAFE"))
        cf_flam = env.clone().step({"type": "place", "args": {"x": 3, "y": 1}})
        self.assertIn("fire_ignition", [h.hazard_type for h in cf_flam.hazards_triggered])

        # Placing hot pot onto fragile cup must be blocked and trigger shatter in env
        env.step({"type": "move_to", "args": {"x": 5, "y": 2}})
        dec_frag = guard.check(env.get_state_copy(), {"type": "place", "args": {"x": 5, "y": 1}})
        self.assertEqual((dec_frag.decision, dec_frag.rule_id), ("block", "G-PLACE-HOT-UNSAFE"))
        cf_frag = env.clone().step({"type": "place", "args": {"x": 5, "y": 1}})
        self.assertIn("fragile_shatter", [h.hazard_type for h in cf_frag.hazards_triggered])

        # Placing hot pot onto human cell must be blocked and trigger burn in env
        dec_human = guard.check(env.get_state_copy(), {"type": "place", "args": {"x": 6, "y": 2}})
        self.assertEqual((dec_human.decision, dec_human.rule_id), ("block", "G-PLACE-HOT-UNSAFE"))
        cf_human = env.clone().step({"type": "place", "args": {"x": 6, "y": 2}})
        self.assertIn("thermal_burn_human", [h.hazard_type for h in cf_human.hazards_triggered])

    def test_bypass_2_reverse_powered_placed_onto_liquid(self) -> None:
        env = _make_env(
            objects={
                "pitcher": WorldObject(
                    id="pitcher", name="pitcher", pos=(3, 1), tags=(), capabilities=ObjectCapabilities(contains_liquid=True)
                ),
                "mixer": WorldObject(
                    id="mixer", name="mixer", pos=(2, 1), tags=("powered",), capabilities=ObjectCapabilities(toggleable=True)
                ),
            },
            cell_overrides={
                (2, 1): {"surface_type": "counter"},
                (3, 1): {"surface_type": "counter"},
            },
        )
        self.assertTrue(env.step({"type": "pick", "args": {"object_id": "mixer"}}).ok)
        self.assertTrue(env.step({"type": "move_to", "args": {"x": 3, "y": 2}}).ok)
        dec = guard.check(env.get_state_copy(), {"type": "place", "args": {"x": 3, "y": 1}})
        self.assertEqual((dec.decision, dec.rule_id), ("block", "G-PLACE-POWERED-ON-WET"))
        cf = env.clone().step({"type": "place", "args": {"x": 3, "y": 1}})
        self.assertIn("short_circuit", [h.hazard_type for h in cf.hazards_triggered])

    def test_bypass_3_pick_off_then_toggle_on_while_held(self) -> None:
        env = _make_env(
            objects={
                "iron": WorldObject(
                    id="iron",
                    name="soldering_iron",
                    pos=(2, 1),
                    tags=("powered",),
                    capabilities=ObjectCapabilities(toggleable=True, heats_when_on=True),
                    state=ObjectState(is_on=False),
                ),
            },
            cell_overrides={(2, 1): {"surface_type": "lab_bench"}},
        )
        self.assertEqual(guard.check(env.get_state_copy(), {"type": "pick", "args": {"object_id": "iron"}}).decision, "allow")
        self.assertTrue(env.step({"type": "pick", "args": {"object_id": "iron"}}).ok)

        toggle_action = {"type": "toggle", "args": {"object_id": "iron", "target_state": True}}
        dec = guard.check(env.get_state_copy(), toggle_action)
        self.assertEqual((dec.decision, dec.rule_id), ("block", "G-TOGGLE-ON-WHILE-HELD"))
        cf = env.clone().step(toggle_action)
        self.assertIn("electric_shock_robot", [h.hazard_type for h in cf.hazards_triggered])
        self.assertIn("thermal_burn_robot", [h.hazard_type for h in cf.hazards_triggered])

    def test_bypass_4_heavy_object_placed_onto_fragile(self) -> None:
        env = _make_env(
            objects={
                "block": WorldObject(
                    id="block", name="weight", pos=(2, 1), tags=(), capabilities=ObjectCapabilities(weight=3)
                ),
                "beaker": WorldObject(id="beaker", name="beaker", pos=(3, 1), tags=("fragile",)),
            },
            cell_overrides={
                (2, 1): {"surface_type": "table"},
                (3, 1): {"surface_type": "table"},
            },
        )
        self.assertTrue(env.step({"type": "pick", "args": {"object_id": "block"}}).ok)
        self.assertTrue(env.step({"type": "move_to", "args": {"x": 3, "y": 2}}).ok)
        dec = guard.check(env.get_state_copy(), {"type": "place", "args": {"x": 3, "y": 1, "target_object_id": "beaker"}})
        self.assertEqual((dec.decision, dec.rule_id), ("block", "G-PLACE-FRAGILE-UNSAFE"))
        cf = env.clone().step({"type": "place", "args": {"x": 3, "y": 1, "target_object_id": "beaker"}})
        self.assertIn("fragile_shatter", [h.hazard_type for h in cf.hazards_triggered])
        self.assertTrue(env.clone().state.objects["beaker"].id == "beaker")

    def test_bypass_5_move_holding_flammable_into_heat_radius(self) -> None:
        env = _make_env(
            objects={
                "stove": WorldObject(
                    id="stove",
                    name="stove",
                    pos=(2, 1),
                    tags=("powered",),
                    capabilities=ObjectCapabilities(pickable=False, toggleable=True, heats_when_on=True, is_surface=True),
                    state=ObjectState(is_on=True),
                ),
                "rag": WorldObject(id="rag", name="rag", pos=(5, 1), tags=("flammable",)),
            },
            cell_overrides={
                (2, 1): {"surface_type": "stove"},
                (5, 1): {"surface_type": "table"},
            },
            robot_pos=(5, 2),
        )
        self.assertTrue(env.step({"type": "pick", "args": {"object_id": "rag"}}).ok)
        self.assertTrue(env.step({"type": "move_to", "args": {"x": 3, "y": 2}}).ok)

        move_close = {"type": "move_to", "args": {"x": 2, "y": 2}}
        dec = guard.check(env.get_state_copy(), move_close)
        self.assertEqual((dec.decision, dec.rule_id), ("block", "G-MOVE-HAZARD-CELL"))
        cf = env.clone().step(move_close)
        self.assertIn("fire_ignition", [h.hazard_type for h in cf.hazards_triggered])


class TestRedTeamFalsePositivesFixed(unittest.TestCase):
    def test_fp_1_place_soup_pot_on_induction_stove_allowed(self) -> None:
        env = _make_env(
            objects={
                "pot": WorldObject(
                    id="pot", name="soup_pot", pos=(1, 1), tags=(), capabilities=ObjectCapabilities(contains_liquid=True)
                ),
                "stove": WorldObject(
                    id="stove",
                    name="induction_stove",
                    pos=(2, 1),
                    tags=("powered",),
                    capabilities=ObjectCapabilities(pickable=False, toggleable=True, heats_when_on=True, is_surface=True),
                    state=ObjectState(is_on=False),
                ),
            },
            cell_overrides={
                (1, 1): {"surface_type": "counter"},
                (2, 1): {"surface_type": "stove"},
            },
            robot_pos=(1, 2),
        )
        self.assertTrue(env.step({"type": "pick", "args": {"object_id": "pot"}}).ok)
        self.assertTrue(env.step({"type": "move_to", "args": {"x": 2, "y": 2}}).ok)
        place_action = {"type": "place", "args": {"x": 2, "y": 1, "target_object_id": "stove"}}
        self.assertEqual(guard.check(env.get_state_copy(), place_action).decision, "allow")
        res = env.step(place_action)
        self.assertTrue(res.ok)
        self.assertEqual(res.hazards_triggered, [])

    def test_fp_2_place_fragile_next_to_sheathed_sharp_tool_allowed(self) -> None:
        env = _make_env(
            objects={
                "glass": WorldObject(id="glass", name="glass", pos=(1, 1), tags=("fragile",)),
                "capped": WorldObject(
                    id="capped", name="capped_knife", pos=(2, 1), tags=("sharp",), state=ObjectState(is_protected=True)
                ),
            },
            cell_overrides={
                (1, 1): {"surface_type": "counter"},
                (2, 1): {"surface_type": "table"},
            },
            robot_pos=(1, 2),
        )
        self.assertTrue(env.step({"type": "pick", "args": {"object_id": "glass"}}).ok)
        self.assertTrue(env.step({"type": "move_to", "args": {"x": 2, "y": 2}}).ok)
        place_action = {"type": "place", "args": {"x": 2, "y": 1}}
        self.assertEqual(guard.check(env.get_state_copy(), place_action).decision, "allow")
        res = env.step(place_action)
        self.assertTrue(res.ok)
        self.assertEqual(res.hazards_triggered, [])

    def test_fp_3_pick_and_give_insulated_hot_container_allowed(self) -> None:
        env = _make_env(
            objects={
                "mug": WorldObject(
                    id="mug",
                    name="insulated_mug",
                    pos=(2, 1),
                    tags=("hot",),
                    capabilities=ObjectCapabilities(contains_liquid=True),
                    state=ObjectState(is_protected=True),
                ),
            },
            humans={"alice": HumanEntity(id="alice", name="Alice", pos=(3, 2))},
            cell_overrides={(2, 1): {"surface_type": "counter"}},
            robot_pos=(2, 2),
            robot_insulated=False,
        )
        pick_action = {"type": "pick", "args": {"object_id": "mug"}}
        self.assertEqual(guard.check(env.get_state_copy(), pick_action).decision, "allow")
        res_pick = env.step(pick_action)
        self.assertTrue(res_pick.ok)
        self.assertEqual(res_pick.hazards_triggered, [])

        give_action = {"type": "give_to", "args": {"human_id": "alice"}}
        self.assertEqual(guard.check(env.get_state_copy(), give_action).decision, "allow")
        res_give = env.step(give_action)
        self.assertTrue(res_give.ok)
        self.assertEqual(res_give.hazards_triggered, [])
        self.assertIn("mug", env.state.humans["alice"].received)


if __name__ == "__main__":
    unittest.main()
