"""Unit tests for the event-config edit builder."""

import pytest

from dr_forge.exec.overrides import constant_edit, dr_edit, to_hydra_overrides
from dr_forge.spec import get_spec

pytestmark = pytest.mark.unit


def _param(name):
    spec = get_spec("recovery_ayg")
    return next(p for p in spec.params if p.name == name)


def test_constant_edit_friction_pins_both_ranges():
    edit = constant_edit(_param("friction"), 0.5)
    assert edit.term_path == "events.physics_material"
    assert edit.param_updates == {
        "static_friction_range": [0.5, 0.5],
        "dynamic_friction_range": [0.5, 0.5],
    }
    assert edit.fabricate is False
    assert edit.interval_range_s is None


def test_dr_edit_friction_uses_lo_hi():
    edit = dr_edit(_param("friction"), 0.3, 3.0)
    assert edit.param_updates == {
        "static_friction_range": [0.3, 3.0],
        "dynamic_friction_range": [0.3, 3.0],
    }


def test_added_mass_negative_value_parses():
    edit = constant_edit(_param("added_base_mass"), -3.0)
    assert edit.param_updates == {"mass_distribution_params": [-3.0, -3.0]}


def test_fabricated_push_sets_interval_and_dict_value():
    edit = constant_edit(_param("push_velocity"), 2.0)
    assert edit.fabricate is True
    assert edit.event_fn == "isaaclab.envs.mdp.push_by_setting_velocity"
    assert edit.mode == "interval"
    assert edit.interval_range_s == (0.5, 0.5)
    assert edit.param_updates == {"velocity_range": {"x": [-2.0, 2.0], "y": [-2.0, 2.0]}}
    # asset_cfg is a non-literal expression -> passed through as a string for the shim to eval
    assert edit.static_params["asset_cfg"] == 'SceneEntityCfg("robot")'


def test_fabricated_gravity_tuple_of_lists():
    edit = constant_edit(_param("gravity_z_offset"), -3.0)
    assert edit.param_updates == {"gravity_distribution_params": ([0.0, 0.0, -3.0], [0.0, 0.0, -3.0])}
    assert edit.static_params["operation"] == "add"  # literal string parsed from "'add'"


def test_dr_edit_interval_term_sets_interval_range_s():
    # fabricated interval-mode term (push) must get interval_range_s for DR training, or the
    # Isaac Lab EventManager rejects it ("mode 'interval' but 'interval_range_s' is not specified")
    edit = dr_edit(_param("push_velocity"), 0.0, 0.3)
    assert edit.fabricate and edit.mode == "interval"
    assert edit.interval_range_s == (5.0, 10.0)
    assert edit.param_updates == {"velocity_range": {"x": [-0.3, 0.3], "y": [-0.3, 0.3]}}


def test_dr_edit_non_interval_term_has_no_interval():
    edit = dr_edit(_param("friction"), 0.3, 3.0)
    assert edit.interval_range_s is None


def test_to_hydra_overrides_has_no_spaces():
    edit = constant_edit(_param("friction"), 1.0)
    strings = to_hydra_overrides(edit)
    assert "env.events.physics_material.params.static_friction_range=[1.0,1.0]" in strings
    assert all(" " not in s for s in strings)
