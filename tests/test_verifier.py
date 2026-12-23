import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stepwatch.verifier import Verifier, steps_from_config  # noqa: E402

LABELS = {"BOX_1": "Box 1", "BOX_2": "Box 2", "BOX_3": "Box 3", "BOX_4": "Box 4", "BOX_5": "Box 5",
          "ASSEMBLY": "Assembly area"}
PRODUCT_A = [
    {"type": "pick", "zone": "BOX_1", "count": 1},
    {"type": "pick", "zone": "BOX_3", "count": 2},
    {"type": "assemble", "zone": "ASSEMBLY"},
    {"type": "pick", "zone": "BOX_3", "count": 2},
    {"type": "pick", "zone": "BOX_5", "count": 1},
]
PRODUCT_B = [
    {"type": "pick", "zone": "BOX_1", "count": 1},
    {"type": "pick", "zone": "BOX_2", "count": 1, "group": "g1"},
    {"type": "pick", "zone": "BOX_4", "count": 1, "group": "g1"},
    {"type": "assemble", "zone": "ASSEMBLY"},
    {"type": "pick", "zone": "BOX_5", "count": 1},
]


def make(steps=PRODUCT_A, name="Product A"):
    v = Verifier(name, steps_from_config(steps, LABELS), LABELS)
    v.start_cycle(0)
    return v


def run(v, seq):
    """seq items: 'BOX_3' = pick, 'A:ASSEMBLY' = assembly done. Returns list of alert codes."""
    codes, t = [], 0
    for item in seq:
        t += 1000
        if item.startswith("A:"):
            codes += [a.code for a in v.on_assemble(item[2:], t)]
        else:
            codes += [a.code for a in v.on_pick(item, t)]
    return codes


def test_perfect_cycle_is_ok():
    v = make()
    assert run(v, ["BOX_1", "BOX_3", "BOX_3", "A:ASSEMBLY", "BOX_3", "BOX_3", "BOX_5"]) == []
    assert v.is_complete
    assert v.end_cycle(9000).result == "OK"


def test_wrong_box_warns_immediately_and_does_not_advance():
    v = make()
    assert run(v, ["BOX_1", "BOX_4"]) == ["WRONG_BOX"]
    assert v.expected_zones() == ["BOX_3"]
    assert "Box 4" in v.alerts[-1].message and "Box 3" in v.alerts[-1].message


def test_count_over():
    v = make()
    assert run(v, ["BOX_1", "BOX_1"]) == ["COUNT_OVER"]


def test_count_short_when_moving_on():
    v = make()
    codes = run(v, ["BOX_1", "BOX_3", "BOX_3", "A:ASSEMBLY", "BOX_3", "BOX_5"])
    assert codes == ["COUNT_SHORT"]
    assert v.alerts[-1].step == 4
    assert v.end_cycle(9000).result == "NG"


def test_short_step_fixed_later_gives_ng_fixed():
    v = make()
    codes = run(v, ["BOX_1", "BOX_3", "BOX_3", "A:ASSEMBLY", "BOX_3", "BOX_5", "BOX_3"])
    assert codes == ["COUNT_SHORT", "FIXED"]
    res = v.end_cycle(9000)
    assert res.result == "NG_FIXED"
    assert res.errors[0]["fixed"] is True


def test_missed_assembly():
    v = make()
    codes = run(v, ["BOX_1", "BOX_3", "BOX_3", "BOX_3"])
    # 3rd Box 3 pick: step 2 full, next window is assembly (no Box 3) -> extra pick
    assert codes == ["COUNT_OVER"]


def test_skipping_assembly_detected_when_next_box_differs():
    steps = [{"type": "pick", "zone": "BOX_1"}, {"type": "assemble", "zone": "ASSEMBLY"},
             {"type": "pick", "zone": "BOX_5"}]
    v = make(steps)
    assert run(v, ["BOX_1", "BOX_5"]) == ["MISSED_STEP"]


def test_out_of_order():
    v = make()
    assert run(v, ["BOX_5"]) == ["OUT_OF_ORDER"]
    assert v.expected_zones() == ["BOX_1"]


def test_missed_steps_at_cycle_end():
    v = make()
    run(v, ["BOX_1", "BOX_3", "BOX_3"])
    res = v.end_cycle(5000)
    assert res.result == "NG"
    assert [e["code"] for e in res.errors] == ["MISSED_STEP", "MISSED_STEP", "MISSED_STEP"]
    assert [e["step"] for e in res.errors] == [3, 4, 5]


def test_any_order_group_both_orders_ok():
    for order in (["BOX_2", "BOX_4"], ["BOX_4", "BOX_2"]):
        v = make(PRODUCT_B, "Product B")
        assert run(v, ["BOX_1"] + order + ["A:ASSEMBLY", "BOX_5"]) == []
        assert v.end_cycle(9000).result == "OK"


def test_group_incomplete_reported_when_moving_on():
    v = make(PRODUCT_B, "Product B")
    codes = run(v, ["BOX_1", "BOX_4", "A:ASSEMBLY"])
    assert codes == ["MISSED_STEP"]
    assert v.alerts[-1].step == 2


def test_events_ignored_when_no_cycle():
    v = Verifier("Product A", steps_from_config(PRODUCT_A, LABELS), LABELS)
    assert v.on_pick("BOX_4", 100) == []


def test_ravi_example_from_scenario():
    """Ravi forgets the 2nd screw in step 4, goes to Box 5, then corrects it."""
    v = make()
    codes = run(v, ["BOX_1", "BOX_3", "BOX_3", "A:ASSEMBLY", "BOX_3", "BOX_5", "BOX_3"])
    assert codes == ["COUNT_SHORT", "FIXED"]
    assert v.status == ["DONE", "DONE", "DONE", "FIXED", "DONE"]
