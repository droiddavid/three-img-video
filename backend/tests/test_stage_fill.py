from app.services.stage_fill import place_additions

STREET = [
    {"id": "floor", "label": "floor", "position": [0, 0, -40], "size": [16, 0.01, 80]},
    {"id": "floor_2", "label": "floor", "position": [6, 0.15, -40], "size": [4, 0.01, 80]},
    {"id": "floor_3", "label": "floor", "position": [-6, 0.15, -40], "size": [4, 0.01, 80]},
    {"id": "bus", "label": "bus", "position": [2, 0, -15], "size": [2.5, 3.2, 12]},
]


def test_things_from_the_text_go_where_the_text_says_and_never_overlap():
    adds = [{"label": "bus stop shelter", "shape": "box", "size": [3, 2.5, 1.5], "count": 1, "side": "right",
             "distance": "far", "surface": "raised"},
            {"label": "parked car", "shape": "box", "size": [1.8, 1.5, 4.5], "count": 4, "side": "left",
             "distance": "any", "surface": "ground"}]
    out, notes = place_additions(STREET, adds)
    stop = next(o for o in out if o["label"] == "bus stop shelter")
    assert stop["position"][0] > 4 and stop["position"][1] == 0.15 and stop["position"][2] < -50  # right sidewalk, far
    cars = [o for o in out if o["label"] == "parked car"]
    assert len(cars) == 4 and all(-4 < c["position"][0] - 0.9 and c["position"][0] < 0 for c in cars)  # road, left
    boxes = [(o["position"][0], o["position"][2], o["size"][0], o["size"][2]) for o in out + STREET[3:]]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            assert abs(a[0] - b[0]) >= (a[2] + b[2]) / 2 or abs(a[1] - b[1]) >= (a[3] + b[3]) / 2
    assert len({o["id"] for o in out}) == len(out) and not notes


def test_nothing_is_added_without_ground():
    out, notes = place_additions([{"id": "bus", "label": "bus", "position": [0, 0, 0], "size": [1, 1, 1]}],
                                 [{"label": "x", "size": [1, 1, 1]}])
    assert out == [] and notes
