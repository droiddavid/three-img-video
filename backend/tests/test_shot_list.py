from app.models.director import Script, missing_actions, script_schema
from app.services import shot_list
from app.services.comfyui_workflows import h3_control_video_workflow


def _script():
    return {
        "actors": [{"id": "a", "name": "Runner A"}, {"id": "bus", "name": "the bus", "kind": "vehicle"}],
        "shots": [
            {"start": 0, "size": "extreme_wide", "angle": "high", "move": "static", "beat": "The street, the bus far away."},
            {"start": 3, "size": "medium", "angle": "eye", "move": "track", "subject": "a", "beat": "Runner A sprints."},
            {"start": 9, "size": "close_up", "angle": "low", "lens": 85, "move": "static", "subject": "bus", "beat": "The bus brakes."},
            {"start": 12, "size": "wide", "angle": "eye", "move": "follow", "subject": "a", "beat": "A long chase."},
        ],
    }


def test_shot_list_lines_read_like_a_film_shot_list():
    lines = shot_list.shot_list_lines(_script(), 40.0)
    assert lines[0].startswith("0\u20133 s: extreme wide shot, high angle, 18 mm lens, locked-off camera.")
    assert "on Runner A" in lines[1] and lines[1].startswith("3\u20139 s: medium shot")
    assert lines[3].startswith("12\u201340 s: wide shot")


def test_clips_cut_at_shot_cuts_and_split_long_shots():
    shots = shot_list.resolved(_script(), 40.0)
    segs = shot_list.segments(shots, 24, 960)
    assert all(s["f1"] - s["f0"] <= 362 for s in segs)
    assert segs[0]["f0"] == 0 and segs[-1]["f1"] == 960
    for a, b in zip(segs, segs[1:]):
        assert a["f1"] == b["f0"]
    # the first clip holds whole shots and ends at a cut (shots 1-3 are 12 s = 288 frames)
    assert segs[0]["f1"] == 288 and [p["shot"] for p in segs[0]["shots"]] == [0, 1, 2]
    # the 28 s shot is split in two clips
    assert [p["shot"] for p in segs[1]["shots"]] == [3] and len(segs) == 3


def test_segment_prompt_has_timed_shots():
    shots = shot_list.resolved(_script(), 40.0)
    seg = shot_list.segments(shots, 24, 960)[0]
    text = shot_list.segment_prompt(seg, shots, shot_list.names_of(_script()), 24)
    assert text.splitlines()[0].startswith("[Shot 1] At 00:00.000, an extreme wide shot")
    assert "[Shot 2] At 00:03.000, the shot cuts to a medium shot" in text
    assert "[Shot 3] At 00:09.000, the shot cuts to a close-up, low angle, 85 mm lens" in text and "The bus brakes." in text


def test_h3_lengths():
    assert shot_list.h3_length(72) == 73 and shot_list.h3_length(362) == 362 and shot_list.h3_length(3) == 5


def test_vehicles_and_shots_validate():
    s = Script.model_validate({"actors": [{"id": "a"}, {"id": "c", "kind": "Car", "size": [1.8, 1.5, 4.4]}],
                               "actions": [{"actor": "c", "type": "drive_to", "at": [3, 0], "speed": "FAST"}],
                               "shots": [{"start": 2, "size": "Close Up", "angle": "low angle", "move": "push in", "lens": "50mm",
                                          "subject": "zz"}]}).validated(set())
    assert s.actors[1].kind == "vehicle" and s.actions[0].speed == "fast"
    sh = s.shots[0]
    assert (sh.size, sh.angle, sh.move, sh.lens, sh.subject, sh.start) == ("close_up", "low", "dolly_in", 50, None, 0)
    assert missing_actions("The car drives off", s) == []
    assert "shots" in script_schema()["required"]


def test_blockout_goes_to_h3_as_its_reference_video():
    kw = dict(reference_names=["a.png"], control_video_name="g.mp4", prompt="p", width=64, height=32, length=73, unet="u",
              clip="c", video_vae="v", audio_vae=None, turbo_lora="t", controlnet_patch="cn")
    wf = h3_control_video_workflow(**kw, skip_frames=288, blockout_video_name="g.mp4")
    r2v = next(n for n in wf.values() if n["class_type"] == "MiniMaxH3ReferenceToVideo")["inputs"]
    assert r2v["ref_videos.ref_video_0"] == ["21", 0] and wf["21"]["inputs"]["skip_first_frames"] == 288
    wf2 = h3_control_video_workflow(**{**kw, "control_video_name": "d.mp4"}, blockout_video_name="g.mp4", use_control=False)
    assert "22" not in wf2 and wf2["24"]["inputs"]["video"] == "g.mp4" and wf2["11"]["inputs"]["model"] == ["3", 0]


def test_eight_second_clips_still_cut_at_cuts():
    shots = shot_list.resolved(_script(), 20.0)
    segs = shot_list.segments(shots, 24, 480, max_frames=192)
    assert all(s["f1"] - s["f0"] <= 192 for s in segs) and segs[-1]["f1"] == 480
    assert segs[0]["f1"] == 72  # shots 1 (3 s) then 2 (6 s) would be 9 s: the first clip ends at the cut


def test_a_bus_on_the_stage_becomes_the_moving_cast_member():
    from app.models.director import cast_scene_vehicles
    objects = [{"id": "bus_1", "label": "city bus", "kind": "box", "position": [6, 0, -10], "size": [2.5, 3, 12]},
               {"id": "car_2", "label": "parked car", "kind": "box", "position": [0, 0, 0], "size": [1.8, 1.5, 4.5]},
               {"id": "kiosk", "label": "bus stop shelter", "kind": "box", "position": [9, 0, -3], "size": [3, 2.5, 1.5]}]
    s = Script.model_validate({"actors": [{"id": "a"}, {"id": "b", "kind": "vehicle", "name": "the bus", "start": [0, 0]}]})
    out = cast_scene_vehicles(s, objects, "the bus pulls away").validated({o["id"] for o in objects})
    assert out.actors[1].replaces == "bus_1" and out.actors[0].replaces is None


def test_a_road_tells_the_director_its_lanes_and_their_direction():
    from app.services.director_prompt import director_messages, road_lanes

    road = {"id": "main_street", "kind": "road", "label": "street", "position": [0, 0, 0], "size": [24, 0.15, 80],
            "rotation": [0, 0, 0], "count": 4, "style": "parking"}
    lanes = road_lanes(road)
    assert len(lanes) == 6
    assert [l["lane"].split(" (")[0] for l in lanes].count("parking lane") == 2
    # right-hand traffic: the -x half runs towards +z, and its right lane is the one beside the parked cars
    right = [l for l in lanes if l["lane"].startswith("right lane")]
    assert len(right) == 2
    plus = next(l for l in right if l["to"][1] > l["from"][1])
    assert plus["from"][0] < 0 and abs(plus["from"][0] - (-(4 * 3.3 + 4.8) / 2 + 2.4 + 1.65)) < 0.01
    # a road turned 90 degrees runs along x
    turned = road_lanes({**road, "rotation": [0, 90, 0]})
    assert all(abs(l["from"][1] - l["to"][1]) < 0.01 for l in turned)
    msgs = director_messages("the bus drives off", [road], {}, {}, None, 20, None, "a busy street")
    assert '"lanes"' in msgs[1]["content"] and "a busy street" in msgs[1]["content"]


def test_streets_are_scene_kinds():
    from app.models.scene import DESIGN_KINDS

    assert {"road", "shelter", "vehicle"} <= set(DESIGN_KINDS)


def _road(**kw):
    return {"id": "street", "kind": "road", "label": "street", "position": [0.0, 0.0, 0.0], "size": [30.0, 0.1, 100.0],
            "rotation": [0.0, 0.0, 0.0], "count": None, "style": None, **kw}


def _car(oid, label, x, z, size=(1.9, 1.5, 4.5), rot=0.0):
    return {"id": oid, "kind": "vehicle", "label": label, "position": [x, 0.8, z], "size": list(size),
            "rotation": [0.0, rot, 0.0]}


def test_streets_are_tidied_from_the_users_words():
    from app.services.street_layout import tidy_streets

    objs = [_road(),
            {"id": "sidewalk_left", "kind": "path", "label": "path", "position": [0, 0.1, 0], "size": [2.5, 0.1, 100],
             "rotation": [0, 90, 0]},
            _car("parked_1", "Parked Car 1", -10.5, 10, rot=180), _car("bus", "Moving Bus", 10.5, 5, (2.5, 3.2, 12)),
            _car("traffic_1", "Traffic Car 1", 10.5, 2), _car("traffic_2", "Traffic Car 2", 10.5, 8)]
    out, notes = tidy_streets(objs, "Street: 4 active lanes (2 each way) + 2 parked-car lanes. Bus stop on the corner.")
    road = out[0]
    assert road["count"] == 4 and "parking" in road["style"]
    assert not any(o["id"] == "sidewalk_left" for o in out) and notes  # the road draws its own sidewalks
    by = {o["id"]: o for o in out}
    assert abs(by["parked_1"]["position"][0] + 7.8) < 0.01  # into the parking lane
    for c in ("bus", "traffic_1", "traffic_2"):
        assert abs(by[c]["position"][0] - 4.95) < 0.01 and by[c]["position"][1] == 0.0  # the nearest traffic lane
    # queued, never inside each other
    spans = sorted((o["position"][2] - o["size"][2] / 2, o["position"][2] + o["size"][2] / 2)
                   for o in (by["bus"], by["traffic_1"], by["traffic_2"]))
    assert all(b[0] - a[1] >= 0.79 for a, b in zip(spans, spans[1:]))


def test_lane_words():
    from app.services.street_layout import lanes_from_words

    assert lanes_from_words("two lanes each way and parked cars")[:2] == (4, True)
    assert lanes_from_words("a one-way street with 3 lanes")[0] == 3
    assert lanes_from_words("a quiet lane in a village")[0] is None


def test_a_correction_that_lost_its_first_shot_and_doubled_the_cast_is_repaired():
    from app.models.director import Script
    from app.services.script_repair import repair

    road = _road(count=4, style="parking")
    bus = _car("bus_moving", "Moving Bus", 4.95, 11.05, (2.55, 3.2, 12), rot=-180)
    ahead = _car("traffic_1", "Traffic Car 1", 4.95, 2.0, rot=-180)
    runner = "Young adult, athletic, red running gear."
    script = Script.model_validate({
        "actors": [{"id": "a", "description": runner}, {"id": "runner_1", "description": runner},
                   {"id": "bus_moving", "kind": "vehicle", "replaces": "bus_moving", "start": [4.95, 11.05], "facing": 180}],
        "actions": [{"actor": "runner_1", "type": "run_to", "at": [0, -10]}],
        "shots": [{"start": 0, "end": 0, "size": "extreme_wide", "beat": "Show the bus in the jam and the cross street."},
                  {"start": 0, "end": 4, "size": "full", "beat": "Runner 1 sprints."},
                  {"start": 4, "end": 8, "size": "medium", "beat": "The runners reach the corner."}]})
    out = repair(script, [road, bus, ahead], "Bus: moves slowly in the right lane, boxed in by bumper-to-bumper traffic.", 20)
    assert [a.id for a in out.actors if a.kind == "person"] == ["runner_1"]  # cast once
    assert [(s.start, s.end) for s in out.shots] == [(0.0, 4.0), (4.0, 8.0), (8.0, 12.0)]  # shot 1 is on screen
    assert out.shots[0].subject == "bus_moving" and out.shots[1].subject == "runner_1"
    drives = {x.actor: x for x in out.actions if x.type == "drive_to"}
    assert set(drives) == {"bus_moving", "traffic_1"} and drives["bus_moving"].speed == "slow"
    # the bus faces and drives the way its lane goes (-z here), and the car ahead moves just as far with it
    assert drives["bus_moving"].at[1] < 11.05 and abs(drives["bus_moving"].at[0] - 4.95) < 0.01
    assert abs((11.05 - drives["bus_moving"].at[1]) - (2.0 - drives["traffic_1"].at[1])) < 0.01
    assert next(a for a in out.actors if a.id == "bus_moving").facing == 0.0


def test_crossing_roads_make_an_intersection_and_a_bus_stop_leaves_the_traffic():
    from app.services.street_layout import spots, tidy_streets

    main = _road(count=2, style="parking", size=[24.0, 0.1, 40.0])
    cross = {**_road(count=2, size=[24.0, 0.1, 30.0]), "id": "cross", "position": [0.0, 0.0, 20.0], "rotation": [0.0, 90.0, 0.0]}
    stop = {"id": "stop", "kind": "shelter", "label": "Bus Stop", "position": [3.0, 0.0, 5.0], "size": [3.5, 2.6, 1.6],
            "rotation": [0.0, 0.0, 0.0]}
    out, notes = tidy_streets([main, cross, stop], "a street with a cross street")
    s = next(o for o in out if o["id"] == "stop")
    assert s["position"][0] > 3.3 + 2.4 and s["rotation"][1] == -90.0 and notes  # on the right sidewalk, open to the road
    assert spots(out) == [{"id": "intersection", "what": "the intersection of street and street", "x": 0.0, "z": 20.0}]


def test_traffic_boxes_in_a_slow_bus_and_vehicles_only_stand_in_for_vehicles():
    from app.models.director import Script
    from app.services.script_repair import repair

    road = _road(count=4, style="parking")
    bus = _car("bus", "City Bus", 4.95, 10.0, (2.55, 3.2, 12), rot=-180)
    script = Script.model_validate({
        "actors": [{"id": "bus", "kind": "vehicle", "replaces": "bus", "facing": 180},
                   {"id": "car_1", "kind": "vehicle", "replaces": "street", "start": [0, 0]},
                   {"id": "car_2", "kind": "vehicle", "start": [0, 0]}],
        "actions": [{"actor": "bus", "type": "wait"}, {"actor": "car_1", "type": "wait"}, {"actor": "car_2", "type": "wait"}],
        "shots": [{"start": 0, "size": "wide", "subject": "intersection"}]})
    out = repair(script, [road, bus], "Bus: moves slowly in the right lane, boxed in by bumper-to-bumper traffic.", 20)
    by = {a.id: a for a in out.actors}
    assert by["car_1"].replaces is None and by["bus"].size == [2.55, 3.2, 12.0]
    spans = sorted((a.start[1] - (a.size or [0, 0, 4.5])[2] / 2, a.start[1] + (a.size or [0, 0, 4.5])[2] / 2) for a in by.values())
    assert all(abs(a.start[0] - 4.95) < 0.01 for a in by.values())  # all in the bus's lane
    assert all(q[0] - p[1] >= 0.79 for p, q in zip(spans, spans[1:]))  # bumper to bumper, never inside each other
    assert {x.actor for x in out.actions if x.type == "drive_to"} == {"bus", "car_1", "car_2"}
    assert not any(x.type == "wait" for x in out.actions)
    assert out.validated({"street", "bus"}, {"intersection"}).shots[0].subject == "intersection"


def test_a_view_placed_by_hand_survives_a_correction():
    from app.api.routes.director import PlanRequest, _keep_hand_cameras
    from app.models.director import Script

    cam = {"position": [1, 2, 3], "target": [0, 1, 0], "fov": 40}
    cur = Script.model_validate({"shots": [{"start": 0, "camera": cam}, {"start": 4}]})
    new = Script.model_validate({"shots": [{"start": 0, "size": "wide"}, {"start": 4, "size": "close_up"}]})
    req = PlanRequest(instructions="make shot 2 closer", current=cur, focus={"time": 5, "shot": 1})
    out = _keep_hand_cameras(new, req)
    assert out.shots[0].camera == {"position": [1.0, 2.0, 3.0], "target": [0.0, 1.0, 0.0], "fov": 40.0}
    assert out.shots[1].camera is None
