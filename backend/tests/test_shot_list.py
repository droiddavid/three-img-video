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
