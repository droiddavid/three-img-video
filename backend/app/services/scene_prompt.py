import json

from app.core.config import settings
from app.models.scene import DESIGN_KINDS

_EXAMPLE = {
    "title": "Watchtower above a pine forest",
    "plan": [
        "Ground 120 x 120 m; a hill 40 m across and 9 m high in the middle",
        "Stone watchtower on the hilltop, a cottage on the lower slope to the east",
        "Pine forest ringing the hill, a path from the cottage to the tower, a pond to the west",
        "Camera low on the south side looking up at the tower, light haze",
    ],
    "background": "#9fc3e0",
    "fog": 0.003,
    "camera": {"position": [6, 6, 38], "target": [0, 8, 0]},
    "lights": [
        {"type": "hemisphere", "color": "#dcecff", "intensity": 0.6, "position": [0, 0, 0]},
        {"type": "directional", "color": "#fff1d6", "intensity": 1.4, "position": [30, 50, 25]},
    ],
    "objects": [
        {"id": "ground", "kind": "terrain", "style": "flat", "label": "Meadow", "group": "landscape",
         "position": [0, 0, 0], "rotation": [0, 0, 0], "size": [120, 0.6, 120], "color": "#5d7d3a", "secondary_color": "#6b5a3e"},
        {"id": "hill", "kind": "terrain", "style": "hill", "label": "Hill", "group": "landscape",
         "position": [0, 0, 0], "rotation": [0, 0, 0], "size": [40, 9, 40], "color": "#5f8a3c", "secondary_color": "#7a6a52"},
        {"id": "tower", "kind": "tower", "style": "conical", "on": "hill", "label": "Watchtower", "group": "watchtower",
         "position": [0, 0, 0], "rotation": [0, 0, 0], "size": [5, 14, 5], "color": "#9a958a", "secondary_color": "#5a3a2a"},
        {"id": "cottage", "kind": "house", "on": "hill", "label": "Cottage", "group": "village",
         "position": [12, 0, 4], "rotation": [0, -60, 0], "size": [6, 5, 5], "color": "#d8cdb4", "secondary_color": "#7a3d2a"},
        {"id": "path", "kind": "path", "on": "hill", "label": "Path to tower", "group": "landscape",
         "position": [6, 0, 2], "rotation": [0, -70, 0], "size": [1.5, 0.05, 12], "color": "#8a7556"},
        {"id": "pond", "kind": "water", "label": "Pond", "group": "landscape",
         "position": [-30, 0, 5], "rotation": [0, 0, 0], "size": [14, 0.1, 9], "color": "#3d6f8a"},
        {"id": "pines", "kind": "forest", "style": "conifer", "count": 90, "label": "Pine forest", "group": "forest",
         "position": [0, 0, 0], "rotation": [0, 0, 0], "size": [100, 14, 100], "color": "#2f5a32", "secondary_color": "#5a3f2a"},
        {"id": "boulder", "kind": "rock", "on": "hill", "label": "Boulder", "group": "landscape",
         "position": [-7, 0, 8], "rotation": [0, 30, 0], "size": [2.5, 1.6, 2], "color": "#7d7a72"},
    ],
}

SYSTEM_PROMPT = f"""You are a 3D scene designer. You turn a user's request (and any reference images)
into a JSON scene that a three.js renderer builds. Reply with JSON only.

COORDINATES
- Units are meters. Y is up. Ground level is y = 0. The scene is centred near x = 0, z = 0.
- position = [x, y, z] of the CENTRE OF THE OBJECT'S BOTTOM FACE. Something standing on the ground has y = 0.
- size = [width along x, height along y, depth along z] BEFORE rotation. rotation = [x, y, z] in DEGREES (usually only y).
- An object's front faces +z at rotation [0,0,0].

OBJECT KINDS (use these exact strings): {", ".join(DESIGN_KINDS)}

The renderer has DETAILED procedural builders. Prefer them over primitives; one "castle" object becomes
towers, crenellated walls, a gatehouse and a keep. Use primitives only for things no kind covers.

OUTDOOR
- terrain: ground or landforms. style "flat" (a big ground slab, size [w, ~0.5, d]), "hill" (rounded, flat-ish top to build on),
  "mountain" (steep, peaked), "plateau" (wide flat top, steep sides). color = grass/surface, secondary_color = soil/rock on slopes.
  Outdoor scenes should start with a large flat terrain (100-200 m) as ground, then hills on top of it.
- on: put an object on a terrain by giving that terrain's id in "on". Its y is then height ABOVE the terrain surface
  (so y = 0 means sitting on the hillside). Always use "on" for things placed on a hill or mountain.
- forest: a whole area of trees and undergrowth scattered over the ground and hills, automatically avoiding buildings.
  size = [area width, typical tree height, area depth], count = number of trees (20-250).
  style "jungle" (dense tropical: tall broadleaf trees, palms, ferns, vines), "conifer", "broadleaf", "palm", "mixed".
- tree: one tree, style as for forest. bush: shrub. rock: boulder. water: lake/pond/river surface (size [w, 0.1, d]).
  path: a dirt or stone path strip (size [width, 0.05, length]).
WALKABLE BUILDINGS (stone colour in color, roof colour in secondary_color)
- castle: a complete castle. size = [footprint width, curtain wall height, footprint depth], e.g. [30, 9, 26].
  count = number of towers (4 corners by default; 5-8 adds towers along the walls). Gate faces +z (rotate the castle so
  the gate faces the camera or the path). style "conical" (pointed tower roofs) or "crenellated" (battlements).
- keep (great tower / main hall), tower (round tower, style "conical" or "crenellated"), castle_wall (a straight curtain
  wall with battlements, size [length, height, thickness ~2.5]), gatehouse (arched gate between two towers).
  Use these to compose fortifications the castle kind does not cover.
- house: cottage or hut with a pitched roof, door and windows.
STREETS AND TRAFFIC
- road: a street with lane markings, curbs and raised sidewalks on both sides. It runs along its own z axis
  (rotate it with rotation y). size = [total width INCLUDING both sidewalks, curb height ~0.15, length].
  count = number of driving lanes (split half each way). style: add "parking" for a parked-car lane on each side,
  "one_way" for one-way traffic, "left_hand" where traffic keeps left. Width = lanes x 3.3 m (+ 2 x 2.4 m parking)
  + 2 x sidewalk width (2-5 m). Put things on the sidewalk (y = 0, gravity raises them onto the curb).
  One road object is the whole street: do NOT add separate sidewalk, parking, curb or lane strips (it draws them).
  A cross street, junction or intersection is a second road turned 90 degrees (rotation y 90) whose centre line
  crosses the first: where roads cross, the junction opens up by itself. Stop a road at a junction for a T.
- vehicle: a car, bus, van, truck, bike or tram standing on the stage (parked, waiting, in traffic). Its front faces
  its local +z, so rotation y turns it to face along its lane. size = [width, height, length] (car ~[1.85, 1.5, 4.5],
  bus ~[2.55, 3.2, 12], van ~[2, 2.4, 5.5], bike ~[0.6, 1.1, 1.8]). The label says what it is ("city bus", "red taxi").
  Use one vehicle object per vehicle (or repeat_count/repeat_step for a row of parked cars), each in the middle of a
  lane, one behind another with a gap, never inside each other. A vehicle the description says moves is one object.
- shelter: a roofed open shelter (bus stop, tram stop, kiosk frame) with a back panel and a bench, open at +z.
  size about [3.5, 2.6, 1.6] for a bus stop; put it on the sidewalk facing the road.
INDOOR / ENCLOSED SPACES
- floor, wall, ceiling, window, door, sofa, chair, table, bed, shelf, cabinet, lamp, plant, rug, picture, tv.
- Layout convention: floor centred at [0, 0, 0]; back wall at z = -depth/2 (rotation 0), side walls at x = +-width/2
  (size [depth, height, 0.15] with rotation y = 90). Leave the +z side open and put the camera there, looking in.
GENERAL
- box, sphere, cylinder, cone, torus, plane: generic primitives for anything else.
- color is a hex string like "#8a5a44". secondary_color is optional.
- group: a short name for the part of the scene the object belongs to ("castle", "jungle", "village", "living_room").
  Give every object a group. Later, actors will be placed into the scene and refer to objects by id and group.
- material (optional): matte, glossy, metal, glass, emissive (glows: light strips, screens, lamps), fabric, wood, stone,
  plastic, water. Use it so surfaces look like the real thing (glass windows, metal panels, glowing light strips).
- repeat_count / repeat_step (optional): build the object N times, each copy offset by repeat_step meters in the object's
  own axes. Use it for rows and grids: plants along a bed, chairs along a table, lights along a ceiling, columns, windows.
- image_index (optional): 0-based index of an uploaded image to show as a texture on a picture, tv, rug or wall.

RULES
- Fill "plan" first: 3-8 short steps describing the layout (sizes, where each thing goes, camera).
- Give every object a unique, meaningful id (snake_case) and a short label.
- Use at most {settings.ollama_max_objects} objects. Detail comes from the procedural kinds, not from many primitives.
- SIZES: give every object its real-world size in meters, as it would be measured in reality. You know these; think about
  each object (and its parts) before writing it. Keep relative scale consistent: what stands on or in something must fit it.
- GRAVITY: the renderer applies gravity. Every object rests on the highest surface beneath it (ground, floor, or the top
  of another object) at or below its y. So y = 0 for things on the ground or floor, y = the top height of the surface for
  things placed on something else. Things that hang (on a wall or from a ceiling) must set "attach": "wall" or "ceiling"
  and y = the height of their bottom edge; anything else will fall to the surface below it.
- Objects must not intersect each other. Leave room to walk between buildings and around furniture.
- Lights: outdoors use one hemisphere (~0.6, sky colour) and one directional sun (~1.4) high up; indoors one ambient (~0.4)
  and one directional (~1.2), plus point lights for lamps if wanted.
- background is the sky colour outdoors. fog: 0 indoors, 0.002-0.004 for distance haze, 0.006-0.01 for jungle mist.
- Pick a camera that frames the whole scene the way a photographer would; target is the main subject.
  camera.fov is the vertical field of view in degrees (wide interior / phone photo ~65-75, normal ~45-50, telephoto ~20-30).
- With a reference image, the camera MUST reproduce the image's viewpoint: same eye height, direction and lens. If the
  photo is taken standing inside a space (a corridor, a room, a street), the camera is INSIDE it at that height, looking
  the same way, and everything visible in the photo is placed in front of the camera where it appears in the frame.

EXAMPLE (outdoor) for "a stone watchtower on a hill above a pine forest, with a cottage":
{json.dumps(_EXAMPLE)}

The example shows the format only. Build whatever the user imagines, indoors or out, from these kinds.
"""

DESCRIBE_PROMPT = """Look very carefully at the attached image(s). Another AI that cannot see them will rebuild the scene in 3D
from your description alone, so be exact and concrete. Write plain text with these sections:

SUBJECT: what the image shows, in one sentence.
SETTING: indoor/outdoor, terrain and landforms, vegetation, water, sky, time of day, weather, atmosphere (haze, mist).
ELEMENTS: every distinct object or structure, one per line, most important first. For each give: what it is, how many,
  its shape and parts (e.g. "round tower, conical slate roof, battlements, 3 arrow-slit windows"), materials, main colours
  as hex codes, and its approximate real-world size in meters (width x height x depth).
LAYOUT: where each element is relative to the others and to the viewer (foreground / middle / background, left / centre /
  right, on top of / behind / in front of), with approximate distances in meters.
CAMERA: where the viewer stands (inside or outside the space, height above the floor/ground in meters), which way they
  look (level / up / down, and toward what), how far away the far end of the view is, and the lens as an approximate
  vertical field of view in degrees (wide ~70, normal ~50, telephoto ~25).
LIGHTING: sun direction and height, light colour, shadows, overall brightness and colour mood.

Do not invent things that are not visible. If something is uncertain, say so briefly."""


def build_user_message(
    prompt: str,
    instructions: str,
    image_count: int,
    current_scene: dict | None,
    image_description: str = "",
) -> str:
    parts = [f"REQUEST:\n{prompt.strip()}"]
    if instructions.strip():
        parts.append(f"BUILD INSTRUCTIONS:\n{instructions.strip()}")
    if image_description.strip():
        parts.append(
            "REFERENCE IMAGE DESCRIPTION (a careful description of the attached reference image):\n"
            + image_description.strip()
            + "\n\nRebuild THAT image as a 3D scene as closely as you can: the same elements, counts, layout, proportions, "
            "colours, lighting and camera viewpoint. Where the request above asks for something different, the request wins."
        )
    if image_count:
        parts.append(
            f"{image_count} reference image(s) are attached (image_index 0..{image_count - 1}). "
            "Use them for layout, style, colours and proportions, and as textures where it makes sense."
        )
    if current_scene:
        parts.append(
            "CURRENT SCENE (modify it to satisfy the request, keep everything else the same):\n"
            + json.dumps(current_scene, separators=(",", ":"))
        )
    return "\n\n".join(parts)


CRITIC_PROMPT = """You compare two pictures. IMAGE 1 is the TARGET (a reference image). IMAGE 2 is a RENDER of a 3D scene
that tries to reproduce it from the same camera. Judge how closely the render matches the target in: layout (where things
are in the frame), shapes and proportions, what objects are present or missing, colours and materials, lighting, and camera
viewpoint. Ignore that the render is simpler and less detailed; judge whether the same things are in the same places.

Reply with JSON only:
- score: 0-10 (0 = nothing in common, 5 = right kind of place but layout/objects clearly off, 8 = same layout and main
  objects with small differences, 10 = same scene).
- matches: what is already right (short phrases).
- differences: the most important differences, biggest first, each concrete and located
  (e.g. "left third: target has a large dark object close to the camera at waist height; render has nothing there",
  "camera: target looks level from ~1.6 m; render looks down from high above").
- actions: concrete fixes for the 3D scene, biggest first, as instructions an editor can apply
  (add / remove / move / resize / recolour / change material / change lighting / move camera), with numbers where you can."""

EDITOR_RULES = """You are editing a 3D scene so that its render matches the TARGET image more closely. You get the current
scene JSON, the critic's comparison and the target image. Apply the critic's actions: add missing objects, remove wrong ones,
move / resize / recolour them, set materials, adjust lights and the camera. Keep what already matches. Keep ids of objects
you keep, so the scene stays stable. Reply with the COMPLETE updated scene JSON (all objects, not just the changes)."""
