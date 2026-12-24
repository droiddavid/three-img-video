# Integrating the grey-box movie maker into AIAssetStudio

This document is for the Claude working in **AIAssetStudio** (`C:\sites\AIAssetStudio`). It explains the tech spike in
this folder (`C:\Users\droid\develop\three-img-video`) and how to carry its parts into AIAssetStudio. The spike was
built in a separate chat. The two chats can't talk to each other, so this file is the bridge. Read the spike code
directly when you need detail; paths below are relative to the spike folder.

Follow AIAssetStudio's own rules first (AGENTS.md, REQUIREMENTS.md, docs/HANDOFF.md, docs/ARCHITECTURE.md). Where
this document and those rules differ, those rules win. Nothing here has been changed in AIAssetStudio.

---

## 1. What the spike proves, and why

David's goal: the user directs a film in plain words. A **three.js grey-box stage** acts it out with mannequins and
grey vehicles, and **local MiniMax H3** (ComfyUI) only "skins" that animation into **photoreal** video. Because H3
follows the grey blockout, it doesn't add extra characters, morph people or invent camera moves.

### David's hard requirements (missing any one = failure)
1. A **grey blockout video with real cuts and lenses**, made from a description and **revised by commenting on
   frames**.
2. **Numbered reference images**: characters, props, and the location as a picture (H3 `<Picture N>`).
3. A **timed shot-list prompt** ("0–3 s wide shot, high angle…, 3–6 s tracking…"), **written by the AI**, not the
   user.
4. **Typing a correction.**
5. Use H3's **video-reference input** (the blockout goes in as `<Video 1>`), and **stitch clips** so a film can be any
   length (planned up to 60 s for now).

### Standing rules
- **Nothing hard-coded or specific to one environment.** Places are generated at runtime from the user's words
  and/or photo. Every fix must work for any imagined scene. The spike has street pieces (roads, bus stops) because
  David tested a street, but they are general building blocks, picked by the AI from the user's words.
- **The final video is always photorealistic**, whether the user gives only words, only pictures, or both. Missing
  reference pictures are generated first (character sheets, place picture), never a 3D snapshot.
- **Users range from children to seniors to pros.** No film words needed. Simple, uncluttered UI with step-by-step
  flow; expert tools behind "Advanced".
- Local only: Ollama for writing, ComfyUI Desktop with local H3. No cloud nodes.

---

## 2. How it works, end to end

```
Place (words and/or photo) ──> grey-box stage (three.js scene spec, built at runtime)
Story (words, 10–60 s)     ──> AI director: script = cast + timed actions + SHOT LIST   (Ollama, JSON schema)
                               └─ repaired in code (script_repair.py) because small models get details wrong
Stage                      ──> compiles the script on a nav grid: walking, running, vehicles driving in lanes
Blockout                   ──> film frame by frame through the shot list (real cuts, lenses, camera moves)
                               uploads grey + depth frames ──> ffmpeg grey.mp4 / depth.mp4
                               user pauses, types a correction (or edits a shot, or places a camera by hand)
Movie                      ──> split at shot cuts into clips of ≤ 8 s (192 frames at 24 fps)
                               per clip: H3 Reference-to-Video with grey blockout as <Video 1>,
                               numbered pictures <Picture 1..9>, "[Shot N] At 00:03.000, the shot cuts to…" prompt,
                               optional Fun ControlNet guide; then ffmpeg joins the clips
```

---

## 3. The parts, and what to carry over

### Backend (FastAPI, Python): port these, they are framework-neutral

| Spike file | What it does | Port? |
|---|---|---|
| `backend/app/models/director.py` | Script model: `Actor` (person or vehicle, `size`, `replaces` = scene object it stands in for), `Action` (walk_to, run_to, drive_to, sit, hug, vault_over… with `speed`), `ShotSpec` (start, end, size, angle, lens, move, subject, side, beat, `camera` = hand-placed view), `Script.validated()`, `cast_scene_vehicles()`, `missing_actions()` (re-asks the model if a verb the user wrote has no action). | **Yes**, as the Blockout data model. Shot fields map onto AIAssetStudio's Shot (duration, camera text, notes). |
| `backend/app/services/director_prompt.py` | System prompt + user payload for the director (scene objects with positions and "seen" side, road lanes, named places like "intersection", the place description, corrections focused on a paused time/shot). | **Yes**. Adapt the wording to AIAssetStudio's story/shot context. |
| `backend/app/services/script_repair.py` | Repairs what gemma4:e4b gets wrong: zero-length or overlapping shots, the same person cast twice, shot subjects inferred from the beat, vehicles the words say move but that only "wait" get a drive along their lane, traffic queued bumper to bumper around a slow vehicle. | **Yes**. Essential with small local models. |
| `backend/app/services/shot_list.py` | Shot words, timed shot-list lines, `segments()` (splits the film at cuts into clips ≤ max frames, H3 lengths 5+17k), `segment_prompt()` ("[Shot N] At mm:ss…"). | **Yes**. This is hard requirement 3. |
| `backend/app/services/street_layout.py` | Road lanes (mirrors the frontend road builder), tidies AI-designed streets (lane counts from the user's words, vehicles snapped into lanes without overlap, stray strips removed, bus stops moved onto sidewalks), named spots (intersections). | **Yes**, with the scene designer. |
| `backend/app/services/comfyui_workflows.py` → `h3_control_video_workflow()` | The H3 graph: `MiniMaxH3ReferenceToVideo` with `ref_images.ref_image_0..8` and **`ref_videos.ref_video_0` = the grey blockout (VHS_LoadVideo with skip_first_frames / frame_load_cap / custom size)**, turbo LoRA, BasicGuider, optional `MiniMaxH3FunControlNetApply`. | **Merge** into AIAssetStudio's `h3_workflow_builder.py`. AIAssetStudio doesn't use `ref_videos` yet: this is the key addition. |
| `backend/app/api/routes/director.py` | Endpoints: `POST /director/plan`, scripts save/load, recordings (`/recordings`, `/frames`, `/finish`), `POST /director/video` (per-clip H3 + join, out-of-memory fallbacks, auto reference pictures). | **Re-implement** as AIAssetStudio endpoints, run through its GPU queue (`queue_service.py`). |
| `backend/app/services/auto_refs.py` | Makes missing pictures: SDXL character sheet per actor; the place picture from the empty-set render + depth. | **Compare** with AIAssetStudio's Cast and places step, which already makes pictures. Probably use AIAssetStudio's. |
| `backend/app/services/ffmpeg_service.py` | `stitch_frames`, `join_clips` (trim + concat, keeps audio if all clips have it). | Reuse if AIAssetStudio has nothing equivalent (its `clip_split.py` / edit step may cover it). |
| `backend/app/models/scene.py`, `services/scene_prompt.py`, `ollama_service.design_scene()` | Scene spec the LLM designs (kinds: floor, wall…, terrain, forest, castle…, **road, shelter, vehicle**, primitives), gravity placement. | **Yes** if AIAssetStudio builds stages from words. |
| `services/photo3d_service.py`, `workers/photo3d_worker.py` | Photo → measured 3D stage (MoGe-2 + Grounding DINO + SAM2, runs in ComfyUI's venv). | **Later / optional.** MoGe-2 weights are non-commercial (CC BY-NC-SA). |
| `scenes/refine`, `compare.py`, MiniMax cloud, turntable, H3 still | Earlier experiments. | **Leave behind.** |

### Frontend (React + three.js in the spike): port the three.js, not the React

AIAssetStudio is Angular 21. The three.js code below has no React in it. Wrap it in **one Angular component** that
owns a `THREE.WebGLRenderer`, an `OrbitControls`, and a `Stage`.

| Spike file | What it does | Port? |
|---|---|---|
| `frontend/src/director/motion.ts` | Compiles a script into tracks: paths on the nav grid, walk/run timing by distance, vehicles driving (trapezoid speed), sitting, hugs, parkour, entering from an edge near the goal. `evaluate(plan, id, t)`. | **Yes**, as is. |
| `frontend/src/director/nav.ts` | Walkable grid from scene footprints. | **Yes.** |
| `frontend/src/director/mannequin.ts` | The mannequin rig (two-bone arm IK, hip hinge, foot grounding). | **Yes.** |
| `frontend/src/director/shots.ts` | `resolveShots` (fits AI times to the real animation length, splits shots > 8 s), `ShotCamera` (frames by size/angle/lens/side, avoids things in the way, moves), `parseShotLine` (a typed shot line is applied exactly, no AI). | **Yes.** |
| `frontend/src/director/stage.ts` | Puts the cast on the scene, hides scene objects a cast member stands in for, camera per shot, `setShots` for hand edits. | **Yes.** |
| `frontend/src/director/record.ts` | Films grey + depth frame by frame and uploads them in batches (with retry). | **Yes**, pointed at AIAssetStudio endpoints. |
| `frontend/src/three/*.ts` (`builders`, `world`, `street`, `vehicles`, `buildings`, `vegetation`, `procedural`) | Runtime scene builders, gravity `settle()`, roads with lanes, curbs, sidewalks and open junctions. | **Yes.** |
| `frontend/src/components/SceneView.tsx` | React Three Fiber canvas + passes (grey, depth, pose). | **Re-write** as the Angular component. The render passes in `recordStage` are the part to keep. |
| `frontend/src/components/MovieMaker.tsx` | The 4-step simple UI (Place, Story, Blockout, Movie). Blockout has "Camera view / Look around the stage", "Use this view for shot N", shot strip, per-shot edit, correction box. | **Use as the UI spec** for AIAssetStudio's Blockout step, not as code. |
| `DirectorPanel`, `PromptPanel`, `RefinePanel`, `PhotorealPanel`, `H3StillPanel`… | The old expert panels. | **Leave behind.** |

---

## 4. Where it fits in AIAssetStudio

AIAssetStudio's path: Idea → Story → Film bible → Script → Shots → Look tests → Cast and places → Storyboard →
Animatic → **Film it** → Edit and export. Shots already carry duration, camera text and up to 9 cast pictures (=
H3 refs). Default clip 8 s = 192 frames, the same as the spike.

Suggested: a **Blockout** step between **Storyboard** and **Film it**.
- The place is built from the shot's place (Cast and places) as words and/or the place picture.
- AIAssetStudio's Script and Shots become the director's input. The spike's shot list becomes the timed
  `[Shot N] At mm:ss` prompt.
- Each Shot's cast pictures are the numbered `<Picture N>` refs. The place picture is one of them.
- **Film it** sends each clip's slice of `grey.mp4` as `ref_videos.ref_video_0` (`<Video 1>`).

Check this against AIAssetStudio's REQUIREMENTS.md before building it; it is a suggestion.

---

## 5. Suggested order (small working slices)

1. **Backend data + services**: port `director.py` models, `shot_list.py`, `script_repair.py`, `street_layout.py`,
   `director_prompt.py`, with their tests (`backend/tests/test_shot_list.py`, `test_director.py`). No UI yet.
2. **H3 Video 1**: add `ref_videos.ref_video_0` to AIAssetStudio's H3 workflow builder, behind a flag, and prove a
   clip follows a grey video. Small, high value, testable alone.
3. **Stage component**: the three.js files from section 3 in one Angular component that shows a stage and plays a
   script. Look around + camera view.
4. **Blockout step UI**: film the blockout, shot strip, typed correction at the paused time, per-shot edit, "Use
   this view for shot N".
5. **Film it with the blockout**: per-clip slices of the blockout as Video 1, clips cut at shot changes, joined.

AIAssetStudio keeps working after every slice.

---

## 6. Lessons from David's real tests (don't repeat these)

- **H3 on his RTX 4070 laptop (8 GB)**: about 110–210 s per sampling step. Always use the turbo LoRA (4 steps
  "quick", 8 "better"). A 20 s film as ~12 s clips plus a full-size Video 1 ran 24+ minutes without finishing a step:
  keep clips ≤ 8 s, send Video 1 at half size, retry smaller on out-of-memory, and **never silently drop Video 1**
  (stop with a plain message instead).
- **gemma4:e4b** (the default; bigger models are too slow on his PC) often returns: shots with start = end (they
  vanish), the cast re-created under new ids after a correction, vehicles with only "wait", subjects missing, cars
  inside each other. Repair in code (`script_repair.py`, `street_layout.py`) rather than trusting the model.
- **Corrections**: a typed shot line must be applied exactly, locally, without the model. Hand-placed cameras must
  survive later corrections.
- **Framing**: size the shot by the real subject (a bus is 12 m, not car-sized). Things the cast stands in for are
  hidden and must not block the camera. Close shots with no subject should be on whoever is acting.
- **Likeness**: if the prompt text describes people differently from their pictures, H3 follows the text. Describe
  each person from their own picture. The place picture must have nobody in it (render the empty set).
- **Long Ollama replies**: big scenes can hit the reply limit. David's `.env` now has `OLLAMA_NUM_PREDICT=12000`,
  `OLLAMA_NUM_CTX=24576`.
- **Vite proxy + uvicorn**: intermittent 500s on uploads came from keep-alive races. Proxy to `127.0.0.1`, set uvicorn
  `timeout_keep_alive=75`, retry idempotent uploads.
- **Windows**: `asyncio` subprocesses fail under uvicorn reload; use `subprocess.run` in a thread.

## 7. Known weak spots in the spike

- Recording is about 1 frame/s on a weak GPU (a 60 s film = 1,440 frames per pass).
- A still shot can still be partly blocked by furniture or another person.
- Scene design quality depends on the small model. Missing building blocks (railways, bridges…) fall back to boxes.
- Untested at length on real H3: guide strength, steps, and how closely H3 follows Video 1 in every case.
- PrefixStream (knoic/ComfyUI-MiniMaxH3-PrefixStream) is a later option for one-take shots > 15 s and mask-repaint
  corrections. It turns off most anti-drift fixes when an external ref video is used.

## 8. Running the spike

```
cd C:\Users\droid\develop\three-img-video\backend
python run.py              (FastAPI on :8002)
cd ..\frontend
npm run dev                (Vite on :5173; /api and /media proxied to 127.0.0.1:8002)
```
Tests: `cd backend && python -m pytest -q`; frontend type check: `cd frontend && npx tsc -b`.
