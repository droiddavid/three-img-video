/** The director's script (same shape as backend/app/models/director.py). Places are scene object ids, actor ids
 * or floor points, so a script works on any generated stage. */
export type ActionType =
  | 'walk_to' | 'run_to' | 'turn_to' | 'look_at' | 'wait' | 'sit' | 'stand_up' | 'pick_up' | 'put_down' | 'give'
  | 'reach' | 'point' | 'wave' | 'talk' | 'nod' | 'shake_head' | 'handshake' | 'hug' | 'clap' | 'bow'
  | 'climb_onto' | 'vault_over' | 'jump_down' | 'jump' | 'crouch';

export interface Actor {
  id: string;
  name?: string;
  description?: string;
  height?: number;
  /** Floor point [x, z]. */
  start?: [number, number];
  /** Or start next to this object / actor. */
  start_near?: string | null;
  /** Degrees: 0 = towards -z (away from a camera at +z), 90 = towards +x. */
  facing?: number;
  /** 'sitting': seated at the start (on start_near, if it is a seat). */
  start_pose?: 'standing' | 'sitting';
  /** Walks in from this edge of the stage, as the camera sees it. */
  enters_from?: 'left' | 'right' | 'back' | 'front' | null;
}

/** A small thing the scene lacks that the directions need (bag, cup, phone...). */
export interface Prop {
  id: string;
  label?: string;
  /** width, height, depth in metres */
  size?: [number, number, number];
  color?: string;
  held_by?: string | null;
  on?: string | null;
  at?: [number, number] | null;
}

export interface Action {
  actor: string;
  type: ActionType;
  target?: string | null;
  at?: [number, number] | null;
  start?: number | null;
  duration?: number | null;
  say?: string | null;
}

export type CameraMove = 'static' | 'orbit' | 'dolly_in' | 'dolly_out' | 'dolly_zoom' | 'crane_up' | 'crane_down'
  | 'track' | 'follow' | 'low_angle' | 'overhead';

export interface Shot {
  move: CameraMove;
  /** actor the camera is about (null = everyone) */
  subject?: string | null;
  /** degrees for orbit, metres for dollies and cranes */
  amount?: number | null;
}

export interface Script {
  title: string;
  actors: Actor[];
  actions: Action[];
  props?: Prop[];
  camera?: Shot;
  video_prompt?: string;
  notes?: string[];
}
