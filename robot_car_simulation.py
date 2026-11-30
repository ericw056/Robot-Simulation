#!/usr/bin/env python3
"""
MuJoCo Robot Car Simulation  (EV3-style)  -  v2 with an AI opponent
=============================================================
Modes (click a card in the menu, or press 1 / 2 / 3):

  1) RACE            3 laps around a barrier track, checkpoint by checkpoint.
  2) DELIVERY vs AI  pick up cubes with the robot arm + claw and drop them in the
                     blue zone - while a rival AI robot does the same.
  3) DELIVERY SOLO   the same arena, no opponent.

How the AI works
----------------
* BLOCK TRACKER - the simulation keeps a live registry of every block: its (x, y)
  position, and whether it is FREE, held by YOU, held by the AI, or DELIVERED
  (and by whom). It is shown on the HUD (toggle with B), on the minimap, and it
  is what the AI reads to decide where to go.
* RANDOM ORDER - the AI shuffles the blocks and collects them in that random
  order (skipping any you grab first).
* MANHATTAN ROUTE - the AI only ever drives along the X or Y axis, turning in
  place by 90 degrees at the corners. Routes are found with Dijkstra on a
  rectilinear lane graph (lanes pass exactly through the start and goal, avoid
  the crates and other blocks, and corners are penalised so it prefers few
  turns). The current route is drawn on the floor (cyan) and on the minimap.
  It approaches each block along a straight line so the claw lands on it, grabs,
  carries it to the delivery zone along another Manhattan route, and drops it.

Telemetry
---------
Every run records a CSV log to the `telemetry/` folder next to this script, from the
GO signal until the run finishes (or you quit). It has one row about every 0.1 s plus
a row for each event (checkpoint, lap, grab, drop, delivery, respawn, finish).
Columns: time_s, event, mode, state, player_x/y/z (m), player_yaw_deg, player_speed_ms,
throttle, steer, boost, boost_active, and per mode: checkpoints_passed / lap / next_gate
(race), or claw_reach_m, claw_height_m, grip_closed, held_block, score_player, score_ai,
blocks_left, ai_x / ai_y / ai_yaw_deg / ai_speed_ms / ai_stage / ai_target, and each
block's x / y / state (delivery). Open it in Excel, Google Sheets or pandas.

Replays
-------
Every run is also recorded as a replay in the `replays/` folder (a compressed .npz file).
It stores the full simulation state every frame - every robot's pose, wheel angles, arm
and claw, and every block - not a video. That is much smaller than video, and lets the
replay viewer re-render the run from ANY camera (chase, the AI's view, overhead, first
person), pause, scrub and change speed. Press V on the finish screen to watch the run
you just played, or R in the menu to browse earlier replays.
Replay controls: SPACE pause/play, LEFT/RIGHT jump 5 s, UP/DOWN speed (0.25x-4x),
C cycle camera, R restart, click or drag the timeline bar to seek, ESC back to the menu,
E export the replay as an MP4 video, O open the videos folder.

MP4 export (needs:  pip install imageio imageio-ffmpeg):  pick a camera in the replay viewer,
press E, and the replay is re-rendered frame by frame (30 fps, with the HUD) into `videos/`.
From the command line:  python robot_car_simulation.py --export replays/<file>.npz [--camera N]
(camera 0 = chase you, then chase the AI robot if there is one, then overhead, first person).

Install:   pip install mujoco numpy pygame-ce      (plain `pygame` also works)
Run:       python robot_car_simulation.py
Headless Linux: MUJOCO_GL=egl python robot_car_simulation.py

Controls
--------
  W / S            throttle / brake & reverse (steering follows travel direction)
  A / D            steer left / right
  LEFT SHIFT       turbo boost
  C                chase / first-person camera
  R                respawn
  ENTER            restart the mode
  F / F11          fullscreen
  B                show / hide the block tracker (delivery)
  O                open the telemetry folder (also a button in the menu)
  V                watch the replay (finish screen)       R (menu)  replay list
  ESC              back to the menu (ESC in the menu quits)

  Race mode only:  arrow keys also drive.
  Delivery mode (claw):
    UP / DOWN      claw up / down        (or I / K)
    LEFT / RIGHT   retract / extend claw (or J / L)
    SPACE          close claw (grab a cube between the fingers) / open claw (drop)
    1              carry pose            2   pick pose (claw to the floor)
"""
import csv
import heapq
import json
import math
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass

import numpy as np
import mujoco
import pygame

# ----------------------------------------------------------------- settings
W, H = 1024, 640
COUNTDOWN = 3.0
BEST_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robot_car_best.json")

# --- race
LAPS = 3
N_GATES = 8
TRACK_HALF_W = 1.2

# --- delivery
N_CUBES = 6
ARENA = 7.0
ZONE_C = (0.0, 5.2)
ZONE_H = 1.1
CUBE_H = 0.035
CUBE_CANDIDATES = [(-5.2, -3.0), (5.0, -4.0), (-5.0, 1.0), (5.2, -0.5), (-1.8, -3.8),
                   (2.0, -1.0), (-2.0, 1.2), (-5.0, 4.5), (5.0, 4.2), (-3.5, 5.2),
                   (3.8, 3.5), (0.2, -1.5)]
OBSTACLES = [(-3.2, -1.5), (3.2, 1.5), (-2.8, 2.8), (2.8, -2.8)]      # 1x1 m crates
CUBE_COLORS = [(0.9, 0.2, 0.2), (0.2, 0.45, 0.95), (0.95, 0.85, 0.15),
               (0.65, 0.3, 0.85), (0.15, 0.8, 0.85), (1.0, 0.55, 0.1)]
CUBE_NAMES = ["RED", "BLUE", "YELLOW", "PURPLE", "CYAN", "ORANGE"]

# --- robot drive tuning
BASE_SPEED = 38.0
BOOST_SPEED = 55.0
TORQUE = 0.21
BOOST_TORQUE = 0.29
BRAKE_TORQUE = 0.30
COAST_TORQUE = 0.05
STEER_MIX = 0.40
REVERSE_SCALE = 0.6
WHEEL_R = 0.07
WHEEL_B = 0.13              # half track width

# --- arm geometry (car frame: x forward, z up, wheel axle at z = 0)
SH_X, SH_Z = 0.17, 0.08
L1, L2 = 0.21, 0.21
GRIP_L = 0.065
TIP_X_MIN, TIP_X_MAX = 0.30, 0.52
TIP_Z_MIN, TIP_Z_MAX = -0.035, 0.30
POSE_RACE = (0.30, 0.20)
POSE_CARRY = (0.32, 0.15)
POSE_PICK = (0.40, -0.035)
FINGER_OPEN, FINGER_ON_CUBE, FINGER_SHUT = 0.0, 0.029, 0.055
GRAB_RANGE = 0.075
ARM_GEOMS = ("arm_up", "arm_fore", "hub_s", "hub_e", "hub_w", "palm", "finger_l", "finger_r")

# --- AI tuning
AI_MAX_V = 1.7              # m/s   (the player can reach ~2.7, 3.9 boosted)
AI_MAX_W = 2.4              # rad/s
AI_CLEAR = 0.42             # clearance kept around crates when planning
AI_BOUND = ARENA - 0.75     # AI keeps its centre within +-AI_BOUND
AI_TURN_COST = 0.5          # metres-equivalent penalty per 90 degree corner
PICK_TX = 0.40              # claw reach used when picking (car frame x)
ROUTE_SLOTS = 14


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ================================================================== telemetry
TELEMETRY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "telemetry")
TELEMETRY_PERIOD = 0.1          # seconds between regular samples


class Telemetry:
    """Streams rows to a CSV file in the telemetry folder."""

    def __init__(self, mode, columns):
        os.makedirs(TELEMETRY_DIR, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(TELEMETRY_DIR, f"{mode}_{stamp}.csv")
        n = 1
        while os.path.exists(path):                 # restarted within the same second
            n += 1
            path = os.path.join(TELEMETRY_DIR, f"{mode}_{stamp}_{n}.csv")
        self.path = path
        self.columns = columns
        self.f = open(path, "w", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        self.w.writerow(columns)
        self.rows = 0

    def write(self, row):
        self.w.writerow([row.get(c, "") for c in self.columns])
        self.rows += 1
        if self.rows % 20 == 0:
            self.f.flush()

    def flush(self):
        if not self.f.closed:
            self.f.flush()

    def close(self):
        if not self.f.closed:
            self.f.close()


REPLAY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "replays")
VIDEO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "videos")


class Recorder:
    """Keeps the full simulation state of every frame so a run can be replayed."""

    def __init__(self):
        self.t, self.qpos, self.arm, self.aux, self.ev = [], [], [], [], []

    def add(self, t, qpos, arm, aux):
        self.t.append(t)
        self.qpos.append(qpos)
        self.arm.append(arm)
        self.aux.append(aux)

    def event(self, t, text):
        self.ev.append((float(t), str(text)))

    def save(self, mode):
        if len(self.t) < 60:                         # shorter than about a second: skip
            return None
        os.makedirs(REPLAY_DIR, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(REPLAY_DIR, f"{mode}_{stamp}.npz")
        n = 1
        while os.path.exists(path):
            n += 1
            path = os.path.join(REPLAY_DIR, f"{mode}_{stamp}_{n}.npz")
        np.savez_compressed(
            path, t=np.array(self.t, dtype=np.float32), qpos=np.stack(self.qpos),
            arm=np.stack(self.arm), aux=np.stack(self.aux), meta_mode=np.array(mode),
            ev_t=np.array([e[0] for e in self.ev], dtype=np.float32),
            ev_text=np.array([e[1] for e in self.ev], dtype="<U64"))
        return path


def list_replays(limit=8):
    """Newest replays first: [{path, mode, when, dur}]."""
    out = []
    try:
        names = [n for n in os.listdir(REPLAY_DIR) if n.endswith(".npz")]
    except OSError:
        return out
    names.sort(key=lambda n: os.path.getmtime(os.path.join(REPLAY_DIR, n)), reverse=True)
    for n in names[:limit]:
        p = os.path.join(REPLAY_DIR, n)
        try:
            z = np.load(p, allow_pickle=False)
            dur = float(z["t"][-1])
            mode = str(z["meta_mode"])
            z.close()
        except Exception:
            continue
        out.append({"path": p, "mode": mode, "dur": dur,
                    "when": time.strftime("%d %b %H:%M", time.localtime(os.path.getmtime(p)))})
    return out


def open_folder(path):
    """Open a folder in the system file browser (so the CSV can be copied out)."""
    try:
        os.makedirs(path, exist_ok=True)
        if sys.platform.startswith("win"):
            os.startfile(path)                      # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        pass


# ======================================================================= XML
def header_xml():
    return """
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/>
    <map znear="0.01" zfar="200"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.5 0.7 0.95" rgb2="0.1 0.12 0.22" width="512" height="512"/>
    <texture name="grass" type="2d" builtin="checker" rgb1="0.32 0.42 0.34" rgb2="0.36 0.47 0.38"
             width="512" height="512" mark="edge" markrgb="0.45 0.55 0.47"/>
    <material name="grass" texture="grass" texuniform="true" texrepeat="1 1" reflectance="0.05"/>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.40 0.42 0.46" rgb2="0.45 0.47 0.52"
             width="512" height="512" mark="edge" markrgb="0.55 0.57 0.62"/>
    <material name="floor" texture="floor" texuniform="true" texrepeat="1 1" reflectance="0.08"/>
  </asset>"""


def robot_xml(prefix, spawn, brick, arm, camera):
    p = prefix
    sx, sy, syaw = spawn
    qw, qz = math.cos(syaw / 2), math.sin(syaw / 2)
    ghost = 'contype="0" conaffinity="0"'
    br = " ".join(f"{v}" for v in brick)
    ar = " ".join(f"{v}" for v in arm)
    cam = '<camera name="fpv" pos="0.12 0 0.15" xyaxes="0 -1 0 0 0 1"/>' if camera else ""
    return f"""
    <body name="{p}car" pos="{sx:.3f} {sy:.3f} 0.074" quat="{qw:.5f} 0 0 {qz:.5f}">
      <freejoint name="{p}root"/>
      <inertial pos="0.03 0 0.025" mass="1.1" diaginertia="0.0046 0.0092 0.0119"/>
      <geom type="box" pos="0.04 0 0.03" size="0.16 0.09 0.012" rgba="0.35 0.36 0.4 1" friction="0.2 0.005 0.0001"/>
      <geom type="box" pos="0 0 0.08" size="0.09 0.06 0.04" rgba="{br} 1" friction="0.2 0.005 0.0001"/>
      <geom type="box" pos="0.01 0 0.121" size="0.045 0.035 0.001" {ghost} rgba="0.12 0.25 0.18 1"/>
      <geom type="box" pos="-0.06 0 0.121" size="0.012 0.04 0.001" {ghost} rgba="1 0.5 0.1 1"/>
      <geom type="box" pos="-0.05 0.08 0.035" size="0.045 0.02 0.03" {ghost} rgba="0.3 0.3 0.34 1"/>
      <geom type="box" pos="-0.05 -0.08 0.035" size="0.045 0.02 0.03" {ghost} rgba="0.3 0.3 0.34 1"/>
      <geom type="cylinder" pos="0.2 0.04 0.055" euler="0 90 0" size="0.026 0.014" {ghost} rgba="0.95 0.95 0.95 1"/>
      <geom type="cylinder" pos="0.2 0.04 0.055" euler="0 90 0" size="0.016 0.0145" {ghost} rgba="0.05 0.05 0.05 1"/>
      <geom type="cylinder" pos="0.2 -0.04 0.055" euler="0 90 0" size="0.026 0.014" {ghost} rgba="0.95 0.95 0.95 1"/>
      <geom type="cylinder" pos="0.2 -0.04 0.055" euler="0 90 0" size="0.016 0.0145" {ghost} rgba="0.05 0.05 0.05 1"/>
      <geom type="capsule" fromto="0.15 0 0.02 0.15 0 -0.04" size="0.01" {ghost} rgba="0.6 0.6 0.6 1"/>
      <geom type="sphere" pos="0.15 0 -0.04" size="0.03" rgba="0.75 0.75 0.78 1"
            friction="0.02 0.005 0.0001" priority="1"/>
      {cam}

      <!-- ARM + CLAW: visual-only geoms, repositioned from python every frame -->
      <geom name="{p}arm_up" type="capsule" fromto="0 0 0 {L1} 0 0" size="0.016" {ghost} rgba="{ar} 1"/>
      <geom name="{p}arm_fore" type="capsule" fromto="0 0 0 {L2} 0 0" size="0.014" {ghost} rgba="{ar} 1"/>
      <geom name="{p}hub_s" type="cylinder" size="0.026 0.03" euler="90 0 0" {ghost} rgba="0.25 0.25 0.28 1"/>
      <geom name="{p}hub_e" type="cylinder" size="0.024 0.03" euler="90 0 0" {ghost} rgba="0.25 0.25 0.28 1"/>
      <geom name="{p}hub_w" type="cylinder" size="0.02 0.03" euler="90 0 0" {ghost} rgba="0.25 0.25 0.28 1"/>
      <geom name="{p}palm" type="box" size="0.015 0.085 0.02" {ghost} rgba="0.3 0.3 0.34 1"/>
      <geom name="{p}finger_l" type="box" size="0.03 0.006 0.016" {ghost} rgba="0.15 0.15 0.17 1"/>
      <geom name="{p}finger_r" type="box" size="0.03 0.006 0.016" {ghost} rgba="0.15 0.15 0.17 1"/>

      <!-- DRIVEN WHEELS -->
      <body name="{p}wheel_l" pos="-0.05 0.13 0">
        <joint name="{p}wheel_l" type="hinge" axis="0 1 0" damping="0.002" armature="0.002"/>
        <inertial pos="0 0 0" mass="0.08" diaginertia="0.000115 0.000196 0.000115"/>
        <geom type="cylinder" size="0.07 0.025" euler="90 0 0" rgba="0.07 0.07 0.07 1" friction="1.2 0.005 0.0001"/>
        <geom type="box" size="0.05 0.0265 0.011" {ghost} rgba="0.95 0.95 0.95 1"/>
      </body>
      <body name="{p}wheel_r" pos="-0.05 -0.13 0">
        <joint name="{p}wheel_r" type="hinge" axis="0 1 0" damping="0.002" armature="0.002"/>
        <inertial pos="0 0 0" mass="0.08" diaginertia="0.000115 0.000196 0.000115"/>
        <geom type="cylinder" size="0.07 0.025" euler="90 0 0" rgba="0.07 0.07 0.07 1" friction="1.2 0.005 0.0001"/>
        <geom type="box" size="0.05 0.0265 0.011" {ghost} rgba="0.95 0.95 0.95 1"/>
      </body>
    </body>"""


def actuator_xml(prefixes):
    # motor index = 2 * robot index (left), 2 * robot index + 1 (right)
    out = ["\n  <actuator>"]
    for p in prefixes:
        for side in ("l", "r"):
            out.append(f'    <velocity name="{p}motor_{side}" joint="{p}wheel_{side}" kv="0.05" '
                       f'ctrllimited="true" ctrlrange="-60 60" forcelimited="true" '
                       f'forcerange="-{TORQUE} {TORQUE}"/>')
    out.append("  </actuator>")
    return "\n".join(out)


def assemble_xml(model_name, world, robots, floor_material):
    bodies = "".join(robot_xml(r["prefix"], r["spawn"], r["brick"], r["arm"], r["camera"]) for r in robots)
    return f"""
<mujoco model="{model_name}">
  {header_xml()}
  <worldbody>
    <light pos="8 -8 30" dir="-0.2 0.2 -1" directional="true" castshadow="true"/>
    <geom name="floor" type="plane" size="80 80 0.1" material="{floor_material}"/>
    {world}
    {bodies}
  </worldbody>
  {actuator_xml([r["prefix"] for r in robots])}
</mujoco>
"""


def wall_geom(a, b, col):
    return (f'<geom type="capsule" fromto="{a[0]:.3f} {a[1]:.3f} 0.1 {b[0]:.3f} {b[1]:.3f} 0.1" '
            f'size="0.1" rgba="{col}" friction="0.2 0.005 0.0001" priority="1"/>')


# ================================================================ arm kinematics
def reachable(tx, tz):
    X = tx - SH_X
    Zd = -((tz + GRIP_L) - SH_Z)
    D = math.hypot(X, Zd)
    dmax = (L1 + L2) * 0.97
    if D > dmax:
        X, Zd = X * dmax / D, Zd * dmax / D
    return X + SH_X, -Zd + SH_Z - GRIP_L


def arm_ik(tx, tz):
    X = tx - SH_X
    Zd = -((tz + GRIP_L) - SH_Z)
    D = math.hypot(X, Zd)
    D = max(min(D, (L1 + L2) * 0.97), abs(L1 - L2) + 0.02)
    ang = math.atan2(Zd, X)
    c2 = (D * D - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    q2 = math.acos(max(-1.0, min(1.0, c2)))
    q1 = ang - math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
    q3 = math.pi / 2 - q1 - q2
    return q1, q2, q3


# ======================================================== Manhattan route planner
def seg_hits(x1, y1, x2, y2, box):
    """Does the axis-aligned segment pass through the (inflated) box?"""
    cx, cy, hx, hy = box
    return (max(min(x1, x2), cx - hx) < min(max(x1, x2), cx + hx) and
            max(min(y1, y2), cy - hy) < min(max(y1, y2), cy + hy))


def seg_free(p, q, boxes):
    return not any(seg_hits(p[0], p[1], q[0], q[1], b) for b in boxes)


def point_in_boxes(p, boxes):
    return any(abs(p[0] - b[0]) < b[2] and abs(p[1] - b[1]) < b[3] for b in boxes)


def plan_rect(start, goal, boxes, bound=AI_BOUND, turn_cost=AI_TURN_COST):
    """Shortest rectilinear (Manhattan) route from start to goal.

    The route lives on a non-uniform lane grid whose lines pass exactly through
    start and goal and just outside every obstacle box, so every leg is an exact
    X or Y move. Corners cost `turn_cost`, so fewer turns are preferred.
    Returns a list of corner points [start, ..., goal], or None."""
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])
    xs = {round(v, 3) for v in np.arange(-math.floor(bound), math.floor(bound) + 0.01, 1.0)}
    ys = set(xs)
    xs.update([round(sx, 4), round(gx, 4)])
    ys.update([round(sy, 4), round(gy, 4)])
    for cx, cy, hx, hy in boxes:
        xs.update([round(cx - hx - 0.02, 4), round(cx + hx + 0.02, 4)])
        ys.update([round(cy - hy - 0.02, 4), round(cy + hy + 0.02, 4)])
    xs = sorted(v for v in xs if abs(v) <= bound or abs(v - sx) < 1e-3 or abs(v - gx) < 1e-3)
    ys = sorted(v for v in ys if abs(v) <= bound or abs(v - sy) < 1e-3 or abs(v - gy) < 1e-3)
    nx, ny = len(xs), len(ys)

    def idx(vals, v):
        return min(range(len(vals)), key=lambda i: abs(vals[i] - v))
    si, sj = idx(xs, sx), idx(ys, sy)
    gi, gj = idx(xs, gx), idx(ys, gy)
    DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    # A* over states (i, j, dir) ; dir 4 = none yet.  Manhattan distance is the heuristic.
    free_cache = {}

    def edge_free(i, j, ni, nj):
        key = (i, j, ni, nj) if (i, j) < (ni, nj) else (ni, nj, i, j)
        v = free_cache.get(key)
        if v is None:
            v = seg_free((xs[i], ys[j]), (xs[ni], ys[nj]), boxes)
            free_cache[key] = v
        return v

    def h(i, j):
        return abs(xs[i] - gx) + abs(ys[j] - gy)

    dist = {(si, sj, 4): 0.0}
    prev = {}
    heap = [(h(si, sj), 0.0, si, sj, 4)]
    found = None
    while heap:
        _, c, i, j, k = heapq.heappop(heap)
        if c > dist.get((i, j, k), 1e18) + 1e-12:
            continue
        if i == gi and j == gj:
            found = (i, j, k)
            break
        for nk, (di, dj) in enumerate(DIRS):
            ni, nj = i + di, j + dj
            if not (0 <= ni < nx and 0 <= nj < ny):
                continue
            if not edge_free(i, j, ni, nj):
                continue
            step = abs(xs[ni] - xs[i]) + abs(ys[nj] - ys[j])
            nc = c + step + (turn_cost if (k != 4 and k != nk) else 0.0)
            st = (ni, nj, nk)
            if nc < dist.get(st, 1e18) - 1e-12:
                dist[st] = nc
                prev[st] = (i, j, k)
                heapq.heappush(heap, (nc + h(ni, nj), nc, ni, nj, nk))
    if found is None:
        return None
    pts = []
    st = found
    while True:
        pts.append((xs[st[0]], ys[st[1]]))
        if st not in prev:
            break
        st = prev[st]
    pts.reverse()
    pts[0] = (sx, sy)
    pts[-1] = (gx, gy)
    return merge_collinear(pts)


def merge_collinear(pts):
    out = [np.array(pts[0], dtype=float)]
    for k in range(1, len(pts) - 1):
        a, b, c = np.array(out[-1]), np.array(pts[k], dtype=float), np.array(pts[k + 1], dtype=float)
        u, v = b - a, c - b
        if np.linalg.norm(u) < 1e-6:
            continue
        if abs(u[0] * v[1] - u[1] * v[0]) < 1e-9 and (u @ v) > 0:
            continue
        out.append(b)
    out.append(np.array(pts[-1], dtype=float))
    return out


def route_length(path):
    return sum(float(np.abs(path[k + 1] - path[k]).sum()) for k in range(len(path) - 1))


def route_turns(path):
    n = 0
    for k in range(1, len(path) - 1):
        u, v = path[k] - path[k - 1], path[k + 1] - path[k]
        if abs(u[0] * v[1] - u[1] * v[0]) > 1e-9:
            n += 1
    return n


def follow_step(pos, yaw, P, Q, phase):
    """One control step for driving the leg P->Q. Returns (v, w, phase, leg_done).
    phase 'turn' = rotate in place to the leg heading, 'drive' = go straight."""
    d = Q - P
    L = float(np.hypot(d[0], d[1]))
    if L < 1e-6:
        return 0.0, 0.0, "turn", True
    u = d / L
    h = math.atan2(u[1], u[0])
    psi = wrap(h - yaw)
    rem = float((Q - pos) @ u)
    e = float((pos - P) @ np.array([-u[1], u[0]]))       # + = left of the line
    if phase == "turn":
        if abs(psi) < 0.035:
            phase = "drive"
        else:
            w = max(-AI_MAX_W, min(AI_MAX_W, 2.5 * psi))
            w = math.copysign(max(abs(w), 0.45), w)
            return 0.0, w, "turn", False
    if rem <= 0.03:
        return 0.0, 0.0, "turn", True
    if abs(psi) > 0.45:
        return 0.0, 0.0, "turn", False
    v = min(AI_MAX_V, 0.30 + 1.5 * rem)
    w = max(-AI_MAX_W, min(AI_MAX_W, 3.0 * psi - 2.0 * e))
    return v, w, "drive", False


# ====================================================================== Robot
class Robot:
    """One EV3-style robot inside the shared MuJoCo model (player or AI)."""

    def __init__(self, model, prefix, motor0, stow, closed, spawn):
        N = mujoco.mjtObj
        self.model, self.prefix, self.motor0 = model, prefix, motor0
        self.stow, self.spawn = stow, spawn
        self.bid = mujoco.mj_name2id(model, N.mjOBJ_BODY, prefix + "car")
        jid = mujoco.mj_name2id(model, N.mjOBJ_JOINT, prefix + "root")
        self.root_q = int(model.jnt_qposadr[jid])
        self.root_d = int(model.jnt_dofadr[jid])
        self.gid = {n: mujoco.mj_name2id(model, N.mjOBJ_GEOM, prefix + n) for n in ARM_GEOMS}
        self.pad_local = np.array([0.4, 0.0, 0.0])
        self.reset(stow, closed, spawn)

    def reset(self, stow, closed, spawn):
        self.stow, self.spawn = stow, spawn
        self.arm_tgt = np.array(stow, dtype=float)
        self.arm_pos = self.arm_tgt.copy()
        self.grip_closed = closed
        self.finger = FINGER_SHUT if closed else FINGER_OPEN
        self.held = None
        self.pose_arm()

    # --- state helpers
    def pos(self, d):
        return d.xpos[self.bid]

    def rot(self, d):
        return d.xmat[self.bid].reshape(3, 3)

    def yaw(self, d):
        m = d.xmat[self.bid]
        return math.atan2(m[3], m[0])

    def fwd_speed(self, d):
        return float(d.qvel[self.root_d:self.root_d + 3] @ self.rot(d)[:, 0])

    def place(self, d, x, y, yaw):
        a = self.root_q
        d.qpos[a:a + 3] = [x, y, 0.074]
        d.qpos[a + 3:a + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        d.qvel[self.root_d:self.root_d + 8] = 0          # root (6) + two wheels
        d.ctrl[self.motor0:self.motor0 + 2] = 0

    def set_wheels(self, d, wl, wr):
        d.ctrl[self.motor0] = wl
        d.ctrl[self.motor0 + 1] = wr

    # --- arm (visual forward kinematics)
    def pose_arm(self):
        m = self.model
        q1, q2, q3 = arm_ik(*self.arm_pos)
        S = np.array([SH_X, 0.0, SH_Z])
        u1 = np.array([math.cos(q1), 0.0, -math.sin(q1)])
        a2 = q1 + q2
        u2 = np.array([math.cos(a2), 0.0, -math.sin(a2)])
        E = S + L1 * u1
        Wp = E + L2 * u2
        th = a2 + q3
        ax = np.array([math.cos(th), 0.0, -math.sin(th)])

        def yquat(beta):
            return np.array([math.cos(beta / 2), 0.0, math.sin(beta / 2), 0.0])

        def put(name, pos, quat=None):
            g = self.gid[name]
            m.geom_pos[g] = pos
            if quat is not None:
                m.geom_quat[g] = quat
        put("arm_up", S + 0.5 * L1 * u1, yquat(q1 + math.pi / 2))
        put("arm_fore", E + 0.5 * L2 * u2, yquat(a2 + math.pi / 2))
        put("hub_s", S)
        put("hub_e", E)
        put("hub_w", Wp)
        put("palm", Wp + 0.02 * ax, yquat(th))
        tip = Wp + GRIP_L * ax
        put("finger_l", tip + np.array([0.0, 0.07 - self.finger, 0.0]), yquat(th))
        put("finger_r", tip + np.array([0.0, -(0.07 - self.finger), 0.0]), yquat(th))
        self.pad_local = tip

    def update_arm(self, dt):
        tx = min(max(self.arm_tgt[0], TIP_X_MIN), TIP_X_MAX)
        tz = min(max(self.arm_tgt[1], TIP_Z_MIN), TIP_Z_MAX)
        self.arm_tgt[:] = reachable(tx, tz)
        self.arm_pos += (self.arm_tgt - self.arm_pos) * min(1.0, dt * 6.0)
        if self.grip_closed:
            f = FINGER_ON_CUBE if self.held is not None else FINGER_SHUT
        else:
            f = FINGER_OPEN
        self.finger += (f - self.finger) * min(1.0, dt * 10.0)
        self.pose_arm()

    def arm_ready(self):
        return float(np.linalg.norm(self.arm_pos - self.arm_tgt)) < 0.012

    def pad_world(self, d):
        return self.pos(d) + self.rot(d) @ self.pad_local


# ================================================================= base simulation
class BaseSimulation:
    mode_name = "simulation"
    help_text = ""
    cam_dist, cam_elev = 1.8, -20
    arrows_drive = True
    arm_enabled = False
    arm_stow = POSE_RACE
    player_brick = (0.82, 0.83, 0.86)
    player_arm = (0.95, 0.55, 0.1)

    def __init__(self, xml, best, player_spawn, ai_spawn=None):
        self.best = best
        self.spawn = player_spawn
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.robot = Robot(self.model, "", 0, self.arm_stow, not self.arm_enabled, player_spawn)
        self.bid = self.robot.bid
        self.ai = None
        if ai_spawn is not None:
            self.ai = Robot(self.model, "ai_", 2, POSE_CARRY, False, ai_spawn)

        self.renderer = mujoco.Renderer(self.model, H, W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.distance, self.cam.elevation = self.cam_dist, self.cam_elev
        self.cam_yaw = player_spawn[2]
        self.cam_look = np.array([player_spawn[0], player_spawn[1], 0.15])
        self.ref_yaw = player_spawn[2]
        self.fpv = False
        self.cmd = np.zeros(2)
        self.boost, self.boost_active = 1.0, False
        self.fwd_speed = 0.0
        self.tele, self.tele_path, self.tele_next = None, None, 0.0
        self.rec, self.rec_path = None, None

    # --------------------------------------------------------------- reset
    def reset_common(self):
        self.stop_telemetry()
        self.tele_path = None
        self.stop_recording()                        # keeps a partial replay if long enough
        self.rec_path = None
        mujoco.mj_resetData(self.model, self.data)
        self.robot.reset(self.arm_stow, not self.arm_enabled, self.spawn)
        self.robot.place(self.data, *self.spawn)
        if self.ai is not None:
            self.ai.reset(POSE_CARRY, False, self.ai.spawn)
            self.ai.place(self.data, *self.ai.spawn)
        self.cmd[:] = 0
        mujoco.mj_forward(self.model, self.data)
        self.prev_pos = self.data.xpos[self.bid].copy()
        self.state = "countdown"
        self.t0 = 0.0
        self.final_time = None
        self.new_record = False
        self.msg, self.msg_until = "", 0.0
        self.flip_t = 0.0
        self.boost = 1.0

    def place_car(self, x, y, yaw):
        self.robot.place(self.data, x, y, yaw)
        self.cmd[:] = 0
        mujoco.mj_forward(self.model, self.data)
        self.prev_pos = self.data.xpos[self.bid].copy()

    def flash(self, text, dur=1.2):
        self.msg, self.msg_until = text, self.data.time + dur

    # ------------------------------------------------------------ telemetry
    def telemetry_fields(self):
        d, rb = self.data, self.robot
        p = rb.pos(d)
        return {
            "mode": self.mode_name, "state": self.state,
            "player_x": round(float(p[0]), 3), "player_y": round(float(p[1]), 3),
            "player_z": round(float(p[2]), 3),
            "player_yaw_deg": round(math.degrees(rb.yaw(d)), 1),
            "player_speed_ms": round(float(self.fwd_speed), 3),
            "throttle": round(float(self.cmd[0]), 2), "steer": round(float(self.cmd[1]), 2),
            "boost": round(float(self.boost), 2), "boost_active": int(self.boost_active),
        }

    def sample(self, t, event=""):
        row = {"time_s": round(t, 3), "event": event}
        row.update(self.telemetry_fields())
        return row

    def start_telemetry(self):
        self.stop_telemetry()
        try:
            cols = ["time_s", "event"] + list(self.telemetry_fields().keys())
            self.tele = Telemetry(self.mode_name, cols)
            self.tele_path = self.tele.path
        except OSError:
            self.tele, self.tele_path = None, None
        self.tele_next = 0.0
        self.log_event("start")

    def stop_telemetry(self):
        if self.tele is not None:
            self.tele.close()
            self.tele = None

    def log_event(self, text):
        if self.rec is not None:
            self.rec.event(self.data.time - self.t0, text)
        if self.tele is not None:
            self.tele.write(self.sample(self.data.time - self.t0, text))

    # -------------------------------------------------------------- replay
    def record_aux(self):
        return []

    def capture(self):
        d = self.data
        robots = [self.robot] + ([self.ai] if self.ai is not None else [])
        arm = np.array([[r.arm_pos[0], r.arm_pos[1], r.finger] for r in robots], dtype=np.float32)
        return d.qpos.astype(np.float32), arm, np.array(self.record_aux(), dtype=np.float32)

    def start_recording(self):
        self.stop_recording()
        self.rec = Recorder()

    def stop_recording(self, capture_last=False):
        if self.rec is None:
            return
        if capture_last:
            self.rec.add(self.data.time - self.t0, *self.capture())
        path = self.rec.save(self.mode_name)
        if path:
            self.rec_path = path
        self.rec = None

    def record_tick(self):
        if self.rec is not None and self.state == "racing":
            self.rec.add(self.data.time - self.t0, *self.capture())

    def telemetry_tick(self):
        if self.tele is None or self.state != "racing":
            return
        t = self.data.time - self.t0
        if t >= self.tele_next:
            self.tele.write(self.sample(t))
            self.tele_next = t + TELEMETRY_PERIOD

    def open_telemetry_folder(self):
        if self.tele is not None:
            self.tele.flush()
        open_folder(TELEMETRY_DIR)

    # ------------------------------------------------------------- driving
    def drive(self, keys, dt, active):
        d = self.data
        rb = self.robot
        self.fwd_speed = fwd = rb.fwd_speed(d)

        def ax(neg, pos):
            return float(any(keys[k] for k in pos)) - float(any(keys[k] for k in neg))
        up = [pygame.K_w] + ([pygame.K_UP] if self.arrows_drive else [])
        dn = [pygame.K_s] + ([pygame.K_DOWN] if self.arrows_drive else [])
        lf = [pygame.K_a] + ([pygame.K_LEFT] if self.arrows_drive else [])
        rt = [pygame.K_d] + ([pygame.K_RIGHT] if self.arrows_drive else [])
        target = np.array([ax(dn, up), ax(rt, lf)])
        self.cmd += (target - self.cmd) * min(1.0, dt * 8.0)

        if not active:
            rb.set_wheels(d, 0.0, 0.0)
            self.boost_active = False
            return

        thr, steer = self.cmd
        want_boost = bool(keys[pygame.K_LSHIFT]) and thr > 0.2
        if want_boost and self.boost > 0.02:
            self.boost_active = True
            self.boost = max(0.0, self.boost - dt * 0.4)
        else:
            self.boost_active = False
            self.boost = min(1.0, self.boost + dt * 0.15)

        V = BOOST_SPEED if self.boost_active else BASE_SPEED
        lim = BOOST_TORQUE if self.boost_active else TORQUE

        if thr < -0.05 and fwd > 0.35:
            thr_eff, lim = 0.0, BRAKE_TORQUE
        elif thr > 0.05 and fwd < -0.35:
            thr_eff, lim = 0.0, BRAKE_TORQUE
        elif abs(thr) > 0.05:
            thr_eff = thr if thr > 0 else thr * REVERSE_SCALE
        else:
            thr_eff, lim = 0.0, COAST_TORQUE

        if abs(fwd) > 0.3:
            dirn = 1.0 if fwd > 0 else -1.0
        elif abs(thr) > 0.05:
            dirn = 1.0 if thr > 0 else -1.0
        else:
            dirn = 0.5

        vl = thr_eff - STEER_MIX * steer * dirn
        vr = thr_eff + STEER_MIX * steer * dirn
        m = max(abs(vl), abs(vr), 1.0)
        self.model.actuator_forcerange[0:2, 0] = -lim
        self.model.actuator_forcerange[0:2, 1] = lim
        rb.set_wheels(d, vl / m * V, vr / m * V)

    # ----------------------------------------------------------------- arm
    def update_arm(self, keys, dt, active):
        rb = self.robot
        if self.arm_enabled and active:
            dx = float(keys[pygame.K_RIGHT] or keys[pygame.K_l]) - float(keys[pygame.K_LEFT] or keys[pygame.K_j])
            dz = float(keys[pygame.K_UP] or keys[pygame.K_i]) - float(keys[pygame.K_DOWN] or keys[pygame.K_k])
            rb.arm_tgt[0] += dx * 0.30 * dt
            rb.arm_tgt[1] += dz * 0.35 * dt
        rb.update_arm(dt)

    def on_key(self, key):
        if key == pygame.K_c:
            self.fpv = not self.fpv
        elif key in (pygame.K_RETURN, pygame.K_BACKSPACE):
            self.reset()
        elif key == pygame.K_r and self.state != "countdown":
            self.respawn()
        elif key == pygame.K_o:
            self.open_telemetry_folder()

    # ---------------------------------------------------------------- step
    def substep(self):
        pass

    def before_physics(self, dt, active):
        pass

    def after_frame(self):
        pass

    def on_start(self):
        pass

    def step_frame(self, dt, keys):
        d = self.data
        if self.state == "countdown" and d.time >= COUNTDOWN:
            self.state = "racing"
            self.t0 = d.time
            self.on_start()
            self.start_telemetry()
            self.start_recording()
            self.flash("GO!", 1.0)
        active = self.state != "countdown"
        self.drive(keys, dt, active)
        self.update_arm(keys, dt, active)
        self.before_physics(dt, active)

        n = max(1, int(round(dt / self.model.opt.timestep)))
        for _ in range(n):
            mujoco.mj_step(self.model, d)
            self.substep()
        self.after_frame()
        self.telemetry_tick()
        self.record_tick()

        zb = self.robot.rot(d)[:, 2]
        self.flip_t = self.flip_t + dt if (active and zb[2] < 0.35) else 0.0
        if self.flip_t > 1.2:
            self.flip_t = 0.0
            self.respawn()

    # ------------------------------------------------------------ rendering
    def render(self):
        d = self.data
        pos = self.robot.pos(d)
        yaw = self.robot.yaw(d)
        if self.fpv:
            self.renderer.update_scene(d, camera="fpv")
            self.ref_yaw = yaw
        else:
            self.cam_yaw += wrap(yaw - self.cam_yaw) * 0.08
            self.cam_look += (pos + np.array([0, 0, 0.08]) - self.cam_look) * 0.25
            self.cam.azimuth = math.degrees(self.cam_yaw)
            self.cam.lookat[:] = self.cam_look
            self.renderer.update_scene(d, camera=self.cam)
            self.ref_yaw = self.cam_yaw
        pix = self.renderer.render()
        return pygame.image.frombuffer(pix.tobytes(), (W, H), "RGB")

    def close(self):
        self.stop_telemetry()
        self.stop_recording()
        self.renderer.close()

    # hooks used by the HUD ---------------------------------------------------
    def left_panel(self):
        return []

    def extra_lines(self):
        return []

    def status_lines(self):
        return []

    def target_xy(self):
        return None

    def draw_minimap_items(self, surf, to_map):
        pass

    def draw_overlay(self, surf, fonts):
        pass

    def finish_info(self):
        return "FINISH!", [], False

    def timer_value(self):
        if self.state == "countdown":
            return 0.0
        if self.state == "finished":
            return self.final_time
        return self.data.time - self.t0


# ================================================================ race mode
@dataclass
class Gate:
    x: float
    y: float
    yaw: float

    @property
    def n(self):
        return np.array([math.cos(self.yaw), math.sin(self.yaw)])


def make_centerline(scale, M=160):
    ts = np.linspace(0, 2 * math.pi, M, endpoint=False)
    f = 1 + 0.10 * np.cos(3 * ts)
    P = np.stack([10.0 * scale * np.cos(ts) * f, 6.5 * scale * np.sin(ts) * f], 1)
    T = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    Tn = np.roll(T, -1, 0)
    ang = np.abs(np.arctan2(T[:, 0] * Tn[:, 1] - T[:, 1] * Tn[:, 0], (T * Tn).sum(1)))
    ds = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    rmin = float(np.min(ds / np.maximum(ang, 1e-6)))
    return P, T, rmin


def build_track():
    scale = 1.0
    while True:
        P, T, rmin = make_centerline(scale)
        if rmin >= TRACK_HALF_W * 1.5 or scale > 2.5:
            break
        scale += 0.1
    N = np.stack([-T[:, 1], T[:, 0]], 1)
    left, right = P + N * TRACK_HALF_W, P - N * TRACK_HALF_W
    M = len(P)
    gates = []
    for i in range(N_GATES):
        k = i * M // N_GATES
        gates.append(Gate(P[k][0], P[k][1], math.atan2(T[k][1], T[k][0])))
    ks = M - 5
    spawn = (float(P[ks][0]), float(P[ks][1]), math.atan2(T[ks][1], T[ks][0]))
    return P, T, left, right, gates, spawn


def race_world_xml(P, left, right, gates):
    M = len(P)
    hw = TRACK_HALF_W
    parts = []
    for k in range(M):
        a, b = P[k], P[(k + 1) % M]
        mid, seg = (a + b) / 2, b - a
        ln = float(np.linalg.norm(seg))
        yaw = math.degrees(math.atan2(seg[1], seg[0]))
        parts.append(
            f'<geom type="box" pos="{mid[0]:.3f} {mid[1]:.3f} 0.003" euler="0 0 {yaw:.2f}" '
            f'size="{ln / 2 + 0.1:.3f} {hw + 0.1:.3f} 0.003" contype="0" conaffinity="0" rgba="0.16 0.17 0.2 1"/>')
        if k % 2 == 0:
            parts.append(
                f'<geom type="box" pos="{mid[0]:.3f} {mid[1]:.3f} 0.0065" euler="0 0 {yaw:.2f}" '
                f'size="{ln * 0.3:.3f} 0.02 0.0005" contype="0" conaffinity="0" rgba="0.9 0.9 0.9 1"/>')
    for side in (left, right):
        for k in range(M):
            col = "0.9 0.15 0.15 1" if (k // 2) % 2 == 0 else "0.95 0.95 0.95 1"
            parts.append(wall_geom(side[k], side[(k + 1) % M], col))
    for i, g in enumerate(gates):
        parts.append(
            f'<body name="gate{i}" pos="{g.x:.3f} {g.y:.3f} 0" euler="0 0 {math.degrees(g.yaw):.3f}">'
            f'<geom name="g{i}_s" type="box" pos="0 0 0.009" size="0.07 {hw:.3f} 0.003" contype="0" conaffinity="0" rgba="1 .5 .1 1"/>'
            f'<geom name="g{i}_p" type="box" pos="0 0 0.35" size="0.01 {hw:.3f} 0.3" contype="0" conaffinity="0" rgba="1 .5 .1 0.05"/>'
            f'<geom name="g{i}_a" type="cylinder" pos="0 {hw:.3f} 0.4" size="0.04 0.4" contype="0" conaffinity="0" rgba="1 .5 .1 1"/>'
            f'<geom name="g{i}_b" type="cylinder" pos="0 {-hw:.3f} 0.4" size="0.04 0.4" contype="0" conaffinity="0" rgba="1 .5 .1 1"/>'
            f'</body>')
    return "".join(parts)


class RaceSimulation(BaseSimulation):
    mode_name = "race"
    help_text = "W/S throttle & reverse | A/D steer | SHIFT boost | C camera | R respawn | F fullscreen | ESC menu"
    cam_dist, cam_elev = 1.7, -20
    arrows_drive = True
    arm_enabled = False
    arm_stow = POSE_RACE

    def __init__(self, best):
        (self.P, self.T, self.left, self.right,
         self.gates, spawn) = build_track()
        robots = [dict(prefix="", spawn=spawn, brick=self.player_brick, arm=self.player_arm, camera=True)]
        xml = assemble_xml("race", race_world_xml(self.P, self.left, self.right, self.gates), robots, "grass")
        super().__init__(xml, best, spawn)
        N = mujoco.mjtObj
        self.gate_geoms = []
        for i in range(N_GATES):
            ids = [mujoco.mj_name2id(self.model, N.mjOBJ_GEOM, f"g{i}_{s}") for s in ("s", "a", "b")]
            portal = mujoco.mj_name2id(self.model, N.mjOBJ_GEOM, f"g{i}_p")
            self.gate_geoms.append((ids, portal))
        self.reset()

    def reset(self):
        self.reset_common()
        self.count = 0
        self.lap_t0 = 0.0
        self.lap_times = []
        self.recolor()

    def seq_pos(self):
        return self.count % N_GATES

    def next_gate_index(self):
        return (self.seq_pos() + 1) % N_GATES

    def on_start(self):
        self.lap_t0 = self.data.time

    def respawn(self):
        if self.count == 0:
            self.place_car(*self.spawn)
        else:
            g = self.gates[((self.count - 1) % N_GATES + 1) % N_GATES]
            p = np.array([g.x, g.y]) + g.n * 0.5
            self.place_car(p[0], p[1], g.yaw)
        self.flash("RESPAWNED")
        self.log_event("respawn")

    def record_aux(self):
        return [self.count]

    def telemetry_fields(self):
        f = super().telemetry_fields()
        f["checkpoints_passed"] = self.count
        f["lap"] = min(self.count // N_GATES + 1, LAPS)
        f["next_gate"] = self.next_gate_index()
        return f

    def recolor(self):
        s = self.seq_pos()
        for gi, (ids, portal) in enumerate(self.gate_geoms):
            pos = (gi - 1) % N_GATES
            if pos == s and self.state != "finished":
                fc, pc = (0.1, 1.0, 0.25, 1), (0.1, 1.0, 0.25, 0.28)
            elif pos < s:
                fc, pc = (0.4, 0.4, 0.45, 1), (0.4, 0.4, 0.45, 0.0)
            else:
                fc, pc = (1.0, 0.5, 0.1, 1), (1.0, 0.5, 0.1, 0.05)
            for gid in ids:
                self.model.geom_rgba[gid] = fc
            self.model.geom_rgba[portal] = pc

    def after_frame(self):
        if self.state != "racing":
            return
        pos = self.data.xpos[self.bid]
        g = self.gates[self.next_gate_index()]
        n = g.n
        t = np.array([-n[1], n[0]])
        rel0 = self.prev_pos[:2] - [g.x, g.y]
        rel1 = pos[:2] - [g.x, g.y]
        d0, d1 = rel0 @ n, rel1 @ n
        if d0 < 0 <= d1:
            a = d0 / (d0 - d1)
            hit = rel0 + a * (rel1 - rel0)
            if abs(hit @ t) <= TRACK_HALF_W + 0.2:
                self.gate_passed()
        self.prev_pos = pos.copy()

    def gate_passed(self):
        self.count += 1
        now = self.data.time
        if self.count % N_GATES == 0:
            lap = now - self.lap_t0
            self.lap_times.append(lap)
            self.lap_t0 = now
            if self.best["lap"] is None or lap < self.best["lap"]:
                self.best["lap"] = lap
            self.flash(f"LAP {self.count // N_GATES}  {lap:.2f}s", 2.0)
            self.log_event(f"lap_{self.count // N_GATES}_complete_{lap:.2f}s")
        else:
            self.flash("CHECKPOINT", 0.6)
            self.log_event(f"checkpoint_{self.count}")
        if self.count >= LAPS * N_GATES:
            self.state = "finished"
            self.final_time = now - self.t0
            if self.best["race"] is None or self.final_time < self.best["race"]:
                self.best["race"] = self.final_time
                self.new_record = True
            save_best(self.best)
            self.log_event("race_finished")
            self.stop_telemetry()
            self.stop_recording(capture_last=True)
        self.recolor()

    def left_panel(self):
        lap = min(self.count // N_GATES + 1, LAPS)
        chk = self.seq_pos() if self.state != "finished" else N_GATES
        return [(f"LAP   {lap}/{LAPS}", None), (f"CHKPT {chk}/{N_GATES}", None),
                (f"BEST  {fmt(self.best['race'])}", (255, 220, 120))]

    def extra_lines(self):
        return [(f"Lap {i + 1}: {fmt(t)}", (200, 230, 255)) for i, t in enumerate(self.lap_times)]

    def target_xy(self):
        if self.state == "finished":
            return None
        g = self.gates[self.next_gate_index()]
        return np.array([g.x, g.y])

    def finish_info(self):
        lines = [f"Lap {i + 1}: {fmt(t)}" for i, t in enumerate(self.lap_times)]
        return "FINISH!", lines, self.new_record

    def minimap_bounds(self):
        pts = np.vstack([self.left, self.right])
        return pts.min(0), pts.max(0)

    def draw_minimap_items(self, surf, to_map):
        for side in (self.left, self.right):
            pygame.draw.lines(surf, (120, 125, 140), True, [to_map(p[0], p[1]) for p in side], 2)
        s = self.seq_pos()
        for i, g in enumerate(self.gates):
            t = np.array([-g.n[1], g.n[0]]) * TRACK_HALF_W
            a, b = to_map(g.x - t[0], g.y - t[1]), to_map(g.x + t[0], g.y + t[1])
            pos_in_lap = (i - 1) % N_GATES
            if pos_in_lap == s and self.state != "finished":
                c = (60, 255, 100)
            elif pos_in_lap < s:
                c = (110, 110, 120)
            else:
                c = (255, 140, 30)
            pygame.draw.line(surf, c, a, b, 4)


# ============================================================== delivery mode
def delivery_world_xml():
    parts = []
    pts = np.arange(-ARENA, ARENA + 0.01, 1.0)
    for k in range(len(pts) - 1):
        col = "0.9 0.15 0.15 1" if k % 2 == 0 else "0.95 0.95 0.95 1"
        a, b = pts[k], pts[k + 1]
        parts.append(wall_geom((a, -ARENA), (b, -ARENA), col))
        parts.append(wall_geom((a, ARENA), (b, ARENA), col))
        parts.append(wall_geom((-ARENA, a), (-ARENA, b), col))
        parts.append(wall_geom((ARENA, a), (ARENA, b), col))
    zx, zy = ZONE_C
    parts.append(f'<geom type="box" pos="{zx} {zy} 0.004" size="{ZONE_H} {ZONE_H} 0.004" contype="0" conaffinity="0" rgba="0.1 0.55 0.9 1"/>')
    parts.append(f'<geom type="box" pos="{zx} {zy} 0.009" size="{ZONE_H - 0.12} {ZONE_H - 0.12} 0.002" contype="0" conaffinity="0" rgba="0.15 0.7 1.0 1"/>')
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(f'<geom type="cylinder" pos="{zx + sx * ZONE_H} {zy + sy * ZONE_H} 0.3" size="0.05 0.3" contype="0" conaffinity="0" rgba="0.1 0.7 1 1"/>')
    parts.append(f'<geom type="cylinder" pos="{zx} {zy} 1.2" size="0.08 1.2" contype="0" conaffinity="0" rgba="0.2 0.8 1 0.18"/>')
    for (ox, oy) in OBSTACLES:
        parts.append(f'<geom type="box" pos="{ox} {oy} 0.3" size="0.5 0.5 0.3" rgba="0.55 0.45 0.35 1" friction="0.2 0.005 0.0001" priority="1"/>')
    for i in range(N_CUBES):
        c = CUBE_COLORS[i % len(CUBE_COLORS)]
        parts.append(
            f'<body name="cube{i}" pos="{20 + i} 20 0.04"><freejoint name="cube{i}_j"/>'
            f'<geom name="cube{i}_g" type="box" size="{CUBE_H} {CUBE_H} {CUBE_H}" mass="0.05" '
            f'rgba="{c[0]} {c[1]} {c[2]} 1" friction="1.0 0.01 0.001"/></body>')
    # AI route drawn on the floor (hidden under the floor until used) + target ring
    for i in range(ROUTE_SLOTS):
        parts.append(f'<geom name="route{i}" type="box" pos="0 0 -1" size="8 0.025 0.002" contype="0" conaffinity="0" rgba="0.1 0.9 1 0.85"/>')
    parts.append('<geom name="ring" type="cylinder" pos="0 0 -1" size="0.08 0.002" contype="0" conaffinity="0" rgba="0.1 0.9 1 0.7"/>')
    return "".join(parts)


class ManhattanAI:
    """Collects the blocks in a random order using axis-aligned (Manhattan) routes."""

    def __init__(self, simulation, robot):
        self.g, self.r = simulation, robot
        self.order = random.sample(range(N_CUBES), N_CUBES)     # random collection order
        self.stage = "select"
        self.stage_t0 = 0.0
        self.target = None
        self.path, self.seg, self.phase = [], 0, "turn"
        self.after = "arm_lower"
        self.tries = 0
        self.skip = {}
        self.grab_ok = False
        self.resume = "select"
        self.reverse_until = 0.0
        self.stuck_pos, self.stuck_yaw, self.stuck_t = None, 0.0, 0.0
        self.status = "Starting up"
        self.drops = 0

    # ----------------------------------------------------------- utilities
    def go(self, stage):
        self.stage = stage
        self.stage_t0 = self.g.data.time

    def elapsed(self):
        return self.g.data.time - self.stage_t0

    def stop(self):
        self.r.set_wheels(self.g.data, 0.0, 0.0)

    def drive_vw(self, v, w):
        wl = (v - w * WHEEL_B) / WHEEL_R
        wr = (v + w * WHEEL_B) / WHEEL_R
        m = max(abs(wl), abs(wr), 1e-9)
        if m > BASE_SPEED:
            wl, wr = wl * BASE_SPEED / m, wr * BASE_SPEED / m
        self.r.set_wheels(self.g.data, wl, wr)

    def obstacles(self, exclude, clear):
        boxes = [(ox, oy, 0.5 + clear, 0.5 + clear) for ox, oy in OBSTACLES]
        for i, b in enumerate(self.g.blocks):
            if i == exclude or b["done"] or self.g.holder_of(i) is not None:
                continue
            h = CUBE_H + clear * 0.7
            boxes.append((b["pos"][0], b["pos"][1], h, h))
        return boxes

    def route(self, start, goal, exclude):
        for clear in (AI_CLEAR, 0.30, 0.20):
            boxes = self.obstacles(exclude, clear)
            path = plan_rect(start, goal, boxes)
            if path is not None:
                return path, boxes
        return None, None

    # -------------------------------------------------------------- planning
    def plan_pick(self):
        g, r, d = self.g, self.r, self.g.data
        b = g.blocks[self.target]
        if b["done"] or g.holder_of(self.target) is not None:
            self.go("select")
            return
        B = b["pos"][:2]
        start = r.pos(d)[:2].copy()
        best = None
        cands = []
        for hd in (0.0, math.pi / 2, math.pi, -math.pi / 2):
            u = np.array([math.cos(hd), math.sin(hd)])
            S = B - PICK_TX * u                     # stand here, block is PICK_TX ahead
            A = B - (PICK_TX + 0.8) * u             # straight run-up along the heading
            if max(abs(S[0]), abs(S[1]), abs(A[0]), abs(A[1])) > AI_BOUND:
                continue
            cands.append((float(np.abs(A - start).sum()), hd, S, A))
        cands.sort(key=lambda c: c[0])
        for _, hd, S, A in cands[:2]:               # plan the two most promising approaches
            path, boxes = self.route(start, A, self.target)
            if path is None:
                continue
            if not seg_free(A, S, boxes) or point_in_boxes(S, boxes):
                continue
            full = merge_collinear([p for p in path] + [S])
            cost = route_length(full) + AI_TURN_COST * route_turns(full)
            if best is None or cost < best[0]:
                best = (cost, full, hd)
        if best is None:
            self.skip[self.target] = d.time + 15.0
            self.status = f"Can't reach {CUBE_NAMES[self.target]} - skipping"
            self.go("select")
            return
        self.set_path(best[1], "arm_lower")
        self.status = (f"To {CUBE_NAMES[self.target]} block: {len(best[1]) - 1} legs, "
                       f"{route_length(best[1]):.1f} m")

    def plan_drop(self):
        g, r, d = self.g, self.r, self.g.data
        zx, zy = ZONE_C
        # choose a free slot in the zone (avoid blocks already sitting there)
        slots = [-0.9 + 0.3 * k for k in range(7)]
        random.shuffle(slots)
        sx = slots[0]
        for cand in slots:
            if all(not (b["done"] and abs(b["pos"][0] - (zx + cand)) < 0.25 and abs(b["pos"][1] - (zy + 0.02)) < 0.5)
                   for b in g.blocks):
                sx = cand
                break
        D = np.array([zx + sx, zy - 0.30])           # claw tip lands near the zone centre
        A = np.array([zx + sx, zy - 1.9])
        start = r.pos(d)[:2].copy()
        path, boxes = self.route(start, A, None)
        if path is None:
            self.status = "No route to the zone - recovering"
            self.reverse_until = d.time + 0.8
            self.resume = "plan_drop"
            self.go("recover")
            return
        full = merge_collinear(list(path) + [D])
        self.set_path(full, "release")
        self.status = f"Carrying to the zone: {len(full) - 1} legs, {route_length(full):.1f} m"

    def set_path(self, path, after):
        self.path, self.seg, self.phase, self.after = path, 0, "turn", after
        self.stuck_pos, self.stuck_t = None, 0.0
        self.go("follow")

    # --------------------------------------------------------------- update
    def update(self, dt):
        g, r, d = self.g, self.r, self.g.data
        now = d.time
        if r.rot(d)[2, 2] < 0.35:                              # flipped: set upright
            p = r.pos(d)
            r.place(d, p[0], p[1], r.yaw(d))
            mujoco.mj_forward(g.model, d)
            self.go("plan_drop" if r.held is not None else "select")
        st = self.stage

        if st == "select":
            self.stop()
            for idx in self.order:
                b = g.blocks[idx]
                if b["done"] or g.holder_of(idx) is not None or self.skip.get(idx, 0) > now:
                    continue
                self.target, self.tries = idx, 0
                self.go("plan_pick")
                return
            if r.held is not None:
                self.go("plan_drop")
            else:
                self.status = "Waiting for a free block"
        elif st == "plan_pick":
            self.plan_pick()
        elif st == "plan_drop":
            self.plan_drop()
        elif st == "follow":
            self.follow(dt)
        elif st == "recover":
            self.drive_vw(-0.6, 0.0)
            if now >= self.reverse_until:
                self.stop()
                self.go(self.resume)
        elif st == "arm_lower":
            self.stop()
            if self.elapsed() < 0.05:
                b = g.blocks[self.target]
                rel = r.rot(d).T @ (b["pos"] - r.pos(d))      # block in the robot frame
                r.grip_closed = False
                r.arm_tgt[:] = (min(max(rel[0], TIP_X_MIN), TIP_X_MAX), TIP_Z_MIN)
                self.status = f"Lowering claw over {CUBE_NAMES[self.target]}"
            elif r.arm_ready() and self.elapsed() > 0.4:
                self.go("grab")
        elif st == "grab":
            self.stop()
            r.grip_closed = True
            self.grab_ok = g.try_grab(r, "ai")
            self.status = "Grabbing" if self.grab_ok else "Missed - retrying"
            self.go("grab_wait")
        elif st == "grab_wait":
            self.stop()
            if self.elapsed() > 0.5:
                r.arm_tgt[:] = POSE_CARRY
                if not self.grab_ok:
                    r.grip_closed = False
                self.go("arm_raise" if self.grab_ok else "arm_raise_fail")
        elif st == "arm_raise":
            self.stop()
            if r.arm_ready() and self.elapsed() > 0.3:
                self.go("plan_drop")
        elif st == "arm_raise_fail":
            self.stop()
            if r.arm_ready() and self.elapsed() > 0.3:
                self.tries += 1
                if self.tries >= 3:
                    self.skip[self.target] = now + 20.0
                    self.go("select")
                else:
                    self.go("plan_pick")
        elif st == "release":
            self.stop()
            r.grip_closed = False
            g.release(r)
            self.status = "Dropped in the zone"
            self.go("release_wait")
        elif st == "release_wait":
            self.stop()
            if self.elapsed() > 0.8:
                self.drops += 1
                self.go("select")

    def follow(self, dt):
        g, r, d = self.g, self.r, self.g.data
        # give up on a block somebody else took
        if r.held is None and self.target is not None:
            if g.holder_of(self.target) is not None or g.blocks[self.target]["done"]:
                self.stop()
                self.go("select")
                return
        if self.seg >= len(self.path) - 1:
            self.stop()
            self.go(self.after)
            return
        pos = r.pos(d)[:2]
        yaw = r.yaw(d)
        P, Q = self.path[self.seg], self.path[self.seg + 1]
        v, w, self.phase, done = follow_step(pos, yaw, P, Q, self.phase)
        if done:
            self.seg += 1
            self.phase = "turn"
            self.stop()
            return
        self.drive_vw(v, w)
        # stuck detection (e.g. pushed by the player)
        self.stuck_t += dt
        if self.stuck_pos is None:
            self.stuck_pos, self.stuck_yaw, self.stuck_t = pos.copy(), yaw, 0.0
        elif self.stuck_t > 2.0:
            moved = float(np.linalg.norm(pos - self.stuck_pos))
            turned = abs(wrap(yaw - self.stuck_yaw))
            if moved < 0.05 and turned < 0.08:
                self.reverse_until = d.time + 0.9
                self.resume = "plan_drop" if r.held is not None else "plan_pick"
                self.status = "Blocked - backing up and re-planning"
                self.go("recover")
            self.stuck_pos, self.stuck_yaw, self.stuck_t = pos.copy(), yaw, 0.0


class DeliverySimulation(BaseSimulation):
    arrows_drive = False
    arm_enabled = True
    arm_stow = POSE_CARRY
    cam_dist, cam_elev = 2.1, -28
    ai_brick = (0.85, 0.25, 0.25)
    ai_arm = (0.2, 0.8, 0.85)

    def __init__(self, best, with_ai):
        self.with_ai = with_ai
        self.mode_name = "delivery_vs_ai" if with_ai else "delivery_solo"
        self.show_tracker = True
        p_spawn = (1.5 if with_ai else 0.0, -5.5, math.pi / 2)
        a_spawn = (-1.5, -5.5, math.pi / 2) if with_ai else None
        robots = [dict(prefix="", spawn=p_spawn, brick=self.player_brick, arm=self.player_arm, camera=True)]
        if with_ai:
            robots.append(dict(prefix="ai_", spawn=a_spawn, brick=self.ai_brick, arm=self.ai_arm, camera=False))
        xml = assemble_xml("delivery", delivery_world_xml(), robots, "floor")
        super().__init__(xml, best, p_spawn, a_spawn)
        self.help_text = "W/S/A/D drive | arrows/IJKL claw | SPACE grab/drop | 1 carry 2 pick | B tracker | F fullscreen | ESC menu"
        N = mujoco.mjtObj
        m = self.model
        # ---- block registry: every block, its position and who has it
        self.blocks = []
        for i in range(N_CUBES):
            jid = mujoco.mj_name2id(m, N.mjOBJ_JOINT, f"cube{i}_j")
            self.blocks.append({
                "id": i, "name": CUBE_NAMES[i],
                "body": mujoco.mj_name2id(m, N.mjOBJ_BODY, f"cube{i}"),
                "geom": mujoco.mj_name2id(m, N.mjOBJ_GEOM, f"cube{i}_g"),
                "qadr": int(m.jnt_qposadr[jid]), "dadr": int(m.jnt_dofadr[jid]),
                "color": np.array([*CUBE_COLORS[i], 1.0]),
                "pos": np.zeros(3), "state": "free", "done": False,
                "last": None, "by": None,
            })
        self.route_gid = [mujoco.mj_name2id(m, N.mjOBJ_GEOM, f"route{i}") for i in range(ROUTE_SLOTS)]
        self.ring_gid = mujoco.mj_name2id(m, N.mjOBJ_GEOM, "ring")
        self.reset()

    # --------------------------------------------------------------- reset
    def reset(self):
        self.reset_common()
        d = self.data
        spots = random.sample(CUBE_CANDIDATES, N_CUBES)
        for b, (x, y) in zip(self.blocks, spots):
            yaw = random.uniform(0, math.pi / 2)
            a = b["qadr"]
            d.qpos[a:a + 3] = [x, y, CUBE_H + 0.002]
            d.qpos[a + 3:a + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            d.qvel[b["dadr"]:b["dadr"] + 6] = 0
            b.update(done=False, state="free", last=None, by=None)
            self.model.geom_rgba[b["geom"]] = b["color"]
            self.model.geom_contype[b["geom"]] = 1
            self.model.geom_conaffinity[b["geom"]] = 1
        mujoco.mj_forward(self.model, d)
        self.update_blocks()
        self.scores = {"player": 0, "ai": 0, "neutral": 0}
        self.ai_ctrl = ManhattanAI(self, self.ai) if self.with_ai else None
        self.winner = None

    def respawn(self):
        self.place_car(*self.spawn)
        self.flash("BACK TO START")
        self.log_event("player_respawn")

    # ------------------------------------------------------- block tracking
    def holder_of(self, i):
        if self.robot.held == i:
            return "player"
        if self.ai is not None and self.ai.held == i:
            return "ai"
        return None

    def update_blocks(self):
        d = self.data
        for i, b in enumerate(self.blocks):
            b["pos"] = d.xpos[b["body"]].copy()
            h = self.holder_of(i)
            b["state"] = "delivered" if b["done"] else (h if h else "free")

    def free_blocks(self):
        return [b for b in self.blocks if b["state"] == "free"]

    def try_grab(self, robot, who):
        d = self.data
        pad = robot.pad_world(d)
        best, bd = None, 1e9
        for i, b in enumerate(self.blocks):
            if b["done"] or self.holder_of(i) is not None:
                continue
            dist = float(np.linalg.norm(d.xpos[b["body"]] - pad))
            if dist < bd:
                best, bd = i, dist
        if best is not None and bd < GRAB_RANGE:
            robot.held = best
            b = self.blocks[best]
            b["last"] = who
            self.log_event(f"{who}_grab_{b['name'].lower()}")
            self.model.geom_contype[b["geom"]] = 0
            self.model.geom_conaffinity[b["geom"]] = 0
            return True
        return False

    def release(self, robot):
        if robot.held is None:
            return
        d = self.data
        b = self.blocks[robot.held]
        self.log_event(f"{'player' if robot is self.robot else 'ai'}_drop_{b['name'].lower()}")
        self.model.geom_contype[b["geom"]] = 1
        self.model.geom_conaffinity[b["geom"]] = 1
        d.qvel[b["dadr"]:b["dadr"] + 3] = d.qvel[robot.root_d:robot.root_d + 3]
        robot.held = None

    # ----------------------------------------------------------- player claw
    def toggle_grip(self):
        if self.state == "countdown":
            return
        rb = self.robot
        if not rb.grip_closed:
            rb.grip_closed = True
            if self.try_grab(rb, "player"):
                self.flash("GOT IT!", 0.8)
        else:
            rb.grip_closed = False
            self.release(rb)

    def on_key(self, key):
        super().on_key(key)
        if key == pygame.K_SPACE:
            self.toggle_grip()
        elif key == pygame.K_1:
            self.robot.arm_tgt[:] = POSE_CARRY
        elif key == pygame.K_2:
            self.robot.arm_tgt[:] = POSE_PICK
        elif key == pygame.K_b:
            self.show_tracker = not self.show_tracker

    # ---------------------------------------------------------- simulation
    def substep(self):
        d = self.data
        for rb in (self.robot, self.ai):
            if rb is not None and rb.held is not None:
                b = self.blocks[rb.held]
                a = b["qadr"]
                d.qpos[a:a + 3] = rb.pad_world(d)
                d.qpos[a + 3:a + 7] = d.xquat[rb.bid]
                d.qvel[b["dadr"]:b["dadr"] + 6] = 0

    def before_physics(self, dt, active):
        self.update_blocks()
        if self.ai is not None:
            if active and self.state == "racing":
                self.ai_ctrl.update(dt)
            else:
                self.ai.set_wheels(self.data, 0.0, 0.0)
            self.ai.update_arm(dt)
            self.update_route_visuals()

    def after_frame(self):
        d = self.data
        if self.robot.held is not None or (self.ai is not None and self.ai.held is not None):
            mujoco.mj_forward(self.model, d)
        self.update_blocks()
        if self.state != "racing":
            return
        zx, zy = ZONE_C
        for i, b in enumerate(self.blocks):
            if b["done"] or self.holder_of(i) is not None:
                continue
            p = d.xpos[b["body"]]
            speed = float(np.linalg.norm(d.qvel[b["dadr"]:b["dadr"] + 3]))
            if abs(p[0] - zx) < ZONE_H and abs(p[1] - zy) < ZONE_H and p[2] < 0.1 and speed < 0.3:
                b["done"] = True
                who = b["last"] or "neutral"
                b["by"] = who
                self.scores[who] += 1
                self.log_event(f"delivered_{b['name'].lower()}_by_{who}")
                col = {"player": (0.2, 1.0, 0.35, 1), "ai": (1.0, 0.3, 0.3, 1)}.get(who, (0.9, 0.9, 0.9, 1))
                self.model.geom_rgba[b["geom"]] = col
                total = sum(self.scores.values())
                if total >= N_CUBES:
                    self.finish()
                else:
                    tag = {"player": "YOU", "ai": "AI", "neutral": "PUSHED IN"}[who]
                    self.flash(f"{tag} delivered {b['name']}", 1.4)
        self.update_blocks()

    def finish(self):
        self.state = "finished"
        self.final_time = self.data.time - self.t0
        p, a = self.scores["player"], self.scores["ai"]
        if not self.with_ai:
            self.winner = "solo"
            key = "delivery"
            won = True
        else:
            self.winner = "player" if p > a else ("ai" if a > p else "draw")
            key = "delivery_ai"
            won = self.winner == "player"
        if won and (self.best.get(key) is None or self.final_time < self.best[key]):
            self.best[key] = self.final_time
            self.new_record = True
        save_best(self.best)
        self.log_event(f"finished_winner_{self.winner}")
        self.stop_telemetry()
        self.stop_recording(capture_last=True)

    # ------------------------------------------------------- AI visualisation
    def update_route_visuals(self):
        m = self.model
        ai = self.ai_ctrl
        pts = []
        if ai.stage in ("follow",) and len(ai.path) - ai.seg >= 2:
            pts = ai.path[ai.seg:]
        k = 0
        for i in range(len(pts) - 1):
            if k >= ROUTE_SLOTS:
                break
            P, Q = pts[i], pts[i + 1]
            L = float(np.abs(Q - P).sum())
            if L < 1e-3:
                continue
            gid = self.route_gid[k]
            horizontal = abs(Q[0] - P[0]) >= abs(Q[1] - P[1])
            m.geom_pos[gid] = [(P[0] + Q[0]) / 2, (P[1] + Q[1]) / 2, 0.016]
            m.geom_size[gid] = [L / 2, 0.025, 0.002] if horizontal else [0.025, L / 2, 0.002]
            m.geom_rbound[gid] = L / 2 + 0.03
            k += 1
        for j in range(k, ROUTE_SLOTS):
            m.geom_pos[self.route_gid[j]] = [0, 0, -1]
        # ring around the block the AI is going for
        if ai.target is not None and ai.stage in ("plan_pick", "follow", "arm_lower", "grab", "grab_wait") \
                and self.ai.held is None:
            p = self.blocks[ai.target]["pos"]
            m.geom_pos[self.ring_gid] = [p[0], p[1], 0.016]
        else:
            m.geom_pos[self.ring_gid] = [0, 0, -1]

    # ----------------------------------------------------------- telemetry
    def record_aux(self):
        codes = [(1 if b["by"] == "player" else 2 if b["by"] == "ai" else 3) if b["done"] else 0
                 for b in self.blocks]
        return codes + [self.scores["player"], self.scores["ai"]]

    def telemetry_fields(self):
        f = super().telemetry_fields()
        rb, d = self.robot, self.data
        f["claw_reach_m"] = round(float(rb.arm_pos[0]), 3)
        f["claw_height_m"] = round(float(rb.arm_pos[1]) + 0.07, 3)
        f["grip_closed"] = int(rb.grip_closed)
        f["held_block"] = self.blocks[rb.held]["name"] if rb.held is not None else ""
        f["score_player"] = self.scores["player"]
        f["score_ai"] = self.scores["ai"]
        f["blocks_left"] = N_CUBES - sum(self.scores.values())
        if self.ai is not None:
            ap = self.ai.pos(d)
            tgt = self.ai_ctrl.target
            f["ai_x"] = round(float(ap[0]), 3)
            f["ai_y"] = round(float(ap[1]), 3)
            f["ai_yaw_deg"] = round(math.degrees(self.ai.yaw(d)), 1)
            f["ai_speed_ms"] = round(self.ai.fwd_speed(d), 3)
            f["ai_stage"] = self.ai_ctrl.stage
            f["ai_target"] = CUBE_NAMES[tgt] if tgt is not None else ""
        for b in self.blocks:
            n = b["name"].lower()
            f[f"{n}_x"] = round(float(b["pos"][0]), 3)
            f[f"{n}_y"] = round(float(b["pos"][1]), 3)
            f[f"{n}_state"] = b["state"]
        return f

    # ----------------------------------------------------------- HUD hooks
    def left_panel(self):
        if self.with_ai:
            top = (f"YOU {self.scores['player']}   AI {self.scores['ai']}", None)
        else:
            top = (f"CUBES {self.scores['player']}/{N_CUBES}", None)
        left = N_CUBES - sum(self.scores.values())
        key = "delivery_ai" if self.with_ai else "delivery"
        return [top, (f"LEFT  {left}", None), (f"BEST  {fmt(self.best.get(key))}", (255, 220, 120))]

    def status_lines(self):
        rb = self.robot
        lines = []
        if self.with_ai and self.ai_ctrl is not None:
            lines.append((f"AI: {self.ai_ctrl.status}", (255, 150, 150)))
        lines.append((f"CLAW HEIGHT {max(0.0, (rb.arm_pos[1] + 0.07) * 100):4.0f} cm   REACH {rb.arm_pos[0] * 100 - 17:3.0f} cm",
                      (210, 210, 210)))
        if rb.held is not None:
            lines.append(("CLAW: HOLDING A BLOCK -> take it to the blue zone, SPACE to drop", (80, 255, 120)))
        elif rb.grip_closed:
            lines.append(("CLAW: CLOSED (empty) - SPACE to open", (255, 200, 100)))
        else:
            pad = rb.pad_world(self.data)
            near = [b for b in self.blocks if b["state"] == "free"
                    and np.linalg.norm(b["pos"] - pad) < GRAB_RANGE]
            if near:
                lines.append(("CLAW: OPEN - BLOCK IN RANGE! press SPACE to grab", (80, 255, 120)))
            else:
                lines.append(("CLAW: OPEN - lower it over a block (key 2), then SPACE", (210, 210, 210)))
        return lines

    def target_xy(self):
        if self.state == "finished":
            return None
        if self.robot.held is not None:
            return np.array(ZONE_C)
        pos = self.robot.pos(self.data)[:2]
        free = self.free_blocks()
        if not free:
            return np.array(ZONE_C)
        b = min(free, key=lambda b: float(np.linalg.norm(b["pos"][:2] - pos)))
        return b["pos"][:2].copy()

    def finish_info(self):
        p, a = self.scores["player"], self.scores["ai"]
        if not self.with_ai:
            return "ALL DELIVERED!", [f"{N_CUBES} blocks in {fmt(self.final_time)}"], self.new_record
        title = {"player": "YOU WIN!", "ai": "AI WINS", "draw": "DRAW"}[self.winner]
        lines = [f"You {p}  -  AI {a}"]
        if self.scores["neutral"]:
            lines.append(f"{self.scores['neutral']} pushed in")
        return title, lines, self.new_record

    def minimap_bounds(self):
        return np.array([-ARENA, -ARENA]), np.array([ARENA, ARENA])

    def draw_minimap_items(self, surf, to_map):
        corners = [to_map(-ARENA, -ARENA), to_map(ARENA, -ARENA), to_map(ARENA, ARENA), to_map(-ARENA, ARENA)]
        pygame.draw.lines(surf, (120, 125, 140), True, corners, 2)
        zx, zy = ZONE_C
        a, b = to_map(zx - ZONE_H, zy + ZONE_H), to_map(zx + ZONE_H, zy - ZONE_H)
        pygame.draw.rect(surf, (40, 150, 230), (a[0], a[1], b[0] - a[0], b[1] - a[1]), 0)
        for (ox, oy) in OBSTACLES:
            p, q = to_map(ox - 0.5, oy + 0.5), to_map(ox + 0.5, oy - 0.5)
            pygame.draw.rect(surf, (120, 100, 80), (p[0], p[1], q[0] - p[0], q[1] - p[1]), 0)
        # the AI's current Manhattan route
        if self.ai_ctrl is not None and self.ai_ctrl.stage == "follow":
            pts = self.ai_ctrl.path[self.ai_ctrl.seg:]
            if len(pts) >= 2:
                pygame.draw.lines(surf, (60, 230, 255), False, [to_map(p[0], p[1]) for p in pts], 2)
        # block tracker on the map
        for b in self.blocks:
            col = tuple(int(255 * v) for v in b["color"][:3])
            pt = to_map(b["pos"][0], b["pos"][1])
            if b["done"]:
                col = (60, 255, 100) if b["by"] == "player" else ((255, 90, 90) if b["by"] == "ai" else (230, 230, 230))
            pygame.draw.circle(surf, col, pt, 3)
        if self.ai is not None:
            d = self.data
            ap = self.ai.pos(d)
            dp = to_map(ap[0], ap[1])
            yaw = self.ai.yaw(d)
            pygame.draw.circle(surf, (255, 90, 90), dp, 4)
            pygame.draw.line(surf, (255, 90, 90), dp, (dp[0] + math.cos(yaw) * 10, dp[1] - math.sin(yaw) * 10), 2)

    def draw_overlay(self, surf, fonts):
        if not self.show_tracker:
            return
        small = fonts[0]
        x0, y0 = 12, 132
        panel(surf, (x0, y0, 330, 24 + 22 * N_CUBES), 110)
        draw_text(surf, small, "BLOCK TRACKER  (B hides)", (x0 + 10, y0 + 4), (200, 210, 230))
        for i, b in enumerate(self.blocks):
            y = y0 + 26 + 22 * i
            col = tuple(int(255 * v) for v in b["color"][:3])
            pygame.draw.rect(surf, col, (x0 + 10, y + 2, 14, 14))
            st = b["state"]
            if st == "delivered":
                label = {"player": "DONE (you)", "ai": "DONE (AI)"}.get(b["by"], "DONE")
                tc = (60, 255, 100) if b["by"] == "player" else ((255, 120, 120) if b["by"] == "ai" else (220, 220, 220))
            elif st == "player":
                label, tc = "held by YOU", (120, 255, 150)
            elif st == "ai":
                label, tc = "held by AI", (255, 140, 140)
            else:
                label, tc = "free", (255, 255, 255)
            draw_text(surf, small, f"{b['name']:<6} ({b['pos'][0]:5.1f},{b['pos'][1]:5.1f})  {label}",
                      (x0 + 32, y), tc)


# ============================================================== replay viewer
class ReplayViewer:
    """Plays a recorded run back by restoring the saved state each frame (no physics)."""
    SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0]

    def __init__(self, simulation, z):
        self.g = simulation
        self.t = np.array(z["t"], dtype=float)
        self.qpos = np.array(z["qpos"])
        self.arm = np.array(z["arm"])
        self.aux = np.array(z["aux"])
        self.ev_t = np.array(z["ev_t"], dtype=float)
        self.ev_text = [str(x) for x in z["ev_text"]]
        self.mode = str(z["meta_mode"])
        z.close()
        if self.qpos.shape[1] != simulation.model.nq or len(self.t) < 2:
            raise ValueError("replay does not match this version of the simulation")
        self.dur = float(self.t[-1])
        self.pos_t, self.playing, self.speed_i = 0.0, True, 2
        self.names = ["Chase: you"] + (["Chase: AI robot"] if simulation.ai is not None else []) \
            + ["Overhead", "First person"]
        self.cam_i = 0
        self.cam_yaw, self.cam_look = 0.0, np.zeros(3)
        self.snap = True
        self.last_idx = -1
        self.info = ""
        self.name = "replay"
        self.toast_text, self.toast_until = "", 0
        self.bar = pygame.Rect(60, H - 64, W - 120, 16)
        simulation.state = "racing"
        self.update(0.0)

    # ---- playback
    def seek(self, t):
        self.pos_t = min(max(float(t), 0.0), self.dur)
        self.last_idx = -1
        self.snap = True

    def apply(self, i):
        g = self.g
        d, m = g.data, g.model
        d.qpos[:] = self.qpos[i]
        d.qvel[:] = 0
        robots = [g.robot] + ([g.ai] if g.ai is not None else [])
        for r, (tx, tz, f) in zip(robots, self.arm[i]):
            r.arm_pos[:] = (tx, tz)
            r.finger = float(f)
            r.pose_arm()
        aux = self.aux[i]
        if self.mode.startswith("delivery"):
            palette = {1: (0.2, 1.0, 0.35, 1), 2: (1.0, 0.3, 0.3, 1)}
            for k, b in enumerate(g.blocks):
                code = int(aux[k])
                m.geom_rgba[b["geom"]] = b["color"] if code == 0 else palette.get(code, (0.9, 0.9, 0.9, 1))
            p, a = int(aux[N_CUBES]), int(aux[N_CUBES + 1])
            self.info = f"YOU {p}   AI {a}" if g.ai is not None else f"CUBES {p}/{N_CUBES}"
        else:
            cnt = int(aux[0])
            if cnt != g.count:
                g.count = cnt
                g.state = "racing"
                g.recolor()
            self.info = f"LAP {min(cnt // N_GATES + 1, LAPS)}/{LAPS}   CHKPT {cnt % N_GATES}/{N_GATES}"
        mujoco.mj_forward(m, d)

    def update(self, dt):
        if self.playing:
            self.pos_t += dt * self.SPEEDS[self.speed_i]
            if self.pos_t >= self.dur:
                self.pos_t, self.playing = self.dur, False
        i = int(np.searchsorted(self.t, self.pos_t, side="right")) - 1
        i = max(0, min(i, len(self.t) - 1))
        if i != self.last_idx:
            self.apply(i)
            self.last_idx = i

    def on_key(self, key):
        if key == pygame.K_SPACE:
            if self.pos_t >= self.dur - 1e-6:
                self.seek(0.0)
                self.playing = True
            else:
                self.playing = not self.playing
        elif key == pygame.K_LEFT:
            self.seek(self.pos_t - 5.0)
        elif key == pygame.K_RIGHT:
            self.seek(self.pos_t + 5.0)
        elif key == pygame.K_UP:
            self.speed_i = min(len(self.SPEEDS) - 1, self.speed_i + 1)
        elif key == pygame.K_DOWN:
            self.speed_i = max(0, self.speed_i - 1)
        elif key == pygame.K_c:
            self.cam_i = (self.cam_i + 1) % len(self.names)
            self.snap = True
        elif key == pygame.K_r:
            self.seek(0.0)
            self.playing = True
        elif key == pygame.K_e:
            return "export"
        elif key == pygame.K_o:
            open_folder(VIDEO_DIR)
        return None

    def say(self, text, secs=5.0):
        self.toast_text = text
        self.toast_until = pygame.time.get_ticks() + int(secs * 1000)

    def on_click(self, pos):
        if self.bar.inflate(0, 28).collidepoint(pos):
            frac = (pos[0] - self.bar.x) / float(self.bar.w)
            self.seek(frac * self.dur)

    # ---- drawing
    def render(self):
        g = self.g
        d = g.data
        name = self.names[self.cam_i]
        if name == "First person":
            g.renderer.update_scene(d, camera="fpv")
        elif name == "Overhead":
            g.cam.azimuth, g.cam.elevation = 90, -85
            g.cam.distance = 32.0 if self.mode == "race" else 17.0
            g.cam.lookat[:] = (0.0, 0.0, 0.0)
            g.renderer.update_scene(d, camera=g.cam)
        else:
            rb = g.ai if (name == "Chase: AI robot" and g.ai is not None) else g.robot
            pos, yaw = rb.pos(d), rb.yaw(d)
            if self.snap:
                self.cam_yaw, self.cam_look = yaw, pos + np.array([0, 0, 0.08])
                self.snap = False
            else:
                self.cam_yaw += wrap(yaw - self.cam_yaw) * 0.15
                self.cam_look += (pos + np.array([0, 0, 0.08]) - self.cam_look) * 0.3
            g.cam.azimuth, g.cam.elevation, g.cam.distance = math.degrees(self.cam_yaw), g.cam_elev, g.cam_dist
            g.cam.lookat[:] = self.cam_look
            g.renderer.update_scene(d, camera=g.cam)
        pix = g.renderer.render()
        return pygame.image.frombuffer(pix.tobytes(), (W, H), "RGB")

    def draw_hud(self, surf, fonts, for_video=False):
        small, mid, big = fonts
        if for_video:
            panel(surf, (12, 12, 330, 76))
            draw_text(surf, small, f"{fmt(self.pos_t)} / {fmt(self.dur)}", (24, 20))
            draw_text(surf, small, f"Camera: {self.names[self.cam_i]}", (24, 44))
        else:
            panel(surf, (12, 12, 330, 118))
            draw_text(surf, mid, "REPLAY", (24, 18), (255, 200, 80))
            draw_text(surf, small, f"{fmt(self.pos_t)} / {fmt(self.dur)}", (24, 56))
            draw_text(surf, small, f"Speed {self.SPEEDS[self.speed_i]:g}x   {'PLAYING' if self.playing else 'PAUSED'}", (24, 78))
            draw_text(surf, small, f"Camera: {self.names[self.cam_i]}", (24, 100))
        panel(surf, (W - 262, 12, 250, 40))
        draw_text(surf, small, self.info, (W - 252, 22))
        # latest event banner
        k = int(np.searchsorted(self.ev_t, self.pos_t, side="right")) - 1
        if k >= 0 and self.pos_t - self.ev_t[k] < 2.5 and self.ev_text[k] != "start":
            draw_text(surf, mid, self.ev_text[k].replace("_", " "), (W // 2, 110), (255, 230, 80), center=True)
        if for_video:
            return
        # timeline
        pygame.draw.rect(surf, (40, 40, 40), self.bar)
        pygame.draw.rect(surf, (80, 200, 255), (self.bar.x, self.bar.y, int(self.bar.w * self.pos_t / self.dur), self.bar.h))
        for et in self.ev_t:
            x = self.bar.x + int(self.bar.w * et / self.dur)
            pygame.draw.line(surf, (255, 200, 80), (x, self.bar.y - 5), (x, self.bar.y + self.bar.h + 5), 2)
        pygame.draw.rect(surf, (230, 230, 230), self.bar, 1)
        draw_text(surf, small, "SPACE pause | LEFT/RIGHT 5s | UP/DOWN speed | C cam | E export MP4 | R restart | ESC",
                  (12, H - 28), (210, 210, 210))
        if self.toast_text and pygame.time.get_ticks() < self.toast_until:
            draw_text(surf, small, self.toast_text, (W // 2, H - 96), (130, 255, 160), center=True)

    def export_mp4(self, screen, fonts, fps=30):
        """Re-render the whole replay with the current camera into videos/*.mp4."""
        try:
            import imageio.v2 as imageio
        except ImportError:
            self.say("MP4 export needs:  pip install imageio imageio-ffmpeg", 8)
            return None
        slug = self.names[self.cam_i].lower().replace(":", "").replace(" ", "_")
        os.makedirs(VIDEO_DIR, exist_ok=True)
        out = os.path.join(VIDEO_DIR, f"{self.name}_{slug}.mp4")
        try:
            writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=8, macro_block_size=16)
        except Exception as ex:                       # for example ffmpeg is missing
            self.say(f"Could not start the video encoder: {ex}", 8)
            return None
        keep = (self.pos_t, self.playing)
        total = int(self.dur * fps) + 1
        cancelled = False
        self.snap = True
        try:
            for k in range(total):
                self.pos_t = min(k / fps, self.dur)
                i = int(np.searchsorted(self.t, self.pos_t, side="right")) - 1
                i = max(0, min(i, len(self.t) - 1))
                self.apply(i)
                self.last_idx = i
                surf = self.render().copy()           # copy: the rendered surface is read-only
                self.draw_hud(surf, fonts, for_video=True)
                writer.append_data(np.transpose(pygame.surfarray.array3d(surf), (1, 0, 2)))
                if k % 8 == 0:
                    pct = (k + 1) / total
                    screen.blit(surf, (0, 0))
                    panel(screen, (W // 2 - 250, H // 2 - 40, 500, 80), 190)
                    draw_text(screen, fonts[0], f"Exporting MP4... {int(pct * 100)}%   (ESC cancels)",
                              (W // 2, H // 2 - 16), center=True)
                    pygame.draw.rect(screen, (40, 40, 40), (W // 2 - 230, H // 2 + 8, 460, 16))
                    pygame.draw.rect(screen, (80, 200, 255), (W // 2 - 230, H // 2 + 8, int(460 * pct), 16))
                    pygame.display.flip()
                    pygame.event.pump()
                    if pygame.key.get_pressed()[pygame.K_ESCAPE]:
                        cancelled = True
                        break
        finally:
            writer.close()
            self.pos_t, self.playing = keep
            self.last_idx, self.snap = -1, True
        pygame.event.clear()
        if cancelled:
            try:
                os.remove(out)
            except OSError:
                pass
            self.say("Export cancelled", 4)
            return None
        self.say(f"Saved videos/{os.path.basename(out)}", 8)
        return out

    def close(self):
        self.g.close()


# ====================================================================== HUD
def fmt(t):
    if t is None:
        return "--:--.--"
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


def draw_text(surf, font, text, pos, color=(255, 255, 255), center=False):
    img = font.render(text, True, color)
    r = img.get_rect()
    if center:
        r.center = pos
    else:
        r.topleft = pos
    surf.blit(font.render(text, True, (0, 0, 0)), r.move(2, 2))
    surf.blit(img, r)


def panel(surf, rect, alpha=110):
    s = pygame.Surface(rect[2:], pygame.SRCALPHA)
    s.fill((0, 0, 0, alpha))
    surf.blit(s, rect[:2])


def draw_arrow(surf, simulation, small):
    tgt = simulation.target_xy()
    if tgt is None:
        return
    pos = simulation.robot.pos(simulation.data)[:2]
    v = tgt - pos
    dist = float(np.linalg.norm(v))
    rel = wrap(math.atan2(v[1], v[0]) - simulation.ref_yaw)
    cx, cy = W // 2, 56
    dx, dy = -math.sin(rel), -math.cos(rel)
    tip = (cx + dx * 26, cy + dy * 26)
    tail = (cx - dx * 18, cy - dy * 18)
    px, py = -dy, dx
    pygame.draw.line(surf, (0, 0, 0), tail, tip, 8)
    pygame.draw.line(surf, (60, 255, 100), tail, tip, 4)
    for sgn in (-1, 1):
        hx = tip[0] - dx * 12 + px * 9 * sgn
        hy = tip[1] - dy * 12 + py * 9 * sgn
        pygame.draw.line(surf, (0, 0, 0), tip, (hx, hy), 7)
        pygame.draw.line(surf, (60, 255, 100), tip, (hx, hy), 4)
    draw_text(surf, small, f"{dist:4.1f} m", (cx, 96), (60, 255, 100), center=True)


def draw_hud(surf, simulation, fonts):
    small, mid, big = fonts
    d = simulation.data
    pos = simulation.robot.pos(d)
    R = simulation.robot.rot(d)

    panel(surf, (12, 12, 270, 112))
    draw_text(surf, mid, f"TIME  {fmt(simulation.timer_value())}", (24, 20))
    y = 52
    for text, col in simulation.left_panel():
        if text:
            draw_text(surf, small, text, (24, y), col or (255, 255, 255))
        y += 22
    for i, (text, col) in enumerate(simulation.extra_lines()):
        draw_text(surf, small, text, (24, 132 + 22 * i), col)
    simulation.draw_overlay(surf, fonts)

    panel(surf, (W - 202, 12, 190, 70))
    draw_text(surf, small, f"SPEED {simulation.fwd_speed * 3.6:5.1f} km/h", (W - 192, 18))
    draw_text(surf, small, "BOOST", (W - 192, 44))
    bx, by, bw, bh = W - 122, 48, 90, 12
    pygame.draw.rect(surf, (40, 40, 40), (bx, by, bw, bh))
    col = (255, 160, 40) if simulation.boost_active else (80, 200, 255)
    pygame.draw.rect(surf, col, (bx, by, int(bw * simulation.boost), bh))
    pygame.draw.rect(surf, (230, 230, 230), (bx, by, bw, bh), 1)
    if simulation.fwd_speed < -0.3:
        draw_text(surf, small, "R", (W - 40, 18), (255, 120, 120))

    if simulation.tele is not None:
        draw_text(surf, small, "● REC replay+log", (W - 192, 92), (255, 110, 110))

    draw_arrow(surf, simulation, small)

    mw, mh = 210, 150
    mx, my = W - mw - 12, H - mh - 12
    lo, hi = simulation.minimap_bounds()
    sc = min((mw - 20) / (hi[0] - lo[0]), (mh - 20) / (hi[1] - lo[1]))
    ctr = (lo + hi) / 2

    def to_map(x, yy):
        return (mx + mw / 2 + (x - ctr[0]) * sc, my + mh / 2 - (yy - ctr[1]) * sc)
    panel(surf, (mx, my, mw, mh), 120)
    simulation.draw_minimap_items(surf, to_map)
    dp = to_map(pos[0], pos[1])
    yaw = math.atan2(R[1, 0], R[0, 0])
    pygame.draw.circle(surf, (255, 255, 255), dp, 4)
    pygame.draw.line(surf, (255, 255, 255), dp, (dp[0] + math.cos(yaw) * 10, dp[1] - math.sin(yaw) * 10), 2)

    sl = simulation.status_lines()
    for i, (text, col) in enumerate(sl):
        draw_text(surf, small, text, (12, H - 28 - 24 * (len(sl) - i)), col)

    if simulation.state == "countdown":
        remain = COUNTDOWN - d.time
        draw_text(surf, big, str(max(1, math.ceil(remain))), (W // 2, H // 2 - 40), (255, 230, 80), center=True)
        draw_text(surf, mid, "Get ready...", (W // 2, H // 2 + 20), center=True)
    elif d.time < simulation.msg_until and simulation.state != "finished":
        draw_text(surf, big if simulation.msg == "GO!" else mid, simulation.msg, (W // 2, H // 2 - 60),
                  (255, 230, 80), center=True)

    if simulation.state == "finished":
        title, lines, record = simulation.finish_info()
        panel(surf, (W // 2 - 240, H // 2 - 130, 480, 300), 170)
        draw_text(surf, mid, title, (W // 2, H // 2 - 95), (255, 230, 80), center=True)
        draw_text(surf, mid, f"Time  {fmt(simulation.final_time)}", (W // 2, H // 2 - 50), center=True)
        if record:
            draw_text(surf, small, "NEW RECORD!", (W // 2, H // 2 - 18), (80, 255, 120), center=True)
        for i, t in enumerate(lines):
            draw_text(surf, small, t, (W // 2, H // 2 + 10 + 22 * i), center=True)
        if simulation.tele_path:
            draw_text(surf, small, "Telemetry CSV saved:", (W // 2, H // 2 + 78), (170, 220, 255), center=True)
            draw_text(surf, small, os.path.basename(simulation.tele_path), (W // 2, H // 2 + 100),
                      (170, 220, 255), center=True)
        if simulation.rec_path:
            draw_text(surf, small, "Replay saved - press V to watch", (W // 2, H // 2 + 124),
                      (130, 255, 160), center=True)
        draw_text(surf, small, "ENTER run again | O telemetry | ESC menu", (W // 2, H // 2 + 152),
                  (200, 200, 200), center=True)

    draw_text(surf, small, simulation.help_text, (12, H - 28), (210, 210, 210))


# ====================================================================== menu
def load_best():
    best = {"race": None, "lap": None, "delivery": None, "delivery_ai": None}
    try:
        with open(BEST_FILE) as f:
            best.update(json.load(f))
    except Exception:
        pass
    return best


def save_best(best):
    try:
        with open(BEST_FILE, "w") as f:
            json.dump(best, f)
    except Exception:
        pass


CARD_RACE = pygame.Rect(W // 2 - 330, 215, 660, 112)
CARD_VS = pygame.Rect(W // 2 - 330, 337, 660, 112)
CARD_SOLO = pygame.Rect(W // 2 - 330, 459, 660, 112)
FS_BUTTON = pygame.Rect(W - 214, 14, 200, 36)
TELE_BUTTON = pygame.Rect(14, 14, 340, 36)
REPLAY_BUTTON = pygame.Rect(14, 58, 340, 36)


def draw_menu(screen, fonts, best, mouse, fullscreen):
    small, mid, big = fonts
    for yy in range(H):
        t = yy / H
        pygame.draw.line(screen, (int(20 + 25 * t), int(28 + 30 * t), int(48 + 40 * t)), (0, yy), (W, yy))
    draw_text(screen, big, "ROBOT CAR", (W // 2, 100), (255, 200, 80), center=True)
    draw_text(screen, mid, "MuJoCo EV3-style robot", (W // 2, 165), (200, 210, 230), center=True)

    def card(r, key, title, desc, rec):
        hot = r.collidepoint(mouse)
        pygame.draw.rect(screen, (48, 64, 100) if hot else (30, 40, 62), r, border_radius=14)
        pygame.draw.rect(screen, (255, 200, 80) if hot else (90, 110, 160), r, 3 if hot else 2, border_radius=14)
        draw_text(screen, mid, f"[{key}]  {title}", (r.x + 24, r.y + 10), (255, 255, 255))
        draw_text(screen, small, desc[0], (r.x + 24, r.y + 48), (190, 200, 220))
        draw_text(screen, small, desc[1], (r.x + 24, r.y + 68), (190, 200, 220))
        draw_text(screen, small, rec, (r.x + 24, r.y + 88), (255, 220, 120))
    card(CARD_RACE, "1", "RACE MODE", ("3 laps, 8 checkpoints per lap, turbo boost.",
                                       "Beat your best time around the barrier track."),
         f"Best race {fmt(best['race'])}   Best lap {fmt(best['lap'])}")
    card(CARD_VS, "2", "DELIVERY vs AI", ("Grab blocks with the claw and drop them in the zone",
                                          "while a Manhattan-routing AI robot races you for them."),
         f"Best winning time {fmt(best.get('delivery_ai'))}")
    card(CARD_SOLO, "3", "DELIVERY SOLO", ("Same arena, no opponent: deliver all 6 blocks",
                                           "as fast as you can."),
         f"Best time {fmt(best['delivery'])}")

    hot = FS_BUTTON.collidepoint(mouse)
    pygame.draw.rect(screen, (48, 64, 100) if hot else (30, 40, 62), FS_BUTTON, border_radius=8)
    pygame.draw.rect(screen, (255, 200, 80) if hot else (90, 110, 160), FS_BUTTON, 2, border_radius=8)
    draw_text(screen, small, "WINDOWED [F]" if fullscreen else "FULLSCREEN [F]", FS_BUTTON.center, center=True)
    hot = TELE_BUTTON.collidepoint(mouse)
    pygame.draw.rect(screen, (48, 64, 100) if hot else (30, 40, 62), TELE_BUTTON, border_radius=8)
    pygame.draw.rect(screen, (255, 200, 80) if hot else (90, 110, 160), TELE_BUTTON, 2, border_radius=8)
    draw_text(screen, small, "OPEN TELEMETRY FOLDER [O]", TELE_BUTTON.center, center=True)
    hot = REPLAY_BUTTON.collidepoint(mouse)
    pygame.draw.rect(screen, (48, 64, 100) if hot else (30, 40, 62), REPLAY_BUTTON, border_radius=8)
    pygame.draw.rect(screen, (255, 200, 80) if hot else (90, 110, 160), REPLAY_BUTTON, 2, border_radius=8)
    draw_text(screen, small, "WATCH A REPLAY [R]", REPLAY_BUTTON.center, center=True)
    draw_text(screen, small, "Click a mode (or press 1 / 2 / 3)  |  F = fullscreen  |  ESC quits",
              (W // 2, H - 30), (170, 180, 200), center=True)


def picker_rects(n):
    return [pygame.Rect(W // 2 - 330, 150 + i * 56, 660, 48) for i in range(n)]


def draw_picker(screen, fonts, items, mouse):
    small, mid, big = fonts
    for yy in range(H):
        t = yy / H
        pygame.draw.line(screen, (int(20 + 25 * t), int(28 + 30 * t), int(48 + 40 * t)), (0, yy), (W, yy))
    draw_text(screen, mid, "REPLAYS", (W // 2, 80), (255, 200, 80), center=True)
    names = {"race": "Race", "delivery_vs_ai": "Delivery vs algorithm", "delivery_solo": "Delivery solo"}
    if not items:
        draw_text(screen, small, "No replays yet - run a scenario first (replays are saved automatically).",
                  (W // 2, 200), (190, 200, 220), center=True)
    for i, (r, it) in enumerate(zip(picker_rects(len(items)), items)):
        hot = r.collidepoint(mouse)
        pygame.draw.rect(screen, (48, 64, 100) if hot else (30, 40, 62), r, border_radius=10)
        pygame.draw.rect(screen, (255, 200, 80) if hot else (90, 110, 160), r, 2, border_radius=10)
        draw_text(screen, small, f"{i + 1}   {names.get(it['mode'], it['mode']):<22} {it['when']}   {fmt(it['dur'])}",
                  (r.x + 18, r.y + 14))
    draw_text(screen, small, "Click a replay or press its number  |  ESC back", (W // 2, H - 30),
              (170, 180, 200), center=True)


# ====================================================================== main
def set_display(fullscreen):
    flags = (pygame.SCALED | pygame.FULLSCREEN) if fullscreen else 0
    return pygame.display.set_mode((W, H), flags)


def make_simulation(kind, best):
    if kind == "race":
        return RaceSimulation(best)
    if kind == "vs":
        return DeliverySimulation(best, with_ai=True)
    return DeliverySimulation(best, with_ai=False)


def open_replay(path, best, simulation=None):
    """Load a replay file into a viewer (re-using `simulation` if given). Returns None on failure."""
    kinds = {"race": "race", "delivery_vs_ai": "vs", "delivery_solo": "solo"}
    made = False
    try:
        z = np.load(path, allow_pickle=False)
        if simulation is None:
            simulation = make_simulation(kinds[str(z["meta_mode"])], best)
            made = True
        rv = ReplayViewer(simulation, z)
        rv.name = os.path.splitext(os.path.basename(path))[0]
        return rv
    except Exception:
        if made and simulation is not None:
            simulation.close()
        return None


def main():
    pygame.init()
    pygame.display.set_caption("MuJoCo Robot Car")
    fullscreen = False
    screen = set_display(fullscreen)
    clock = pygame.time.Clock()
    names = "consolas,menlo,dejavusansmono,couriernew,monospace"
    fonts = (pygame.font.SysFont(names, 18, bold=True),
             pygame.font.SysFont(names, 28, bold=True),
             pygame.font.SysFont(names, 84, bold=True))

    best = load_best()
    simulation = None          # a live run
    replay = None        # a replay being watched
    picker = None        # the replay list screen (list of items) or None
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_F11, pygame.K_f):
                    fullscreen = not fullscreen
                    screen = set_display(fullscreen)
                elif replay is not None:
                    if e.key == pygame.K_ESCAPE:
                        replay.close()
                        replay = None
                    elif replay.on_key(e.key) == "export":
                        replay.export_mp4(screen, fonts)
                elif picker is not None:
                    if e.key == pygame.K_ESCAPE:
                        picker = None
                    elif pygame.K_1 <= e.key <= pygame.K_8 and e.key - pygame.K_1 < len(picker):
                        replay = open_replay(picker[e.key - pygame.K_1]["path"], best) or replay
                        if replay is not None:
                            picker = None
                elif simulation is None:
                    if e.key == pygame.K_ESCAPE:
                        running = False
                    elif e.key == pygame.K_1:
                        simulation = make_simulation("race", best)
                    elif e.key == pygame.K_2:
                        simulation = make_simulation("vs", best)
                    elif e.key == pygame.K_3:
                        simulation = make_simulation("solo", best)
                    elif e.key == pygame.K_o:
                        open_folder(TELEMETRY_DIR)
                    elif e.key == pygame.K_r:
                        picker = list_replays()
                else:
                    if e.key == pygame.K_ESCAPE:
                        simulation.close()
                        simulation = None
                    elif e.key == pygame.K_v and simulation.state == "finished" and simulation.rec_path:
                        rv = open_replay(simulation.rec_path, best, simulation)
                        if rv is not None:
                            replay, simulation = rv, None
                    else:
                        simulation.on_key(e.key)
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if replay is not None:
                    replay.on_click(e.pos)
                elif picker is not None:
                    for i, r in enumerate(picker_rects(len(picker))):
                        if r.collidepoint(e.pos):
                            replay = open_replay(picker[i]["path"], best)
                            if replay is not None:
                                picker = None
                            break
                elif simulation is None:
                    if CARD_RACE.collidepoint(e.pos):
                        simulation = make_simulation("race", best)
                    elif CARD_VS.collidepoint(e.pos):
                        simulation = make_simulation("vs", best)
                    elif CARD_SOLO.collidepoint(e.pos):
                        simulation = make_simulation("solo", best)
                    elif TELE_BUTTON.collidepoint(e.pos):
                        open_folder(TELEMETRY_DIR)
                    elif REPLAY_BUTTON.collidepoint(e.pos):
                        picker = list_replays()
                    elif FS_BUTTON.collidepoint(e.pos):
                        fullscreen = not fullscreen
                        screen = set_display(fullscreen)
            elif e.type == pygame.MOUSEMOTION and replay is not None and e.buttons[0]:
                replay.on_click(e.pos)

        dt = min(clock.tick(60) / 1000.0, 0.05)
        if replay is not None:
            pygame.mouse.set_visible(True)
            replay.update(dt)
            screen.blit(replay.render(), (0, 0))
            replay.draw_hud(screen, fonts)
        elif picker is not None:
            pygame.mouse.set_visible(True)
            draw_picker(screen, fonts, picker, pygame.mouse.get_pos())
        elif simulation is None:
            pygame.mouse.set_visible(True)
            draw_menu(screen, fonts, best, pygame.mouse.get_pos(), fullscreen)
        else:
            pygame.mouse.set_visible(False)
            simulation.step_frame(dt, pygame.key.get_pressed())
            screen.blit(simulation.render(), (0, 0))
            draw_hud(screen, simulation, fonts)
        pygame.display.flip()

    if replay is not None:
        replay.close()
    if simulation is not None:
        simulation.close()
    pygame.quit()


def export_cli():
    """python robot_car_simulation.py --export replays/<file>.npz [--camera N]"""
    args = sys.argv
    k = args.index("--export")
    path = args[k + 1] if len(args) > k + 1 else None
    if not path or not os.path.exists(path):
        print("Usage: python robot_car_simulation.py --export replays/<file>.npz [--camera N]")
        return
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    names = "consolas,menlo,dejavusansmono,couriernew,monospace"
    fonts = (pygame.font.SysFont(names, 18, bold=True),
             pygame.font.SysFont(names, 28, bold=True),
             pygame.font.SysFont(names, 84, bold=True))
    rv = open_replay(path, load_best())
    if rv is None:
        print("Could not open that replay (wrong version of the simulation?)")
        pygame.quit()
        return
    if "--camera" in args and len(args) > args.index("--camera") + 1:
        rv.cam_i = int(args[args.index("--camera") + 1]) % len(rv.names)
    out = rv.export_mp4(screen, fonts)
    print(f"Saved {out}" if out else rv.toast_text)
    rv.close()
    pygame.quit()


if __name__ == "__main__":
    if "--export" in sys.argv:
        export_cli()
    else:
        main()
