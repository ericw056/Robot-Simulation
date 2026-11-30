# Robot Car Simulation

A physics-based simulation of an **EV3-style differential-drive robot**, built in Python with
[MuJoCo](https://mujoco.org/) (physics and rendering) and [pygame](https://pyga.me/) (window, input and HUD).

Drive the robot yourself, race it around a track, or use its arm and claw to deliver blocks while an
autonomous robot, controlled by a **Manhattan-routing planning algorithm**, competes against you.
Every run is recorded as telemetry (CSV) and as a replay you can watch back from any camera angle.

> **Add a screenshot or GIF here** (for example `docs/screenshot.png`) so visitors can see it at a glance.

## Features

- **Three scenarios**
  - **Race:** 3 laps of a barrier track with 8 checkpoints per lap, turbo boost, and saved best times.
  - **Delivery vs algorithm:** pick up blocks with the arm and claw and drop them in the target zone before the autonomous robot does.
  - **Delivery solo:** the same arena with no competitor.
- **Realistic robot:** two torque-limited drive motors, a free-rolling ball caster, and differential steering. Vehicle-style controls (braking before reversing, steering that flips in reverse, coasting).
- **Arm and claw:** a two-link arm positioned with inverse kinematics; a block within reach latches to the claw when it closes.
- **Autonomous robot:** picks blocks in a random order and drives only along the X or Y axis (Manhattan routes). Its current route is drawn on the floor and the minimap.
- **Block tracker:** a live record of every block's position and state (free, held by you, held by the algorithm, or delivered).
- **Telemetry:** a CSV log of positions, controls and events for every run.
- **Replays:** state-based recordings you can pause, scrub, speed up and view from several cameras, and **export as MP4 video**.
- **Menu with mouse support** and a fullscreen toggle.

## Requirements

- Python 3.9 or newer (3.12 works well)
- A desktop with OpenGL support (the simulation opens a window)

## Install

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
python -m venv venv
# Windows: venv\Scripts\activate      macOS / Linux: source venv/bin/activate
pip install -r requirements.txt
```

`pygame-ce` is a drop-in replacement for `pygame` that installs cleanly on newer Python versions.
Plain `pygame` also works if it installs on your system.

## Run

```bash
python robot_car_simulation.py
```

Click a scenario in the menu, or press `1` (race), `2` (delivery vs algorithm) or `3` (delivery solo).

On a headless Linux machine, use `MUJOCO_GL=egl python robot_car_simulation.py` (a display is still needed for the window).

## Controls

| Key | Action |
|---|---|
| `W` / `S` | Throttle / brake, then reverse |
| `A` / `D` | Steer left / right |
| `Left Shift` | Turbo boost (drains the boost bar) |
| `C` | Chase / first-person camera |
| `R` | Respawn |
| `Enter` | Restart the scenario |
| `F` / `F11` | Fullscreen |
| `B` | Show / hide the block tracker (delivery) |
| `O` | Open the telemetry folder |
| `V` | Watch the replay (on the finish screen) |
| `Esc` | Back to the menu (quits from the menu) |

In **Race**, the arrow keys also drive.

**Claw controls (delivery):**

| Key | Action |
|---|---|
| `Up` / `Down` (or `I` / `K`) | Claw up / down |
| `Left` / `Right` (or `J` / `L`) | Retract / extend claw |
| `Space` | Close the claw (grab) / open it (drop) |
| `1` / `2` | Carry pose / pick pose (claw to the floor) |

**Replay controls:** `Space` pause, `Left`/`Right` jump 5 s, `Up`/`Down` speed (0.25x-4x), `C` cycle camera,
`R` restart, `E` export as MP4, `O` open the videos folder, click or drag the timeline to seek, `Esc` back.

## How it works

### The simulation loop

Each frame (60 per second) the program:

1. reads the operator's keys,
2. lets the planner set the autonomous robot's wheel speeds,
3. steps the MuJoCo physics about 8 times (0.002 s each),
4. checks the rules (checkpoints, deliveries, timer),
5. renders the scene with MuJoCo and draws the HUD with pygame.

The world (track, arena, robots) is generated as MuJoCo XML from Python.

### The autonomous robot (planning algorithm)

This is a classical search-and-control algorithm, not a machine-learning model.

1. **Decide:** a state machine picks the next block from a shuffled list, using the live block tracker.
2. **Plan:** A* on a rectilinear lane grid finds a route made only of X and Y legs. The lanes pass exactly through the start and goal and just outside every obstacle. Each corner has a cost, so it prefers fewer turns.
3. **Drive:** turn in place to face each leg, drive straight, correct drift, and slow into the corner.

For a pickup it makes a straight run-up so the claw lands on the block, grabs, carries it to the zone along a second route, and drops it.
It re-selects if you take its target, retries missed grabs, backs up and re-plans when blocked, and sets itself upright if flipped.

### Code structure (object-oriented design)

| Class / function | Role |
|---|---|
| `BaseSimulation` | Shared simulation, driving, arm input, telemetry, recording, and the frame loop |
| `RaceSimulation`, `DeliverySimulation` | Scenario-specific rules; both inherit from `BaseSimulation` |
| `Robot` | One robot: pose, wheels, arm and claw. Used for both the operator and the autonomous robot |
| `ManhattanAI` | The planning state machine that controls the autonomous robot |
| `ReplayViewer` | Plays a recorded run back from any camera |
| `Telemetry`, `Recorder` | Write the CSV log and the replay file |
| `plan_rect`, `follow_step`, `arm_ik` | Plain helper functions: route search, steering step, arm maths |

`BaseSimulation.step_frame()` calls hook methods (`before_physics`, `after_frame`, ...) that each scenario fills in, so the main loop treats every scenario the same way.

## Telemetry

Every run writes a CSV file to `telemetry/`, from the start signal until the run finishes or is abandoned.
There is one row about every 0.1 s, plus a row for each event (checkpoint, lap, grab, drop, delivery, respawn, finish).

Columns include `time_s`, `event`, `mode`, `state`, `player_x/y/z`, `player_yaw_deg`, `player_speed_ms`,
`throttle`, `steer`, `boost`, and scenario-specific fields (laps and checkpoints for the race; claw state,
scores, the autonomous robot's position, stage and target, and every block's position and state for delivery).

Press `O` (or use the menu button) to open the folder. The CSV opens in Excel, Google Sheets or pandas.

## Replays

Every run is also saved to `replays/` as a compressed `.npz` file. A replay stores the **full simulation state every frame**
(robot poses, wheel angles, arm and claw, every block), not a video. Files are small, and the viewer can re-render the run from any
camera. A replay only plays back with the version of the code that recorded it.

### Exporting a replay as an MP4

Replays are stored as simulation state rather than video, so an MP4 is made by **re-rendering** the replay frame by frame
(30 fps, with the on-screen info) from the camera you choose. This needs the two video packages in `requirements.txt`
(`imageio` and `imageio-ffmpeg`, which bundles ffmpeg).

- **In the viewer:** open a replay (`V` on the finish screen, or `R` in the menu), press `C` until you have the camera you want, then press `E`.
  A progress bar shows while it renders (`Esc` cancels). The video is saved to `videos/`, and `O` opens that folder.
- **From the command line:**

  ```bash
  python robot_car_simulation.py --export replays/<file>.npz --camera 2
  ```

  Camera `0` is the chase view of you, then the chase view of the autonomous robot (only in runs that have one),
  then overhead, then first person. Use `--camera` with the matching number.

Why not record video while the simulation runs? State recordings are far smaller, don't slow the simulation down, and let you pick any
camera afterwards. Video is only produced when you ask for it.

## Configuration

Constants at the top of `robot_car_simulation.py` control the behaviour, for example:

- `AI_MAX_V`: the autonomous robot's top speed (lower = easier to beat)
- `LAPS`, `N_CUBES`: race length and number of blocks
- `TORQUE`, `BASE_SPEED`, `BOOST_SPEED`: how the robot accelerates and how fast it goes
- `TELEMETRY_PERIOD`: seconds between telemetry samples

## Troubleshooting

- **`pip install pygame` fails to build:** use `pygame-ce` instead (it is in `requirements.txt`).
- **OpenGL / GLFW errors:** run from a normal terminal on a machine with a display, or try `MUJOCO_GL=egl` / `MUJOCO_GL=osmesa` on Linux.
- **MP4 export says it needs imageio:** run `pip install imageio imageio-ffmpeg` (both are in `requirements.txt`).
- **Runs slowly:** lower `W, H` near the top of the file, or reduce `shadowsize` in the XML header.

## Ideas for future work

- Add an **LLM** strategist that chooses the next block while the route planner does the driving.
- Train a **vision-language-action (VLA)** policy from recordings of the scripted algorithm.

## License

Add a license of your choice (for example MIT) as a `LICENSE` file.
