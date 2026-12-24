# DigiMach StepWatch: live step tracking with warnings

A camera watches the worker's hand. The program follows the pick list step by step
(step 1, step 2 ... step 5) on the live feed. If something goes wrong during a step,
it shows a **red warning** on screen and beeps, at once.

```
camera frame -> find hand (MediaPipe) -> "hand went into Box 3" (PICK)
            -> compare with pick list of current product -> OK / WARNING
            -> screen + beep + log file (+ MQTT to Configurator, optional)
```

## 1. Install (Windows, once)

1. Install **Python 3.11** from python.org (tick "Add Python to PATH").
2. Open a terminal in this folder and run:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python download_model.py
```

`download_model.py` downloads the hand model (about 7.5 MB) into `models/`.

## 2. Try it in 1 minute, without a camera (mouse = hand)

```
python run.py --mouse --blank
```

- Hold the **left mouse button** = your hand is there. Release = no hand.
- Hold the button inside **Box 1** for a moment and move out: that is one pick.
- Follow Product A: Box 1, Box 3, Box 3, hold 2 s in the Assembly area, Box 3, Box 3, Box 5.
- Now go to a wrong box: you get the red warning.

## 3. Use the real camera

**Step A: mark the boxes**

```
python zone_tool.py
```

1. Press **C** to freeze the camera picture.
2. Drag a rectangle around each box with the mouse. Answer in the terminal:
   id (`BOX_1`), label (`Box 1 Housing`), type (`box`).
3. Drag one rectangle over the table area where parts are joined: id `ASSEMBLY`, type `area`.
4. Press **S** to save, then **Q**. It writes `config/zones.json`.

**Optional: stickers, so boxes can move.** Run `python zone_tool.py --make-markers`, print the PNGs
from `markers/` (about 4-5 cm wide), stick one on each box facing the camera. When you draw a
rectangle that has a sticker inside, the zone is linked to it and follows the box when a worker moves it.
If a sticker is not seen for 3 s, the screen warns "Box ... not visible".

**Step B: write the pick list**: edit `config/pick_lists.json`:

```json
{ "model": "Product A", "steps": [
    { "type": "pick",     "zone": "BOX_1", "count": 1 },
    { "type": "pick",     "zone": "BOX_3", "count": 2 },
    { "type": "assemble", "zone": "ASSEMBLY" },
    { "type": "pick",     "zone": "BOX_3", "count": 2 },
    { "type": "pick",     "zone": "BOX_5", "count": 1 } ] }
```

- `count` = how many separate reaches into the box.
- The same box may appear in more than one step.
- Steps with the same `"group": "g1"` (next to each other) may be done **in any order** (see Product B).

**Step C: run**

```
python run.py
```

| Key | Action |
|---|---|
| SPACE | start / end cycle (a cycle also starts by itself on the first pick) |
| M | next product (model) |
| R | restart the cycle |
| E | take new empty pictures (object check; areas must be empty) |
| Z | show / hide zones |
| Q | quit |

The cycle ends by itself 1.5 s after the last step is done.

## 3b. Your own task with the object check (example: pen and paper)

The camera follows the hand. With the **object check** it also looks whether the object is really
**gone** (taken) or **back** (put back). Ready example in `config_pen_paper/`:

| Step | What the worker does | Checked |
|---|---|---|
| 1 | Take pen | hand went to Pen area **and** pen is now gone |
| 2 | Take paper | hand went to Paper area **and** paper is now gone |
| 3 | Put paper together | hand stays 2 s in the Work area |
| 4 | Remove paper (put back) | hand went to Paper area **and** paper is back |
| 5 | Remove pen (put back) | hand went to Pen area **and** pen is back |

**Try it with the mouse first:**

```
python run.py --config config_pen_paper --mouse --blank
```

Yellow squares are fake objects. Keys **1** = pen, **2** = paper put them there / take them away.
Hold the mouse button in the Pen area, press **1** (pen taken), move out, and so on.
If you reach into the Pen area but do not press 1, you get: *"Take pen: object still there - not taken"*.

**With the real camera:**

1. `python zone_tool.py --config config_pen_paper`, press C, draw the areas. For Pen and Paper answer
   **y** to *"Check if the object is there / not there?"*.
2. Take the pen and paper **away**, then press **E**: this saves the **empty pictures**
   (in `config_pen_paper/empty_pictures/`). Press S to save, Q to quit.
3. Put the pen and paper back in their places.
4. `python run.py --config config_pen_paper`

Each area shows **HAS OBJECT** or **EMPTY** live, with a % (how much of the area looks different
from the empty picture). While a hand is near the area the reading pauses: the check is done
right after the hand leaves.

**Writing your own steps** in `pick_lists.json`:

```json
{ "type": "pick", "zone": "PEN", "count": 1, "label": "Take pen", "expect": "taken" }
```

- `label`: your own words, shown on screen and in warnings.
- `expect`: `"taken"` (object must be gone after the reach) or `"placed"` (must be there after).
  Leave it out to check only the hand.

**Tuning** (per zone in `zones.json`, `"presence": {...}`):
`min_changed` = how much of the area must look different to count as "has object" (0.06 = 6%);
`pixel_diff` = how different a pixel must be (30). If the light changed, press **E** again with the
areas empty. Works best with steady light and objects that look different from the table.

## 4. What the warnings mean

| Warning | When | Shown |
|---|---|---|
| Wrong box | Hand went into a box that is not needed now | At once |
| Extra pick | More reaches than the count | At once |
| Wrong order | Box of a later step taken too early | At once |
| Count short | Moved to the next box before taking enough | When the worker moves on |
| Step missed | A step was skipped (also checked at cycle end) | When noticed / at end |
| Not taken | Hand reached in, but the object is still there | Right after the hand leaves |
| Not put back | Hand reached in, but the object is not there | Right after the hand leaves |
| Corrected | A short step was completed later | Amber note |

Cycle result: **OK**, **NG**, or **NG_FIXED** (a mistake that was corrected in the same cycle).

## 5. Settings (`config/settings.json`)

| Setting | Meaning | Start with |
|---|---|---|
| `camera_index` | Which camera (0 = first) | 0 |
| `min_dwell_ms` | Hand must stay this long inside a box to count | 200 |
| `exit_frames` | Frames outside before a pick ends (stops one reach counting twice) | 4 |
| `zone_padding_px` | Makes boxes slightly bigger | 10 |
| `track_point` | `palm` (steadier) or `index_tip` | palm |
| `auto_start_on_first_pick` | First pick starts the cycle | true |
| `lock_focus`, `lock_exposure`, `exposure` | Stop the camera changing by itself (use with LED light) | false |
| `mqtt.enabled` | Send events and results to the MQTT broker | false |

**Tuning:** a single reach counted twice → raise `exit_frames`. A pass over a box counted as a pick →
raise `min_dwell_ms`. Real picks missed → lower `min_dwell_ms` or raise `zone_padding_px`.

## 6. Output

- `logs/events_YYYYMMDD.csv`: every pick, assembly and warning.
- `logs/cycles_YYYYMMDD.csv`: one row per cycle: product, result, time, errors.
- MQTT (if enabled), versioned JSON:
  - `<device_id>/vision/v1/events`: every PICK / ASSEMBLE
  - `<device_id>/vision/v1/alerts`: every warning
  - `<device_id>/activity`: cycle result (for the Configurator)

## 7. Testing with recorded video

```
python run.py --record test1.mp4      # record while operators work
python run.py --video test1.mp4       # replay the same video through the logic
```

Use the recordings to tune settings and to count accuracy (the PoC's 300-500 cycles).

## 7b. Live labels: mark bins and objects while the video runs

```
python live_label.py                          # laptop camera
python live_label.py --source 1               # USB camera
python live_label.py --source rtsp://...      # IP camera
python live_label.py --source line1.mp4       # recorded video
```

- **Drag a box** = new bin. **Click on an object** = new object (Shift + click: also inside a bin).
- A name box opens: type the name, then ENTER (ESC = cancel).
- **Click a label** to select it, then drag it to move it, or drag a corner of a bin to fit it.
  **N** rename, **D** delete, **C** counts to 0, **SPACE** pause, **Q** quit.
- Every pick, taken and put back is counted on screen at once, printed in the terminal and saved
  in `logs/live_<date>.csv`. No pick list is needed.
- Labels are saved in `config_live/zones.json` (or the folder given with `--config`).

**Bins in a fixed order: all on the screen, with the three buttons at the bottom:**

1. **LABEL BINS**: click on the parts in each bin: the app finds the pile and puts a box around it
   (if it can not find the parts, the box is placed at the click). Type the name. Drag a corner to fit a box.
2. **SET ORDER**: click the bins in the order the worker must pick. The same bin again = one more.
   BACKSPACE removes the last one.
3. **START CHECK**: the worker works. A hand that stays **1 second** in a bin = picked (a ring around
   the hand fills up during that second). A wrong bin, count or order gives a red warning and stops;
   the worker puts the part back and presses SPACE: the check goes on at the same step.

**Two hands:** both hands are followed. Two hands in the same bin at the same time = one pick.
Two hands in two bins at the same time are checked in step order, so the right order is no mistake.
The **HANDS** button (or key H) switches to **HANDS: 1**: only the worker's hand (the biggest, nearest
to the camera) is followed, and other people's hands do not count.

Labels and order are kept for next time (`zones.json` and `pick_lists.json` in the folder).

## 8. Unit tests

```
pytest -q
```

30 tests: step rules (wrong box, extra, short, order, missed, any-order groups, late correction),
pick detection (one reach = one pick, passing over is not a pick, dropouts, two hands, assembly
dwell), sticker following, the object check (present / empty, hand pauses the reading), and full
runs of both example tasks: correct, object not taken, object not put back.

## Files

| File | What it does |
|---|---|
| `stepwatch/verifier.py` | The step rules (pure logic; later ported to the Go Activity Engine) |
| `stepwatch/pick_detector.py` | Hand position to PICK / ASSEMBLE events |
| `stepwatch/zones.py` | Boxes and areas, stickers (ArUco) |
| `stepwatch/presence.py` | Object there / not there (compares with the empty picture) |
| `stepwatch/hand_tracker.py` | MediaPipe hand tracking, mouse mode, hand ids |
| `stepwatch/app.py` | Live window, step list, warnings |
| `stepwatch/outputs.py` | CSV logs, MQTT, beep |
| `zone_tool.py` | Mark boxes on the camera picture |
| `live_label.py` | Mark and rename bins and objects on the live picture, count picks at once |

## Limits (PoC)

- A hand in a box proves the hand went in, not that a part was taken. Rule for workers: one part per reach.
- The product is chosen with the **M** key. In the real system it comes from the PLC.
- Test with the real gloves, both hands and leaning over the boxes early.
