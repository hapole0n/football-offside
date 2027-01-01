English | [Polski](README.pl.md)

# football-offside

![A simulated attack: the offside line moves with the defence and turns red when the attacker passes it, next to it the pitch from above](docs/assets/banner.webp)

[![CI](https://github.com/hapole0n/football-offside/actions/workflows/ci.yml/badge.svg)](https://github.com/hapole0n/football-offside/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-000080)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-008080)

The program takes one picture of a football match, finds the pitch in it, draws the offside line in perspective and says how many centimetres the attacker is ahead. It also says how large the error of that number is. When the lead is smaller than the error, the answer is `close`.

Everything here is simulated or drawn, this version was never tried on a photo of a real match. In 10 000 simulated situations the points of the pitch (1.5 px off), the boxes of the players (2 px off), the teams and the attacker were given. Half of the measured leads are within 12 cm of the truth, 95 % are within 40 cm. A clear decision was wrong in 17 situations (0.17 %), and 24 % were left open. The first version from June 2026 was wrong in 33 % of the same situations. When the program has to find everything in drawn pictures by itself, it leaves 86 % of them open.

![Two attacks, one onside and one offside, with the measured lead, its error band and the true lead](docs/assets/attack.webp)

Every frame of this film is drawn, then judged from its pixels by the code behind `offside check`. In the chart the coloured bars are the measured lead with its error, the black points are the truth. Teams, players and stadium are invented. There are no pictures of real matches here.

## How exact one picture is

![Error of the lead by the angle of the camera and by the size of the players](docs/assets/error.png)

| Camera, boxes 2 px off, 1920 x 1080 | Median error | 95 % are below |
|---|---:|---:|
| level with the offside line | 9 cm | 30 cm |
| 20 degrees to the side | 13 to 14 cm | 39 to 42 cm |
| 50 degrees to the side | 24 cm | 75 to 78 cm |

With perfect boxes and a level camera the 95 % error is still 28 cm. A box shows where a person ends in the picture. It does not show whether that edge is a boot, a shoulder or an arm, and arms do not count.

The program predicts its own error for every picture. The promised 95 % band contained the truth in 93.8 % of the 10 000 situations, so it is slightly too narrow. It is least reliable for a camera level with the line, where it held the truth in about 90 to 92 %.

![The same moment from different seats on the stand, the error grows with the angle](docs/assets/seats.webp)

This is one moment, 40 cm offside, seen from different seats. The boxes in this film come from the simulation, not from a detector.

## Then and now

![Right, open and wrong decisions of the first version and of this one](docs/assets/decisions.png)

Both versions got the same boxes, the right teams and the right attacker. The first one compared the middles of the boxes in pixels, so its line was vertical in the picture. That is only correct for a camera exactly level with the line, and here the camera stands up to 35 degrees to the side. The limits of the first version are in pixels, so its boxes were scaled to a picture 1280 px wide.

## How it works

```mermaid
flowchart LR
    A[picture] --> B[white lines]
    B --> C[homography and its covariance]
    P[clicked points] -.-> C
    A --> D[boxes of players and ball]
    D --> E[teams by shirt colour]
    C --> F[positions in metres with errors]
    D --> F
    E --> G[Law 11]
    F --> G
    G --> H[offside, close, onside, cannot tell]
```

![The search for the pitch step by step: grass, white lines, trials, the fitted pitch](docs/assets/find_lines.webp)

**The pitch.** The finder takes two flat and two steep white lines and tries them as every pair of real pitch lines. A trial gives four crossings and so a homography. Trials that need an impossible camera are dropped, the others are compared with the white pixels, and the best one is fitted to all of them. On 600 drawn pictures it found the pitch in 569, refused 29 and was more than 50 cm off in 2, which were left open. The offside line was 2.5 cm off (median), and 95 % were below 14.0 cm.

**The error.** The fit gives eight numbers and their covariance. The camera shifts the attacker and the defender almost equally, so the error of the lead is calculated for the difference and not for each of them alone. The edges of the boxes and the unknown part of the body are added to this. The part of the body was fitted on 4005 simulated players with a different seed.

**The rule.** [rule.py](src/offside/rule.py) knows nothing about pictures. It gets leads with errors and checks the own half, the ball and the second last opponent, who may also be the goalkeeper. If two defenders stand almost level, the lead has to be large enough over both. A missing ball gives `cannot tell` only when the ball would decide.

**The players.** A detector is anything that returns boxes. The one that is included looks for things on the grass that are not grass, and it is made for drawn pictures. For photos there is an adapter for YOLO models in ONNX and one for Ultralytics.

From pixels alone, with that simple detector, 600 drawn pictures with a referee, which show 30 to 50 m of the pitch, gave 87 right decisions, no wrong one and 513 open ones. With so few clear decisions the true share of wrong ones can still be up to 3.4 % (one-sided limit, Clopper-Pearson, 95 %; the two-sided interval ends at 4.2 %). In 84 of the 87 the printed lead was within its own error of the truth. In 263 of the open ones somebody closer to the goal line is hidden or belongs to no team, for example the referee. In 170 nobody was found at the ball, so the attacking team was not known, and in 31 it was not certain who the goalkeeper is. Earlier runs on other pictures gave wrong decisions. Their causes are corrected (table below) and the measurement was repeated on new pictures.

## What went wrong and what I changed

| Where | Mistake | Now |
|---|---|---|
| June 2026 | vertical line through the middle of a box | line in perspective, foremost point on the ground |
| June 2026 | limits of 25 and 55 pixels, whatever the zoom | centimetres and an error for each picture |
| June 2026 | the attacking team was the team of the most advanced player, with a goalkeeper in the picture usually his | team of the player at the ball, or `--team` |
| June 2026 | no ball found, and still a high risk of offside | `cannot tell` |
| June 2026 | goalkeeper and referee were forced into one of two teams | a third colour belongs to no team, each person in it can be the goalkeeper or a referee |
| this version | two players in one box had a mixed shirt colour, were taken for a referee and gave a clear onside | players who hide each other block the decision, `tests/test_picture.py` |
| this version | three players in one box: only the front one was considered, although the one at the back was closer to the goal | the box counts as far as its last player can reach |
| this version | a goalkeeper taken for a field player was counted twice, once in the picture and once outside it | the decision is made once for every possible goalkeeper, in the picture or outside it, and is clear only when all agree |
| this version | a referee was counted as the goalkeeper, or a goalkeeper in front of the net was not found, and the wrong answer was still clear | the same check, otherwise `cannot tell`, `tests/test_last_men.py` |
| this version | white shorts on a painted line were removed with the paint, so the last defender disappeared and nothing was said | the gap between shirt and socks is filled, any other coloured piece from half a metre up counts as a hidden player, unless the edge of the picture cuts it |
| this version | when it was not certain who the goalkeeper is, the line went through the wrong defender, although the decision was right | the line for a goalkeeper near his goal, and a note next to the decision, `tests/test_last_men_2.py` |
| this version | a homography has no scale, the drawing code expected metres, so painted lines were taken for players | the scale is set before drawing |

## Run it

```bash
git clone https://github.com/hapole0n/football-offside
cd football-offside
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
offside simulate --out runs/sim --count 1 --seed 11
offside check runs/sim/scene_00.png --out runs/sim/checked.png
pytest
```

The answer for this picture, where the attacker is truly 111 cm behind:

```text
onside: two opponents are closer to the goal line or level
104 cm behind the second last opponent, error 34 cm (95 %)
```

When the lines are not found, name at least four points, not all on one line. `offside points` prints the names.

```bash
offside check runs/sim/scene_00.png --points corner-far=814,218 box-front-far=567,264 box-front-near=955,502 area-front-near=1142,382
```

With a YOLO11 model that you exported to ONNX: `pip install -e ".[onnx]"`, then `--model yolo11n.onnx`. `--attack left` is for the goal on the left, `--boxes file.json` takes your own boxes, and the goalkeeper and the referee can be named in it (`"team": "keeper"` or `"referee"`).

`offside study` repeats every number on this page and writes [results.json](results.json). It takes about 20 minutes on two shared cores. [notebooks/offside.ipynb](notebooks/offside.ipynb) goes through one situation with pictures.

## Structure

```text
src/offside/  pitch, camera, calibration, finder (lines), detect, teams, measure (errors), rule, check, study, command line
              figure, scene, draw: simulated players, situations and pictures
original/     the first version, June 2026, unchanged
tests/        rule, geometry, covariance, whole way from pixels, numbers of this page
tools/        films.py, match.py and make_assets.py draw the pictures
```

## Limits

- Tested only on simulated and drawn pictures. It was not measured on photos of real matches, and a real detector and real shirts will be worse. The ONNX adapter was tested with a small artificial model, not with YOLO.
- The picture has to show the moment of the pass. The program does not look for it.
- When it is not certain who the goalkeeper is, the decision is given only if every possibility leads to the same one. The line and the lead are then those for a goalkeeper near his goal. `--unseen` says how many opponents closer to the goal line than the attacker are outside the picture or were not found. Without it the program assumes that at most one is missing, the goalkeeper.
- A player cut by the edge of the picture can be missed, and the program does not say so. When a defender behind the attacker was not found, an offside is still right, but its lead can be too large.
- It judges the position only. It does not know whether the player takes part in play or whether the ball comes from a goal kick, a throw-in or a corner, where there is no offside offence.
- No lens distortion. The pitch is assumed to be 105 x 68 m.
- The ball is taken as lying on the ground.
- The camera has to stand on the long side of the pitch, and the lines have to be white on green.

Ideas for later: splitting players who hide each other, a second camera, pose estimation for the foremost part of the body.

## About

A small project of my own. The first version is from 14 June 2026: YOLO11n for players and ball, k-means for the teams, a line at the second last defender. Everything outside `original/` was written in December 2026 and January 2027. The four test pictures of the first version were frames of television broadcasts, so they are not here.

The files in `original/` were put into git in December 2026, each commit carries the date of its files. Everything else carries the day on which it was written.

The code is under the MIT licence. Ultralytics and its models are under AGPL-3.0, so they are not included and not needed. If you install the `yolo` extra or use their model, their licence applies to that part. Fonts in `tools/style/fonts` are under the SIL Open Font License.

Films in full quality are in the [release](https://github.com/hapole0n/football-offside/releases/tag/v1.0.0).

Oleh Kropyva, mail@kropyva.com
