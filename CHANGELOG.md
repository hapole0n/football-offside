# Changelog

## 1.0.0 (2027-01-01)

- The pitch is found in the picture without clicks (`finder.py`), or from named points (`--points`).
- The offside line follows the perspective. The first version drew a vertical line at the middle of a box.
- The lead is given in centimetres with a 95 % error. Smaller leads are `close`, missing data are `cannot tell`.
- The rule is separate from the pictures: own half, ball, second last opponent, level is onside.
- Goalkeeper and referee are kept out of the two teams. When it is not certain who the last men are, the answer is `cannot tell`.
- Detectors behind one interface: colours for drawn pictures, a YOLO model in ONNX, a file with boxes. Ultralytics is optional.
- Simulated players, pictures and `offside study`, which measures the error on thousands of situations.
- Removed: DBSCAN groups of players, they did not take part in the decision.

## 0.1.0 (2026-06-14)

- First version, in `original/`: YOLO11n, two teams by k-means, line through the middle of the second last defender's box.
