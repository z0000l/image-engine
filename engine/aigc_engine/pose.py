"""The body keypoints of a figure (`body_outline`): RTMPose-l (body7, 384x288, SimCC) as an ONNX file, run by OpenCV.

The model looks at one figure in a box. The box comes from the caller (what the segmenter finds as the person), so no
person detector is needed.
"""

import cv2
import numpy as np

from .body_outline import LEAST

WIDTH, HEIGHT = 288, 384
PADDING = 1.25          # the box is widened by this before the figure is cut out
CLOSER, RIM = 0.8, 0.1  # `Pose.closer`: the box of the joints with such a rim, when what is cut is at most this much of the first
ENOUGH = 6              # it holds the joints found, of which there must be so many
SPLIT = 2.0             # SimCC bins for each input pixel
MEAN = np.array((123.675, 116.28, 103.53), np.float32)
STD = np.array((58.395, 57.12, 57.375), np.float32)


def person_box(person):
    """The box (x1, y1, x2, y2) of the largest blob of `person` (bool array), or None when it is empty: a speck found
    far from the figure does not widen it."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(person.astype(np.uint8))
    if count < 2:
        return None
    x, y, w, h, _ = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
    return float(x), float(y), float(x + w), float(y + h)


def cut(box):
    """How the model's input is cut from the picture for `box`: (centre, size) of the cut, x and y, the box widened by
    `PADDING` and then to the input's shape."""
    x1, y1, x2, y2 = box
    centre = np.array(((x1 + x2) / 2, (y1 + y2) / 2), np.float32)
    w, h = max(1.0, (x2 - x1) * PADDING), max(1.0, (y2 - y1) * PADDING)
    if w > h * WIDTH / HEIGHT:
        h = w * HEIGHT / WIDTH
    else:
        w = h * WIDTH / HEIGHT
    return centre, np.array((w, h), np.float32)


def decode(simcc_x, simcc_y, centre, size):
    """(points (17, 2) x, y in the picture, scores (17,)) from the model's two outputs for one figure."""
    simcc_x, simcc_y = np.asarray(simcc_x).reshape(-1, WIDTH * 2), np.asarray(simcc_y).reshape(-1, HEIGHT * 2)
    spots = np.stack((simcc_x.argmax(1), simcc_y.argmax(1)), 1).astype(np.float32) / SPLIT
    scores = (simcc_x.max(1) + simcc_y.max(1)) / 2
    return spots / np.array((WIDTH, HEIGHT), np.float32) * size + centre - size / 2, scores.astype(np.float32)


class Pose:
    def __init__(self, path):
        self.net = cv2.dnn.readNetFromONNX(str(path))

    def closer(self, image, box):
        """`keypoints`, looked for again round the joints found first when those take little of `box`: a figure whose wings or
        weapon fill it is small in it, and its joints are misread."""
        points, scores = self.keypoints(image, box)
        on = scores >= LEAST
        if on.sum() < ENOUGH:
            return points, scores
        (x1, y1), (x2, y2) = points[on].min(0), points[on].max(0)
        rim = RIM * max(x2 - x1, y2 - y1)
        near = max(box[0], x1 - rim), max(box[1], y1 - rim), min(box[2], x2 + rim), min(box[3], y2 + rim)
        if cut(near)[1][1] > CLOSER * cut(box)[1][1]:
            return points, scores
        again = self.keypoints(image, near)
        return again if again[1].mean() > scores.mean() else (points, scores)

    def keypoints(self, image, box):
        """(points, scores) of the figure in `box` of `image` (PIL)."""
        centre, size = cut(box)
        scale = np.array((WIDTH, HEIGHT), np.float32) / size
        warp = np.array(((scale[0], 0, WIDTH / 2 - centre[0] * scale[0]),
                         (0, scale[1], HEIGHT / 2 - centre[1] * scale[1])), np.float32)
        # The model was exported for pictures as OpenCV reads them: blue first.
        pixels = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        crop = cv2.warpAffine(pixels, warp, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
        self.net.setInput(((crop.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None])
        names = self.net.getUnconnectedOutLayersNames()
        outputs = dict(zip(names, self.net.forward(names)))
        wide = [out for out in outputs.values() if out.shape[-1] == WIDTH * 2]
        high = [out for out in outputs.values() if out.shape[-1] == HEIGHT * 2]
        if len(wide) != 1 or len(high) != 1:
            raise ValueError("Not an RTMPose 384x288 SimCC model.")
        return decode(wide[0], high[0], centre, size)
