"""Only what changed, in editing a picture: an edit model redraws the whole picture, a little differently everywhere.
Only where the edit really changed the picture is taken from it; everywhere else keeps the original's own pixels."""

from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageOps

from .matte import refine, taken, within

# Compared at 1/8 size, so a texture redrawn a little differently or a shift of a pixel is not a change.
SCALE = 8
# Mean difference of 0-255 channels, at 1/8 size, from which a place counts as changed.
THRESHOLD = 18.0
# A region always taken from the edit (the person, for body sliders) is grown by this share of the picture's width, so
# a fuller outline still falls inside it.
GROW = 0.06
# Above this share of the picture changed, the edit was meant for the whole of it (light, style): it is kept whole.
WHOLE = 0.6
# How smoothly the edit's shift may change across the picture, as a share of its width (`align`).
ALIGN_SMOOTH = 0.04
# The flow tells how far a place moved only where the original has structure there (a gradient of at least ALIGN_TEXTURE
# levels per pixel, blurred) and where moving it by the flow gives the original back (within ALIGN_FIT levels); flat
# colour moves nowhere whatever the flow says, and a flow beside what the edit redrew is made up (`align`).
ALIGN_TEXTURE, ALIGN_FIT = 2.0, 14.0
# `settled`: the move of a whole drawing is read at SETTLE_SIDE pixels on the long side, from at least SETTLE_SURE of the
# picture, and taken when it zooms and shifts by no more than SETTLE_MOST.
SETTLE_SIDE, SETTLE_SURE, SETTLE_MOST = 1024, 0.01, 0.06
# Where less than this share of the places within the smoothing reach can be read, the shift fades to none.
ALIGN_SURE = 0.02
# A person's scale (`_rigid`) is taken only when it leaves at most this share of the miss a shift alone leaves.
ALIGN_SCALE_GAIN = 0.75
# A person with fewer readable places than this share of the picture around them is not moved (`align`).
ALIGN_RING = 0.0005
# Where the edit is taken but drew the same shapes, the original's fine detail goes back in (the edit model draws at
# about a megapixel and softer): fully up to this largest channel difference of the two, blurred, none from DETAIL_TO.
# A fine look (`FINE_FROM`, `FINE_TO`) catches thin marks (a chain, a wrinkle, a stroke) that the edit removed.
DETAIL_FROM, DETAIL_TO = 4.0, 20.0
FINE_FROM, FINE_TO = 10.0, 25.0
# Where it is taken but changed the colour only a little (skin a little redder), the original's colour goes back too:
# fully up to this mean channel difference at a large blur, none from COLOUR_TO (a change that was asked for).
COLOUR_FROM, COLOUR_TO = 5.0, 16.0
# An edit of one region (a person) is drawn by itself, in a box around it grown by this share of its longer side
# (`crop_box`), when that box is at most CROP_MOST of the picture: the model draws about a megapixel whatever it is
# given, so the region gets more of them.
CROP_PAD, CROP_MOST = 0.25, 0.7
# A face (with its glasses) is taken from the edit whole when at least this share of it changed (a smile, make-up), and
# is otherwise left as the original whole: a face half of each, drawn a few pixels apart, shows twice (two pairs of
# glasses).
FACE_CHANGED = 0.03
# A face is judged and kept only where the edit still shows it as that face (`faces_shown`). Where something new lies over
# it (a cap's brim, the bangs drawn under it), the edit is taken: there the segmentation finds no face in the edit, in
# pieces wider than COVER_THIN of the width (two masks of one face also differ by a sliver along its outline), and with
# each such piece every solid change joined to it (the brim's shadow, counted as face). The rest of the face stays
# COVER_MARGIN of the width away from it, beyond the feather of a face kept whole, so none of the original's forehead
# lies over the brim.
COVER_THIN, COVER_MARGIN = 0.004, 0.012
# A hand held to a face (`hands_apart`) is the original's only where the edit shows a hand as well, and only when at least
# this share of the two hands together is common to both (a hand that moved is the edit's whole).
HAND_SAME = 0.6
# The blend between the original's face or hand and the edit's drawing is this many pixels (sigma) wide at the edit's size: a seam
# lies on an outline and is not a soft band.
SEAM_BLUR = 1.0
# A person the edit changed less than this share of, and smaller than MAIN_PERSON of the largest, is not one it was
# asked to change (passers-by behind): left out.
PERSON_CHANGED, MAIN_PERSON = 0.005, 0.25
# A region taken as it is, not grown (`_edged`), is feathered beyond its outline over this share of the picture's
# mean side, the root of its area (5 px of a megapixel, wide or tall): there both pictures show the background.
EDGE = 0.005
# A character on a flat colour has this share of its border ring (this share of the shorter side wide) within
# FLAT_BORDER of one colour (the ground).
FLAT_RING, FLAT_SHARE, FLAT_BORDER = 0.02, 0.98, 6.0
# The edit's ground is moved to the original's only when it differs by less than this (0-255): a ground drawn a little
# lighter or tinted. A ground changed by this much or more was asked for (a background of another colour).
GROUND_SHIFT = 24.0
# What the edit left out of the figure on a flat ground is what lies further than this share of the picture's width from
# the figure as the edit drew it: a prop drawn a few pixels off is still there, a tail of hair it cut off is not.
ERASED = 0.01
# The people of a picture on flat ground are redrawn as a whole (a new outfit) when the edit changed at least this share
# of the region they lie in: all of the region is then taken from the edit, hair included.
REBUILT = 0.3
# Where the people are redrawn as a whole, everything but the props is taken from the edit (what the old figure left
# beside the new one is then gone). A prop is a large part of the old figure lying further than PROP_BAND of the
# picture's width from the people (segmentation outlines are loose, and what the old figure carried lies near them),
# at least PROP_LEAST of the picture's area (a strand of hair or a ribbon is not one). The original keeps its own
# pixels over a prop and PROP_GROW of the width beyond its outline (its antialiased rim), feathered over PROP_FEATHER.
# A part the edit took out (a wing it did not draw again) is no prop: it is one only while the edit shows it again,
# that is, differs from the original (at a blur of PROP_BLUR, by more than PROP_DIFF levels) over at most PROP_GONE of it.
PROP_BAND, PROP_LEAST, PROP_GROW, PROP_FEATHER = 0.02, 0.002, 0.004, 0.001
PROP_BLUR, PROP_DIFF, PROP_GONE = 2.0, 40.0, 0.35
# A piece of a prop that the old figure left in view beside it (a case's corner showing beside a leg), cut off from the
# rest of the prop by the figure and, within PROP_BAND, too narrow to count, is a prop as well: when it lies further than
# PROP_NEAR of the width from the people, is at least PROP_FRAGMENT of the picture, and is of the prop's colour (within
# PROP_ALIKE levels of its median).
PROP_FLAT_EDGE = 0.7
PROP_NEAR, PROP_FRAGMENT, PROP_ALIKE, PROP_TRIM, PROP_SLIVER, PROP_SPAN = 0.008, 0.001, 30.0, 0.05, 0.004, 0.04
# A prop reaches right up to the new figure's outline (the edit's own matte): where the edit's figure is wider than the old
# one's was (a long coat over a case), the old prop pixels beside it are kept too, not just those PROP_BAND away. Where the
# new figure lies in front of a prop, the edit wins: within PROP_FRONT of the width around its outline wherever the edit
# differs from the original by more than PROP_DIFF levels (blurred at PROP_BLUR), never the original's prop pixels. The
# patch is rounded over PROP_FRONT_CLOSE of the width and ones smaller than PROP_FRONT_LEAST of the picture are no patch.
PROP_FRONT, PROP_FRONT_CLOSE, PROP_FRONT_LEAST = 0.005, 0.004, 0.000005
PROP_EDGE, PROP_OFF, PROP_ALIKE_NEAR = 0.002, 0.0035, 24.0
# A colour is the old figure's (`kept_props`) when at least PROP_COMMON of what the edit took away of it has it, in bins of
# PROP_BIN levels.
PROP_STRIP, PROP_LINE = 0.006, 24.0
PROP_COMMON, PROP_BIN = 0.004, 16
# What the edit draws of a prop beyond where the original has it (the original's ground, not the old figure's place, not
# the new figure), within PROP_TRIM of the width of the props, is ground when it is a piece wider than PROP_SLIVER of
# the width (a rim a few pixels wide is an outline drawn a little off, not a prop drawn beyond), and below a prop's lowest
# edge when that is straight (at least PROP_FLAT_EDGE of its columns end within 3 pixels of its lowest row: a case's
# bottom, not a wing or a gun) as far as PROP_SPAN of the width beside it, of any width, wherever the old figure stood: a corner drawn lower or
# wider than the original's lay as a dark sliver below it.
# The edit draws a prop a few pixels off the original's. A piece of a prop the original keeps (a case's corner beside a
# leg: smaller than PROP_PIECE of the picture) is continued by the edit's prop where the old figure covered it: that
# prop is moved to meet the piece's edges, by the shift read from the piece itself (up to PROP_SHIFT of the width, found
# at least PROP_SURE alike by tiles of PROP_TILE), reaching PROP_CONTINUE of the width beyond it, fading out. The figure
# the edit drew is not moved, and nothing is moved unless the edges are read that surely.
PROP_PIECE, PROP_SHIFT, PROP_SURE, PROP_TILE, PROP_CONTINUE = 0.012, 0.012, 0.85, 0.05, 0.04
# The edit draws a prop a little differently in colour. Where the edit's prop meets the original's, the edit is moved
# towards the original's colour by what the two differ by along the join (at a blur of PROP_MATCH of the width), fading
# out over PROP_REACH of the width away from it: the join shows no step. A place within PROP_FLAT of the ground's
# colour is ground.
PROP_MATCH, PROP_REACH, PROP_FLAT, PROP_MOST = 0.012, 0.03, 10.0, 16.0
# The edit's ground is not one flat colour: a piece of it that the figure encloses (between a wing and the body) keeps
# the tint the edit gave it, and the old figure leaves a faint ghost on it. Such ground is set to the original's colour:
# fully within GROUND_FROM of the edit's ground colour (largest channel, slightly blurred), not at all from GROUND_TO.
# A piece that does not reach the border is ground where the original was ground over at least GROUND_HOLE of it, or
# where it is at least GROUND_AREA of the picture and a plain shade of the ground within GROUND_FROM of its colour (the
# edit drew ground where the old clothes were: a lighter or darker shade of the ground colour, its channels off that
# by no more than GROUND_NEUTRAL (`_tint`), flat within GROUND_SPREAD); a smaller piece is a detail (a button, an eye's
# highlight), a tinted one a garment (a scarf). The ground is whatever flat colour the picture is drawn on, a grey or
# a key colour.
GROUND_FROM, GROUND_TO, GROUND_HOLE, GROUND_AREA = 18.0, 32.0, 0.5, 0.0005
GROUND_NEUTRAL, GROUND_SPREAD = 4.0, 6.5

# A picture whose outfit was drawn again keeps the original wherever the edit did not really change it
# (`original_back`): the edit model redraws all of the figure softer, a little off in colour and a few pixels aside, so
# hair, a headdress, an ear, a ribbon, a hand or the legs it left as they were would otherwise show the redraw. A place
# is changed where the original lies outside what the edit shows within SAME_SHIFT of the width around it by more than
# SAME_TOL levels (colours a little blurred), or the other way round: an outline drawn a few pixels off is no change,
# a garment, a recoloured ribbon or a new accessory is. Where the old clothes were (hair over them apart) it is
# SAME_WORN levels, as the new garment is drawn over that place, often in a colour close to the old one's, and where
# the edit has plain ground, the original may not differ from it by more than SAME_GHOST in a place wider than
# SAME_BLOB of the width, nor show any mark at all there beyond SAME_NEAR of the width from the edit's figure. Marks
# thinner than SAME_THIN pixels (a strand drawn another way) are no change, and gaps between changes closer than
# SAME_FILL of the width are filled. Around a change the edit is kept SAME_MARGIN of the width further, where the two
# pictures cannot be mixed cleanly. What is left between the changes is the original's only where a disc of SAME_ROOM
# of the width fits (or within SAME_JOIN of such a place): smaller pieces are patches of the old garment that the new
# one happens to match in colour. The edge is smoothed (SAME_SMOOTH) and feathered (SAME_FEATHER pixels). A face that
# shows any change at all (at least SAME_FACE of it) is a change whole: faces are taken each whole or not at all.
# The two are joined only where they agree within SAME_THIN pixels: what differs by more than SAME_TOL beyond that (an
# outline the edit drew a few pixels aside) and reaches the edit that is kept is the edit's as well, up to where the
# two outlines meet; joined to the original's own outline before that, it would show a step.
SAME_SHIFT, SAME_TOL, SAME_WORN, SAME_GHOST, SAME_THIN, SAME_FILL = 0.0032, 24.0, 12.0, 5.0, 2, 0.01
SAME_MARGIN, SAME_FEATHER, SAME_FACE, SAME_ROOM, SAME_JOIN = 0.004, 2.0, 0.002, 0.06, 0.008
SAME_SMOOTH, SAME_BLOB, SAME_NEAR = 0.005, 0.01, 0.0025

# Something of the original's scene in front of a person (a railing across her skirt) stays in front when the edit draws
# her again (`front_pieces`): the edit's figure may cover it, as if she stood before it. A candidate is a piece of what
# the edit shows as the person where the original does not (opened by FRONT_OPEN of the width, an outline drawn a
# little off is none), at least FRONT_LEAST of the picture, a band at most FRONT_THICK of the figure's height thick and
# at least FRONT_LONG times as long as thick, with the original's person on both of its sides across it (looked for up
# to FRONT_LOOK times its thickness away) along at least FRONT_BOTH of it. A gap between the legs has those sides too:
# only what the original names as in front of the person (`worker.qwen_occluders`) is kept.
FRONT_OPEN, FRONT_LEAST, FRONT_THICK, FRONT_LONG, FRONT_LOOK, FRONT_BOTH = 0.002, 0.0004, 0.12, 2.0, 1.5, 0.5
# The original goes back over such a piece grown by FRONT_GROW of the width (its own antialiased edge), feathered by
# FRONT_FEATHER pixels.
FRONT_GROW, FRONT_FEATHER = 0.002, 1.0


@dataclass
class PasteBack:
    image: Image.Image  # what the picture becomes
    mask: Image.Image  # L: 255 where the edit was taken
    changed: float  # share of the picture taken from the edit, 0..1
    whole: bool  # the edit was kept whole


def fit(original, size):
    """The original as the edit model saw it: scaled to cover `size` and cut around the middle (`_encode_latent`)."""
    image = original.convert("RGB")
    return image if image.size == size else ImageOps.fit(image, size, Image.LANCZOS)


def full_crop(original, size):
    """The part of `original`, at its own resolution, that the edit model saw as a picture of `size` (`fit`)."""
    return original.convert("RGB").crop(seen_box(original.size, size))


def pasted_over(original, size):
    """The picture an edit of `size` is pasted onto (`paste_back`), at the size the paste comes out: the part of
    `original` the edit model saw at the original's own resolution when that is wider than the edit (`full_crop`),
    otherwise the original as the model saw it, at the edit's size (`fit`). The one place that decides it, so what
    works on the pasted picture afterwards (`original_back`) gets the original at the same size: a drawing a pixel or
    two larger than the original (1568 x 2448 of 1567 x 2446) is pasted at the drawing's size."""
    full = full_crop(original, size)
    return full if full.width > size[0] else fit(original, size)


def seen_box(full, size):
    """The box of a picture of size `full` that an edit model saw as a picture of `size` (`full_crop`)."""
    width, height = full
    aspect = size[0] / size[1]
    if width / height > aspect:
        w, h = max(1, round(height * aspect)), height
    else:
        w, h = width, max(1, round(width / aspect))
    left, top = (width - w) // 2, (height - h) // 2
    return left, top, left + w, top + h


def _rigid(flow, ring, xx, yy):
    """The shift and even scale about its middle that best moves the places in `ring` (bool) as `flow` says, as a flow
    field over the whole picture; least squares, then again without the worst fifth."""
    ys, xs = np.nonzero(ring)
    u, v = flow[ys, xs, 0], flow[ys, xs, 1]
    cx, cy = xs.mean(), ys.mean()
    keep = np.ones(len(xs), bool)
    for _ in range(2):
        dx, dy = xs[keep] - cx, ys[keep] - cy
        # u = k dx + tx, v = k dy + ty: one scale k, one shift.
        a = np.concatenate([np.stack([dx, np.ones_like(dx), np.zeros_like(dx)], 1),
                            np.stack([dy, np.zeros_like(dy), np.ones_like(dy)], 1)])
        k, tx, ty = np.linalg.lstsq(a, np.concatenate([u[keep], v[keep]]), rcond=None)[0]
        miss = np.hypot(k * (xs - cx) + tx - u, k * (ys - cy) + ty - v)
        keep = miss <= np.quantile(miss, 0.8)
    # A scale is only read where it says more than a shift alone does: a ring that touches other structure than the
    # background (a wing, a weapon the edit moved) has flow in it that no scale explains, and a scale fitted to it zooms
    # the figure off the original's (a Qwen drawing is zoomed by a fraction of a percent, not by two). The shift alone
    # is then the median of what is read, and the drawing keeps its own scale.
    shift = np.array([np.median(u), np.median(v)])
    alone = np.median(np.hypot(u - shift[0], v - shift[1]))
    scaled = np.median(np.hypot(k * (xs - cx) + tx - u, k * (ys - cy) + ty - v))
    if scaled > ALIGN_SCALE_GAIN * alone:
        k, tx, ty = 0.0, shift[0], shift[1]
    return np.stack([k * (xx - cx) + tx, k * (yy - cy) + ty], axis=-1).astype(np.float32)


def align(original, edited, people=None):
    """`edited` moved into `original`'s place (both the same size): a model that redraws the whole picture (Qwen) draws
    it a little shifted and zoomed, and not evenly (each photo of a collage its own way). Pasted back as drawn, its
    background around the people lies beside the original's, doubled, and the old outline shows. How far each place
    moved is read from the background (optical flow, the `people` (L) left out, as their clothes and shape changed) and
    smoothed; each person is moved whole, by the shift and scale of the background around them, so as not to bend."""
    original_rgb, edited_rgb = np.asarray(original.convert("RGB")), np.asarray(edited.convert("RGB"))
    o = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)
    e = cv2.cvtColor(edited_rgb, cv2.COLOR_RGB2GRAY)
    height, width = o.shape
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(o, e, None)
    xx, yy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    # Where the flow can be read: structure in the original, and the edit moved by the flow showing the same.
    soft = cv2.GaussianBlur(o.astype(np.float32), (0, 0), 1.5)
    structure = np.hypot(cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)) / 8 >= ALIGN_TEXTURE
    trial = cv2.remap(edited_rgb, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sure = structure & (np.abs(cv2.GaussianBlur(original_rgb.astype(np.float32), (0, 0), 1.5)
                               - cv2.GaussianBlur(trial.astype(np.float32), (0, 0), 1.5)).max(-1) < ALIGN_FIT)
    weight = sure.astype(np.float32)
    on = None
    if people is not None:
        on = np.asarray(people.convert("L").resize((width, height), Image.BILINEAR)) > 127
        near = max(3, round(0.02 * width)) | 1
        around = cv2.dilate(on.astype(np.uint8), np.ones((near, near), np.uint8)) > 0
        weight[around] = 0
    sigma = max(4.0, ALIGN_SMOOTH * width)
    field = _blur(flow * weight[..., None], sigma) / np.maximum(_blur(weight, sigma), ALIGN_SURE)[..., None]
    if on is not None:
        far = max(9, round(0.08 * width)) | 1
        count, labels, stats, _ = cv2.connectedComponentsWithStats(around.astype(np.uint8), connectivity=8)
        flat = flat_ground(original)
        for i in range(1, count):
            if stats[i, cv2.CC_STAT_AREA] < 0.001 * width * height:
                continue
            own = labels == i
            ring = (cv2.dilate(own.astype(np.uint8), np.ones((far, far), np.uint8)) > 0) & ~around & sure
            # A character on a flat colour has no background to read a local shift from but what stands beside her (a case):
            # where the figure the edit drew reaches past the old one (a boot wider than the old shoe), the smoothed flow of
            # that scrap of structure is made up and bends it. So all that lies within FAR of her moves as she does.
            reach = far if flat else near
            share = _blur(cv2.dilate(own.astype(np.uint8), np.ones((reach, reach), np.uint8)).astype(np.float32),
                          reach / 2)[..., None]
            if ring.sum() < ALIGN_RING * width * height:
                # Nothing around the person to read the shift from (a character on flat colour): as drawn.
                field = field * (1 - share)
                continue
            field = field * (1 - share) + _rigid(flow, ring, xx, yy) * share
    moved = cv2.remap(np.asarray(edited.convert("RGB")), xx + field[..., 0], yy + field[..., 1], cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(moved)


def settled(original, edited):
    """`edited` moved into `original`'s place as one piece (both the same size): an edit model draws the whole picture a
    little zoomed and shifted (the MOSS edit LoRA by about 2%), so what it kept (a head, a prop) no longer lies on the
    original's. One shift and one even scale for the whole drawing, read where the original has structure and the
    drawing still shows the same (`align`'s test), least squares without the worst fifth, twice over; nothing bends.
    The edge the move uncovers repeats the drawing's border. `edited` as it was when too little can be read (under
    SETTLE_SURE of the picture) or the move read is not a small one."""
    width, height = original.size
    small = min(1.0, SETTLE_SIDE / max(width, height))
    size = (max(16, round(width * small)), max(16, round(height * small)))
    o_rgb = np.asarray(original.convert("RGB").resize(size, Image.LANCZOS))
    e_rgb = np.asarray(edited.convert("RGB").resize(size, Image.LANCZOS))
    o = cv2.cvtColor(o_rgb, cv2.COLOR_RGB2GRAY)
    xx, yy = np.meshgrid(np.arange(size[0], dtype=np.float32), np.arange(size[1], dtype=np.float32))
    soft = cv2.GaussianBlur(o.astype(np.float32), (0, 0), 1.5)
    structure = np.hypot(cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)) / 8 >= ALIGN_TEXTURE
    o_soft = cv2.GaussianBlur(o_rgb.astype(np.float32), (0, 0), 1.5)
    flow_of = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    # moved(x) = edited(scale * x + shift), in the small picture's pixels
    scale, shift = 1.0, np.zeros(2)
    for _ in range(3):
        matrix = np.float32([[scale, 0, shift[0]], [0, scale, shift[1]]])
        moved = cv2.warpAffine(e_rgb, matrix, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)
        flow = flow_of.calc(o, cv2.cvtColor(moved, cv2.COLOR_RGB2GRAY), None)
        trial = cv2.remap(moved, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        sure = structure & (np.abs(o_soft - cv2.GaussianBlur(trial.astype(np.float32), (0, 0), 1.5)).max(-1) < ALIGN_FIT)
        ys, xs = np.nonzero(sure)
        if len(xs) < SETTLE_SURE * size[0] * size[1]:
            return edited
        u, v = flow[ys, xs, 0], flow[ys, xs, 1]
        keep = np.ones(len(xs), bool)
        for _ in range(2):
            # u = k x + tx, v = k y + ty: one scale, one shift
            a = np.concatenate([np.stack([xs[keep], np.ones(keep.sum()), np.zeros(keep.sum())], 1),
                                np.stack([ys[keep], np.zeros(keep.sum()), np.ones(keep.sum())], 1)])
            k, tx, ty = np.linalg.lstsq(a, np.concatenate([u[keep], v[keep]]), rcond=None)[0]
            miss = np.hypot(k * xs + tx - u, k * ys + ty - v)
            keep = miss <= np.quantile(miss, 0.8)
        # moved2(x) = moved(x + k x + t) = edited(scale * ((1 + k) x + t) + shift)
        shift = scale * np.array([tx, ty]) + shift
        scale = scale * (1 + k)
    if abs(scale - 1) > SETTLE_MOST or np.abs(shift).max() > SETTLE_MOST * max(size):
        return edited
    if abs(scale - 1) < 1e-4 and np.abs(shift).max() < 0.1:
        return edited
    matrix = np.float32([[scale, 0, shift[0] / small], [0, scale, shift[1] / small]])
    full = cv2.warpAffine(np.asarray(edited.convert("RGB")), matrix, (width, height),
                          flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(full)


def change_mask(original, edited):
    small = (max(1, edited.width // SCALE), max(1, edited.height // SCALE))

    def low(image):
        return np.asarray(image.resize(small, Image.BOX).filter(ImageFilter.GaussianBlur(1)), dtype=np.float32)

    diff = np.abs(low(original) - low(edited)).mean(axis=2)
    mask = Image.fromarray(((diff > THRESHOLD) * 255).astype(np.uint8))
    mask = mask.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))  # drop specks
    mask = mask.filter(ImageFilter.MaxFilter(5))  # grow around what changed
    return mask.resize(edited.size, Image.BILINEAR).filter(ImageFilter.GaussianBlur(10))


def grown(region, size, by=GROW):
    """`region` (L) at `size`, grown by `by` of the width and feathered like the change mask."""
    small = (max(1, size[0] // SCALE), max(1, size[1] // SCALE))
    reach = max(1, round(size[0] * by / SCALE))
    mask = region.convert("L").resize(small, Image.BILINEAR).point(lambda v: 255 if v >= 128 else 0)
    mask = mask.filter(ImageFilter.MaxFilter(2 * reach + 1))
    return mask.resize(size, Image.BILINEAR).filter(ImageFilter.GaussianBlur(10))


def _soft(region, size):
    """`region` (L) at `size`, feathered like the change mask."""
    return region.convert("L").resize(size, Image.BILINEAR).filter(ImageFilter.GaussianBlur(10))


def _level(a):
    """`a` (H, W float, 0 to 1) as L."""
    return Image.fromarray(np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8))


def _reach(size):
    """How far (pixels) a region taken as it is is feathered beyond its outline in a picture of `size` (`EDGE`)."""
    return max(2.0, EDGE * (size[0] * size[1]) ** 0.5)


def _edged(region, original, edited, redrawn=False):
    """`region` (L: people as they were and as the edit drew them) as what is taken of `edited` over `original` (both
    the same size): whole up to their outline in either picture and feathered beyond it only (`matte.taken`), not
    across it (`_soft`). `redrawn`: nothing of the original stays inside it."""
    on = np.asarray(region.convert("L").resize(edited.size, Image.BILINEAR)) > 127
    return taken(on, np.asarray(original.convert("RGB")), np.asarray(edited.convert("RGB")), _reach(edited.size),
                 redrawn)


def _alike(a, b):
    """Whether two regions (L) are the same one, as one object or as two of the same content."""
    return a is b or (a.size == b.size and a.mode == b.mode and a.tobytes() == b.tobytes())


def _beside(region, size, reach):
    """`region` (L) at `size` and what lies within `reach` pixels of it, 255 or 0: no feather."""
    on = (np.asarray(region.convert("L").resize(size, Image.BILINEAR)) > 127).astype(np.uint8)
    side = 2 * ceil(reach) + 1
    return Image.fromarray(cv2.dilate(on, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))) * 255)


def _parts(region, size):
    """The connected parts of `region` (L) at `size`, each a bool array, specks left out."""
    on = np.asarray(region.convert("L").resize(size, Image.BILINEAR)) > 127
    count, labels, stats, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8), connectivity=8)
    return [labels == i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= max(16, 0.0005 * on.size)]


def changed_parts(region, original, edited, least=PERSON_CHANGED, main=MAIN_PERSON):
    """The parts of `region` (L) to take from `edited`, as L at `edited`'s size: those it changed at least `least` of
    (`change_mask`), and the large ones (at least `main` of the largest), changed or not (a plain dress over a dark
    flowered shirt changes little at a coarse look); None when there are none."""
    changed = np.asarray(change_mask(original, edited)) > 127
    parts = _parts(region, edited.size)
    largest = max((part.sum() for part in parts), default=0)
    out = np.zeros(changed.shape, bool)
    for part in parts:
        if part.sum() >= main * largest or changed[part].mean() >= least:
            out |= part
    return Image.fromarray((out * 255).astype(np.uint8)) if out.any() else None


def heads(faces, original, edited, least=FACE_CHANGED, hands=None):
    """`faces` (L) split at `edited`'s size into those to take from `edited` whole and those to leave as `original`
    (fitted to it) whole (two L, feathered), by the share of each that changed at a coarse look (`change_mask`). Each
    is judged on itself alone: `edited` within it, `original` around it, so nothing changed beside it (a new collar
    under the chin, a cap's brim over the forehead) reaches in, grown and feathered. A part that is `hands` (L, from
    `hands_apart`) is feathered along its own outline only: grown, the original's old clothes around it would show."""
    size = edited.size
    was = np.asarray(original.convert("RGB"))
    now = np.asarray(edited.convert("RGB"))
    take, leave = np.zeros(was.shape[:2], bool), np.zeros(was.shape[:2], bool)
    hand_take, hand_leave = np.zeros(was.shape[:2], bool), np.zeros(was.shape[:2], bool)
    hand = np.zeros(was.shape[:2], bool) if hands is None else \
        np.asarray(hands.convert("L").resize(size, Image.BILINEAR)) > 127
    for part in _parts(faces, size):
        on = np.asarray(change_mask(original, Image.fromarray(np.where(part[..., None], now, was)))) > 127
        # Judged on its inside, away from its own outline, which the edit may draw a few pixels aside.
        ys, xs = np.nonzero(part)
        reach = min(4 * SCALE, (min(np.ptp(ys), np.ptp(xs)) + 1) // 4) * 2 + 1
        inside = cv2.erode(part.astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0
        is_hand = hand[part].mean() > 0.5
        if on[inside if inside.any() else part].mean() >= least:
            (hand_take if is_hand else take).__ior__(part)
        else:
            (hand_leave if is_hand else leave).__ior__(part)

    def soft(a):
        # Grown a pixel first, so the blend (a pixel or two) lies outside the face, not across the glasses' rims.
        image = Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))
        return image.filter(ImageFilter.GaussianBlur(SEAM_BLUR))

    def tight(a):
        return Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(SEAM_BLUR))

    return (ImageChops.lighter(soft(take), tight(hand_take)), ImageChops.lighter(soft(leave), tight(hand_leave)))


def _blur(a, sigma):
    """`a` (H, W[, C] float32) blurred, each channel."""
    return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def _ramp(d, start, end):
    return np.clip((end - d) / (end - start), 0.0, 1.0)


def restore(original, result, mask, scale):
    """`result` (taken from the edit where `mask` says) with the original's fine detail and colour put back where the
    edit kept the original's shapes and colours: the edit model works at about a megapixel (`scale` times smaller than
    the original) and redraws a little softer and a little off in colour everywhere it is taken."""
    o = np.asarray(original.convert("RGB"), np.float32)
    r = np.asarray(result.convert("RGB"), np.float32)
    m = np.asarray(mask.convert("L"), np.float32)[..., None] / 255
    if not m.any():
        return result
    width = o.shape[1]
    # Detail: what the original has above the edit's own resolution, where both have the same shapes.
    fine = max(1.0, 0.7 * scale)
    high = (o - _blur(o, fine)) - (r - _blur(r, fine))
    shape = max(2.0, 2 * scale)
    # Colour as well as brightness: a red dress over blue jeans of the same brightness must not get the jeans' seams.
    d = np.abs(_blur(o, shape) - _blur(r, shape)).max(axis=2)
    f = np.abs(_blur(o, max(0.75, fine / 2)) - _blur(r, max(0.75, fine / 2))).max(axis=2)
    gate = np.minimum(_ramp(d, DETAIL_FROM, DETAIL_TO), _ramp(f, FINE_FROM, FINE_TO)).astype(np.float32)
    side = 2 * ceil(shape) + 1
    same_shape = _blur(cv2.erode(gate, np.ones((side, side), np.uint8)), shape)[..., None]
    # Colour: the original's at a large blur, where the edit's is only a little off.
    wide = max(4.0, width / 100)
    delta = _blur(o, wide) - _blur(r, wide)
    same_colour = _ramp(np.abs(delta).mean(axis=2), COLOUR_FROM, COLOUR_TO)[..., None]
    out = r + m * (same_shape * high + same_colour * same_shape * delta)
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))


def crop_box(region, size, pad=CROP_PAD, most=CROP_MOST):
    """The box (left, top, right, bottom) of a picture of `size` that an edit of `region` (L, any size of the same
    shape) is drawn in by itself: the region's bounds grown by `pad` of their longer side for context, within the
    picture. None when the region is empty or the box would take more than `most` of the picture: drawing it alone
    then gains too little resolution to be worth a seam."""
    on = region.convert("L").resize(size, Image.BILINEAR).point(lambda v: 255 if v > 127 else 0).getbbox()
    if on is None:
        return None
    left, top, right, bottom = on
    grow = pad * max(right - left, bottom - top)
    box = (max(0, round(left - grow)), max(0, round(top - grow)), min(size[0], round(right + grow)),
           min(size[1], round(bottom + grow)))
    if (box[2] - box[0]) * (box[3] - box[1]) > most * size[0] * size[1]:
        return None
    return box


def flat_ground(image):
    """Whether `image` is a character on a flat colour: nearly all of its border ring is one colour."""
    a = np.asarray(image.convert("RGB"), np.float32)
    n = max(2, round(FLAT_RING * min(a.shape[:2])))
    ring = np.concatenate([a[:n].reshape(-1, 3), a[-n:].reshape(-1, 3), a[n:-n, :n].reshape(-1, 3),
                           a[n:-n, -n:].reshape(-1, 3)])
    return bool((np.abs(ring - np.median(ring, axis=0)).max(-1) <= FLAT_BORDER).mean() >= FLAT_SHARE)


def ground_matched(original, edited):
    """`edited` with the flat colour it is drawn on shifted to `original`'s (`_same_ground`): the edit model draws the
    ground a little lighter or darker, and where its drawing is taken that shows as a patch in the original's ground.
    `edited` as it was when `original` is not on a flat ground or the ground was changed by GROUND_SHIFT or more."""
    if not flat_ground(original):
        return edited
    shift = _flat_colour(np.asarray(original.convert("RGB"))) - _flat_colour(np.asarray(edited.convert("RGB")))
    if np.abs(shift).max() >= GROUND_SHIFT:
        return edited
    return Image.fromarray(_same_ground(np.asarray(original.convert("RGB")), np.asarray(edited.convert("RGB"))))


def erased_parts(original, edited, near=ERASED):
    """What `edited` took out of the figure on the flat ground of `original` (both RGB, the same size), as L: the parts of
    the original's figure (not the ground connected to the border, holes filled) lying further than `near` of the
    picture's width from the figure the edit drew (a tail of hair cut short, a ribbon that is gone). A prop is in
    the edit as well, a few pixels off at most, and is not one of them."""
    old = _figure(np.asarray(original.convert("RGB")))
    new = _figure(np.asarray(edited.convert("RGB")))
    reach = max(1, round(near * original.width))
    around = cv2.dilate(new.astype(np.uint8), _disc(reach)) > 0
    return Image.fromarray((old & ~around).astype(np.uint8) * 255)


def redrawn_whole(people, original, edited, least=REBUILT):
    """Whether the edit drew `people` (L, the region of them as they were and as drawn) again as a whole: on a flat
    ground, at least `least` of the region differs by a coarse look (`change_mask`), as a whole new outfit does. Then
    nothing of the original is kept in it (`paste_back`'s `rebuilt`)."""
    if not flat_ground(original):
        return False
    on = np.asarray(people.convert("L").resize(edited.size, Image.BILINEAR)) > 127
    if not on.any():
        return False
    return bool((np.asarray(change_mask(original, edited)) > 127)[on].mean() >= least)


def matched_to_props(original, edited, props, front=None):
    """`edited` (RGB) with its colour near the props (L: where the original stays) moved to the original's: the props'
    own pixels are the original's, and the edit's prop beside them is a little lighter, darker or tinted, which shows as
    a step along the join (`PROP_MATCH`). Only what the edit draws as figure is moved, and the correction fades out
    with the distance from the props. `front` (H x W float, 0..1): where the figure lies in front of a prop (`in_front`):
    neither read from nor moved there, it is not the prop drawn a little differently."""
    o = np.asarray(original.convert("RGB"), np.float32)
    e = np.asarray(edited.convert("RGB"), np.float32)
    kept = np.asarray(props.convert("L").resize(edited.size, Image.BILINEAR)) > 127
    if not kept.any():
        return edited
    width = edited.width
    sigma = max(2.0, PROP_MATCH * width)
    ground = _flat_colour(e)
    figure_o = np.abs(_blur(o, 1.0) - ground).max(-1) > PROP_FLAT
    figure_e = np.abs(_blur(e, 1.0) - ground).max(-1) > PROP_FLAT
    inside = kept.astype(np.uint8)
    band = (inside > 0) & (cv2.erode(inside, _disc(max(2, round(2 * sigma)))) == 0) & figure_o & figure_e
    if front is not None:
        band &= cv2.dilate((front > 0.5).astype(np.uint8), _disc(2)) == 0
    if not band.any():
        return edited
    weight = _blur(band.astype(np.float32), sigma)
    delta = _blur((o - e) * band[..., None], sigma) / np.maximum(weight, 1e-3)[..., None]
    # only where the join is near enough to say what the difference is, and never by much
    delta = np.clip(delta, -PROP_MOST, PROP_MOST) * np.clip(weight / 0.25, 0, 1)[..., None]
    away = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)
    fade = np.clip(1 - away / max(1.0, PROP_REACH * width), 0, 1) * np.clip((np.abs(e - ground).max(-1) - 6) / 10, 0, 1)
    if front is not None:
        fade = fade * (1 - _blur(cv2.dilate((front > 0.5).astype(np.uint8), _disc(2)).astype(np.float32), 2.0))
    return Image.fromarray(np.clip(e + delta * fade[..., None] + 0.5, 0, 255).astype(np.uint8))


def _tint(offset, ground):
    """How far `offset` (... x 3, from the flat colour `ground`) is from a lighter or darker shade of that colour: the
    spread of its channels once the shade is taken off. On a grey, how far its channels differ; on a key colour, a
    shadow on it is no tint and a pale garment is."""
    g = np.asarray(ground, np.float32)
    shade = (offset @ g) / max(float(g @ g), 1.0)
    # what is the same in every channel takes nothing from the spread: only the shade's part that is not is taken off,
    # which on a grey is none
    rest = offset - shade[..., None] * (g - g.mean())
    return rest.max(-1) - rest.min(-1)


def _plain_pieces(offset, labels, count, size, ground):
    """Which of the `count` labelled pieces (`size` px each) are ground drawn a little off: at least GROUND_AREA of the
    picture, their offset from the ground colour `ground` (`offset`, H x W x 3) a shade of it within GROUND_NEUTRAL
    (`_tint`: a lighter or darker ground, not a tint: a lilac scarf is not ground), at most GROUND_FROM, and as flat as
    GROUND_SPREAD."""
    flat = labels.ravel()
    each = np.maximum(size, 1)
    mean = np.stack([np.bincount(flat, weights=offset[..., c].ravel(), minlength=count) / each for c in range(3)], axis=1)
    level = offset.mean(-1).ravel()
    spread = np.sqrt(np.maximum(np.bincount(flat, weights=level * level, minlength=count) / each
                                - (np.bincount(flat, weights=level, minlength=count) / each) ** 2, 0))
    return ((size >= GROUND_AREA * labels.size) & (np.abs(mean).max(-1) <= GROUND_FROM)
            & (_tint(mean, ground) <= GROUND_NEUTRAL) & (spread <= GROUND_SPREAD))


def ground_flattened(original, edited):
    """`edited` (RGB, the original's size) with its ground set to the original's flat colour: the ground that touches the
    border, the pieces the figure encloses where the original was ground too, and the plain ones the edit drew where
    the old clothes were (`_plain_pieces`). What the edit's ground differs from the original's by, a tint or a faint
    ghost of the old figure, is then not figure to a cut-out that takes what is near the ground colour for ground.
    Only what is within GROUND_FROM of the edit's ground colour is moved (fully), none of what is beyond GROUND_TO, and
    only what is a plain shade of it (`_tint`): a pale tinted garment that hangs against the ground is left as it is."""
    e = np.asarray(edited.convert("RGB"), np.float32)
    o = np.asarray(original.convert("RGB"), np.float32)
    ground_e, ground_o = _flat_colour(e), _flat_colour(o)
    blurred = _blur(e, 1.0)
    diff = np.abs(blurred - ground_e).max(-1)
    near = (diff <= GROUND_TO).astype(np.uint8)
    count, labels = cv2.connectedComponents(near, connectivity=4)
    if count < 2:
        return edited
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    was = (np.abs(_blur(o, 1.0) - ground_o).max(-1) <= PROP_FLAT).ravel()
    size = np.bincount(labels.ravel(), minlength=count)
    on_ground = np.bincount(labels.ravel(), weights=was, minlength=count)
    ground = on_ground >= GROUND_HOLE * np.maximum(size, 1)
    ground |= _plain_pieces(blurred - ground_e, labels, count, size, ground_e)
    ground[border] = True
    ground[0] = False
    offset = blurred - ground_e
    plain = _ramp(_tint(offset, ground_e), GROUND_NEUTRAL, 3 * GROUND_NEUTRAL)  # a tinted pixel is not ground
    weight = _blur(ground[labels].astype(np.float32), 1.0) * _ramp(diff, GROUND_FROM, GROUND_TO) * plain
    return Image.fromarray(np.clip(e + weight[..., None] * (ground_o - e) + 0.5, 0, 255).astype(np.uint8))


def same_ground(original, edited):
    """Whether `edited` is drawn on the very flat ground `original` is (`ground_matched` has brought a ground that was
    a little off to it): taken everywhere, its ground is the original's; a ground of another colour was asked for."""
    if not (flat_ground(original) and flat_ground(edited)):
        return False
    shift = _flat_colour(np.asarray(original.convert("RGB"))) - _flat_colour(np.asarray(edited.convert("RGB")))
    return bool(np.abs(shift).max() < 2)


def prop_trimmed(original, edited, props, old=None, front=None):
    """`edited` (RGB) with the ground put back where it draws a prop beyond the props the original keeps (`props`, L):
    over the original's ground (the original has no prop there, nor the old figure (`old`, L)), or below the straight lowest edge
    of a prop within PROP_SPAN of the width beside it, even where the old figure stood (a case's corner is not
    lower where the old leg covered it). The figure the edit drew (`front`, L) is never ground. Beside the props only
    pieces wider than PROP_SLIVER of the width: a rim a few pixels wide is an outline drawn a little off."""
    kept = np.asarray(props.convert("L").resize(edited.size, Image.BILINEAR)) > 127
    if not kept.any():
        return edited
    width, height = edited.size
    o = np.asarray(original.convert("RGB"), np.float32)
    e = np.asarray(edited.convert("RGB"), np.float32)
    flat_o, flat_e = _flat_colour(o), _flat_colour(e)
    bare = np.abs(_blur(o, 1.0) - flat_o).max(-1) <= PROP_FLAT
    drawn = np.abs(_blur(e, 1.0) - flat_e).max(-1) > PROP_FLAT
    ahead = np.zeros(kept.shape, bool) if front is None else \
        np.asarray(front.convert("L").resize(edited.size, Image.BILINEAR)) > 127
    gone = np.zeros(kept.shape, bool) if old is None else np.asarray(old.convert("L").resize(edited.size, Image.BILINEAR)) > 127
    grow = _disc(max(2, round(PROP_NEAR * width / 2)))
    ahead = cv2.dilate(ahead.astype(np.uint8), grow) > 0
    gone = cv2.dilate(gone.astype(np.uint8), grow) > 0
    reach = cv2.dilate(kept.astype(np.uint8), _disc(max(2, round(PROP_TRIM * width)))) > 0
    # (also inside the props' grown mask: where the original is bare ground the prop's pixels are not the original's)
    sliver = bare & drawn & ~ahead & ~gone & reach
    # (a thin strip outside the props' mask is an outline drawn a little off: left; inside it, the original's ground is)
    sliver = (cv2.morphologyEx(sliver.astype(np.uint8), cv2.MORPH_OPEN, _disc(max(2, round(PROP_SLIVER * width)))) > 0) | (sliver & kept)
    # below a prop's straight lowest edge (a case's bottom), as far as PROP_SPAN of the width beside it
    rows = np.arange(height)[:, None]
    floor = np.full(width, -1.0, np.float32)
    count, labels = cv2.connectedComponents(kept.astype(np.uint8), connectivity=8)
    span = max(1, round(PROP_SPAN * width))
    for i in range(1, count):
        part = labels == i
        columns = np.nonzero(part.any(0))[0]
        if len(columns) < 8:
            continue
        bottom = height - 1 - np.argmax(part[::-1][:, columns], axis=0)
        if (bottom >= bottom.max() - 3).mean() >= PROP_FLAT_EDGE:
            at = slice(max(0, columns[0] - span), columns[-1] + span + 1)
            floor[at] = np.maximum(floor[at], bottom.max())
    below = (rows > floor[None, :]) & (floor[None, :] >= 0) & (rows <= floor[None, :] + 2 * PROP_TRIM * width)
    sliver |= below & drawn & ~ahead & ~kept
    if not sliver.any():
        return edited
    sliver = (cv2.dilate(sliver.astype(np.uint8), _disc(4)) > 0) & ~ahead & (~kept | bare)
    # (the props' own pixels count as ground here: the edge beside them is not feathered over a leftover)
    soft = _blur((sliver | kept).astype(np.float32), 1.0) * (cv2.dilate(sliver.astype(np.uint8), _disc(1)) > 0) * (~kept | bare)
    soft = soft[..., None]
    return Image.fromarray(np.clip(e + (flat_e - e) * soft + 0.5, 0, 255).astype(np.uint8))


def prop_continued(original, edited, props, front=None):
    """`edited` (RGB) with its prop beside the small pieces of `props` (L: where the original stays) moved to meet their
    edges: the edit draws the part of the prop the old figure covered a few pixels off the piece the original shows
    (`PROP_PIECE`, `PROP_SHIFT`), a step along the join. `front` (L): the figure the edit drew, never moved. `edited`
    itself when no piece reads surely."""
    kept = np.asarray(props.convert("L").resize(edited.size, Image.BILINEAR)) > 127
    width, height = edited.size
    count, labels, stats, _ = cv2.connectedComponentsWithStats(kept.astype(np.uint8), connectivity=8)
    pieces = np.isin(labels, [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] < PROP_PIECE * kept.size])
    if not pieces.any():
        return edited
    rgb = np.asarray(edited.convert("RGB"))
    gray = lambda a: cv2.GaussianBlur(cv2.cvtColor(np.asarray(a.convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32),
                                      (0, 0), 1.5)
    edges = lambda a: np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))
    go, ge = edges(gray(original)), edges(gray(edited))
    ahead = np.zeros(kept.shape, bool) if front is None else \
        np.asarray(front.convert("L").resize(edited.size, Image.BILINEAR)) > 127
    ahead = cv2.dilate(ahead.astype(np.uint8), _disc(max(2, round(PROP_NEAR * width)))) > 0
    inner = pieces & ~ahead
    most, tile = max(1, round(PROP_SHIFT * width)), max(16, round(PROP_TILE * width))
    padded = cv2.copyMakeBorder(ge, most, most, most, most, cv2.BORDER_REPLICATE)
    field = np.zeros((height, width, 2), np.float32)
    weight = np.zeros((height, width), np.float32)
    ys, xs = np.nonzero(inner)
    for y0 in range(ys.min(), ys.max() + 1, tile):
        for x0 in range(xs.min(), xs.max() + 1, tile):
            y1, x1 = min(height, y0 + tile), min(width, x0 + tile)
            mask = inner[y0:y1, x0:x1].astype(np.float32)
            template = go[y0:y1, x0:x1] * mask
            if mask.sum() < 0.1 * tile * tile or (template > 4).sum() < 0.01 * tile * tile:
                continue
            score = cv2.matchTemplate(padded[y0:y1 + 2 * most, x0:x1 + 2 * most], template, cv2.TM_CCORR_NORMED, mask=mask)
            _, peak, _, at = cv2.minMaxLoc(score)
            if peak >= PROP_SURE:
                # the shift that puts the edit's edges on the original's: edited(x + s) is the original at x
                field[y0:y1, x0:x1] = (at[0] - most, at[1] - most)
                weight[y0:y1, x0:x1] = 1
    if not weight.any():
        return edited
    sigma = max(2.0, 0.02 * width)
    smooth = _blur(field * weight[..., None], sigma) / np.maximum(_blur(weight, sigma), 1e-3)[..., None]
    reach = max(2, round(PROP_CONTINUE * width))
    away = cv2.distanceTransform(1 - pieces.astype(np.uint8), cv2.DIST_L2, 5)
    fade = np.clip(1 - away / reach, 0, 1) * (1 - _blur(ahead.astype(np.float32), 2.0)) * ~kept
    fade *= np.clip(_blur(weight, sigma) / 0.2, 0, 1)
    xx, yy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    moved = cv2.remap(rgb, xx + smooth[..., 0] * fade, yy + smooth[..., 1] * fade, cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(moved)


def _same_nearby(original, edited, off, box=None):
    """Where the two pictures (float RGB) show the same colours within `off` pixels of each other (bool): each one's colour
    at a pixel is found in the other within `off` pixels, within PROP_ALIKE_NEAR at a blur of PROP_BLUR. Two drawings of one
    object a pixel or two off agree; what one has and the other has left out (old hair, old clothes) does not. `box`
    (y0, y1, x0, x1) limits it, False outside."""
    y0, y1, x0, x1 = box if box is not None else (0, original.shape[0], 0, original.shape[1])
    ob, eb = _blur(original, PROP_BLUR), _blur(edited, PROP_BLUR)
    pad = lambda a: cv2.copyMakeBorder(a, off, off, off, off, cv2.BORDER_REPLICATE)
    po, pe = pad(ob), pad(eb)
    here_o, here_e = ob[y0:y1, x0:x1], eb[y0:y1, x0:x1]
    miss_e = np.full(here_e.shape[:2], 255.0, np.float32)
    miss_o = miss_e.copy()
    for dy in range(-off, off + 1):
        for dx in range(-off, off + 1):
            win = (slice(off + y0 + dy, off + y1 + dy), slice(off + x0 + dx, off + x1 + dx))
            miss_e = np.minimum(miss_e, np.abs(po[win] - here_e).max(-1))
            miss_o = np.minimum(miss_o, np.abs(pe[win] - here_o).max(-1))
    out = np.zeros(original.shape[:2], bool)
    out[y0:y1, x0:x1] = (miss_e <= PROP_ALIKE_NEAR) & (miss_o <= PROP_ALIKE_NEAR)
    return out


def kept_props(people, original, edited, old=None, figure=None):
    """The props of `original` (RGB, a character on a flat ground) that a redrawing of `people` (L, their region as
    they were and as drawn) leaves alone, as L: 255 where the original stays as it is (a case, a weapon, another
    character the edit `edited` was not asked to change), 0 elsewhere. Empty when `original` has none. `old` (L) is the
    people as they were and `figure` (L) the figure the edit drew: where the new figure is wider than the old one was
    (a long coat over a case), the old prop pixels between the two outlines, which the edit does not draw as ground (the
    prop's colour is there, not the ground's), belong to the prop as well, up to the new figure's outline."""
    on = np.asarray(people.convert("L").resize(original.size, Image.BILINEAR)) > 127
    width = original.width
    old_figure = _figure(np.asarray(original.convert("RGB")))
    near = cv2.dilate(on.astype(np.uint8), _disc(max(1, round(PROP_BAND * width)))) > 0
    away = (old_figure & ~near).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(away, connectivity=8)
    shown = np.abs(_blur(np.asarray(original.convert("RGB"), np.float32), PROP_BLUR)
                   - _blur(np.asarray(edited.convert("RGB"), np.float32), PROP_BLUR)).max(-1) > PROP_DIFF
    big = [i for i in range(1, count)
           if stats[i, cv2.CC_STAT_AREA] >= PROP_LEAST * away.size and shown[labels == i].mean() <= PROP_GONE]
    props = np.isin(labels, big).astype(np.uint8)
    if props.any():
        # the pieces of a prop cut off from it by the figure (`PROP_NEAR`)
        close = cv2.dilate(on.astype(np.uint8), _disc(max(1, round(PROP_NEAR * width)))) > 0
        count, labels, stats, _ = cv2.connectedComponentsWithStats((old_figure & ~close).astype(np.uint8), connectivity=8)
        rgb = np.asarray(original.convert("RGB"), np.float32)
        colour = np.median(rgb[props > 0], axis=0)
        for i in range(1, count):
            part = labels == i
            if (stats[i, cv2.CC_STAT_AREA] >= PROP_FRAGMENT * away.size and not props[part].any()
                    and shown[part].mean() <= PROP_GONE
                    and np.abs(np.median(rgb[part], axis=0) - colour).max() <= PROP_ALIKE):
                props[part] = 1
    if props.any() and old is not None and figure is not None:
        before = np.asarray(old.convert("L").resize(original.size, Image.BILINEAR)) > 127
        beyond = np.asarray(figure.convert("L").resize(original.size, Image.BILINEAR)) > 127
        e = np.asarray(edited.convert("RGB"), np.float32)
        drawn = np.abs(_blur(e, 1.0) - _flat_colour(e)).max(-1) > PROP_FLAT
        # (a figure's matte is a few pixels short of what is drawn: not within PROP_FRONT of it)
        beside = cv2.dilate(beyond.astype(np.uint8), _disc(max(1, round(PROP_FRONT * width)))) > 0
        reach = old_figure & drawn & ~beside & ~(cv2.dilate(before.astype(np.uint8), _disc(max(1, round(PROP_BAND * width)))) > 0)
        # Where nothing of the people lies (but a matte's few pixels short, PROP_EDGE) and the edit shows the same prop as
        # the original does (`_same_nearby`: the end of a glow bar drawn a pixel or two off is still the same), the prop is still the same prop: it stays the original's up to the
        # people's outline, so that the seam falls only where the figure really is, not PROP_BAND short of it, where
        # the two drawings of one object would show a step. Old hair and clothes the edit left out differ, and stay out.
        agree = _same_nearby(np.asarray(original.convert("RGB"), np.float32), e, max(1, round(PROP_OFF * width)))
        # What the old figure had and the edit took away (its hair, its clothes) is never prop: those colours stay out.
        orig = np.asarray(original.convert("RGB"), np.float32)
        gone = before & (np.abs(_blur(orig, PROP_BLUR) - _blur(e, PROP_BLUR)).max(-1) > PROP_DIFF)
        levels = 256 // PROP_BIN
        key = lambda a: ((a // PROP_BIN).astype(np.int32).clip(0, levels - 1) * np.array([levels * levels, levels, 1])).sum(-1)
        counts = np.bincount(key(orig)[gone], minlength=levels ** 3) if gone.any() else np.zeros(levels ** 3)
        old_colour = (counts >= PROP_COMMON * max(1, gone.sum()))[key(orig)]
        # a thin line of the original (old hair's strand over the prop) is no prop: it differs from its 5 px median
        median = cv2.medianBlur(np.asarray(original.convert("RGB")), 5).astype(np.float32)
        thin = cv2.dilate((np.abs(orig - median).max(-1) > PROP_LINE).astype(np.uint8), _disc(1)) > 0
        free = (old_figure & drawn & agree & ~old_colour & ~thin
                & ~(cv2.dilate(on.astype(np.uint8), _disc(max(1, round(PROP_EDGE * width)))) > 0))
        _, joined = cv2.connectedComponents((reach | (props > 0)).astype(np.uint8), connectivity=8)
        props = np.isin(joined, np.unique(joined[props > 0])).astype(np.uint8)
        # (not grown: the old figure's rim lies right beside what the edit shows the same)
        # only a thin strip beside the props, a prop's rim; not all of what the old figure covered
        strip = cv2.dilate(grown_of(props, width), _disc(max(1, round(PROP_STRIP * width)))) > 0
        _, joined = cv2.connectedComponents((free & strip | (grown_of(props, width) > 0)).astype(np.uint8), connectivity=8)
        props_free = np.isin(joined, np.unique(joined[props > 0])) & free & strip
    else:
        props_free = None
    grown = grown_of(props, width)
    if props_free is not None:
        grown = np.maximum(grown, props_free.astype(np.uint8))
    return Image.fromarray(grown * 255)


def grown_of(props, width):
    """`props` grown by PROP_GROW of the width, its antialiased rim."""
    return cv2.dilate(props, _disc(max(1, round(PROP_GROW * width)))) if props.any() else props


def in_front(original, edited, figure, props):
    """Where the figure `edited` (RGB) drew lies in front of a prop of `original` that `props` (L) keeps, as float 0..1:
    the places within PROP_FRONT of the width of `figure`'s (L) outline, inside the props, where the edit differs clearly
    from the original (PROP_DIFF at a blur of PROP_BLUR). There the edit wins; elsewhere the prop keeps the original's
    pixels, also where the edit redrew it a little differently. The patches are rounded and the small ones dropped, and
    a patch ends along the figure's outline, which feathers the join (the caller's blur)."""
    o = np.asarray(original.convert("RGB"), np.float32)
    e = np.asarray(edited.convert("RGB"), np.float32)
    fig = np.asarray(figure.convert("L").resize(edited.size, Image.BILINEAR)) > 127
    kept = np.asarray(props.convert("L").resize(edited.size, Image.BILINEAR)) > 127
    width = edited.width
    reach = max(1, round(PROP_FRONT * width))
    beside = cv2.dilate(fig.astype(np.uint8), _disc(reach)) > 0
    differs = np.abs(_blur(o, PROP_BLUR) - _blur(e, PROP_BLUR)).max(-1) > PROP_DIFF
    # the props' feathered edge (`paste_back`) reaches a little beyond them: the figure there is covered as well
    kept = cv2.dilate(kept.astype(np.uint8), _disc(ceil(3 * max(1.0, PROP_FEATHER * width)))) > 0
    # What differs only because the edit drew the prop a pixel or two off is no figure: each picture's colour there is
    # found in the other within PROP_OFF of the width (the glow bar's end, a pixel lower). Old hair the edit left out is
    # not: its colour is nowhere in the edit.
    off = max(1, round(PROP_OFF * width))
    candidate = beside & kept & differs
    if candidate.any():
        ys, xs = np.nonzero(candidate)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        shifted = _same_nearby(o, e, off, (y0, y1, x0, x1))
        candidate &= ~shifted
    hit = candidate.astype(np.uint8)
    if not hit.any():
        return np.zeros(hit.shape, np.float32)
    hit = cv2.morphologyEx(hit, cv2.MORPH_CLOSE, _disc(max(1, round(PROP_FRONT_CLOSE * width)))) > 0
    hit &= beside
    count, labels, stats, _ = cv2.connectedComponentsWithStats(hit.astype(np.uint8), connectivity=8)
    big = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= PROP_FRONT_LEAST * hit.size]
    return np.isin(labels, big).astype(np.float32)


def _beyond(x, y, within):
    """How far `x` lies outside what `y` shows within the shift `within` (a disc)."""
    return np.maximum(cv2.erode(y, within) - x, x - cv2.dilate(y, within)).max(-1)


def _differs(original, edited):
    """Where `edited` really differs from `original` (both RGB, the same size): beyond SAME_TOL, though either be drawn
    up to SAME_SHIFT of the width aside (as `original_back` tells it)."""
    o = _blur(np.asarray(original.convert("RGB"), np.float32), 1.0)
    e = _blur(np.asarray(edited.convert("RGB"), np.float32), 1.0)
    kernel = _disc(max(2, round(SAME_SHIFT * o.shape[1])))
    return np.maximum(_beyond(o, e, kernel), _beyond(e, o, kernel)) > SAME_TOL


def faces_shown(faces, drawn_faces, original, edited):
    """`faces` (L, the faces with their glasses in `original`, at `edited`'s size) without what `edited` lays over them
    (a cap's brim, the bangs drawn under it), and COVER_MARGIN around that: the part of each face the edit still shows
    as that face, on which alone it is judged and kept (`heads`, `original_back`). `drawn_faces` (L): the faces with
    their glasses the segmentation found in `edited`. `faces` itself when nothing lies over them."""
    size = edited.size
    was = np.asarray(faces.convert("L").resize(size, Image.BILINEAR)) > 127
    now = np.asarray(drawn_faces.convert("L").resize(size, Image.BILINEAR)) > 127
    gone = cv2.morphologyEx((was & ~now).astype(np.uint8), cv2.MORPH_OPEN,
                            _disc(max(2, round(COVER_THIN * size[0])))) > 0
    if not gone.any():
        return faces
    solid = cv2.morphologyEx((_differs(fit(original, size), edited) & was).astype(np.uint8), cv2.MORPH_OPEN,
                             _disc(SAME_THIN)) > 0
    count, labels = cv2.connectedComponents((gone | solid).astype(np.uint8), connectivity=8)
    covered = np.isin(labels, np.unique(labels[gone]))
    shown = was & ~(cv2.dilate(covered.astype(np.uint8), _disc(max(1, round(COVER_MARGIN * size[0])))) > 0)
    return Image.fromarray((shown * 255).astype(np.uint8))


def hands_apart(faces, hands_was, hands_now, size):
    """`faces` (L) with the hands that touch a face taken out of it and set beside it as parts of their own: a hand held
    to the chin is judged and kept whole from one source (`heads`, `original_back`), not split along a line through its
    knuckles, the top of them counted as face. `hands_was` and `hands_now` (L): the hands the segmentation found in the
    original and in the edit, at `size`; a hand touches the face where either shows it. The face stays COVER_MARGIN of
    the width away from it, as from a cover (`faces_shown`). Returns (the faces with the hands, the hands alone (L)) for
    `heads` to keep their edge tight; (`faces`, None) when no hand touches a face."""
    face = np.asarray(faces.convert("L").resize(size, Image.BILINEAR)) > 127
    hands = (np.asarray(hands_was.convert("L").resize(size, Image.BILINEAR)) > 127) | \
            (np.asarray(hands_now.convert("L").resize(size, Image.BILINEAR)) > 127)
    margin = _disc(max(1, round(COVER_MARGIN * size[0])))
    count, labels = cv2.connectedComponents(hands.astype(np.uint8), connectivity=8)
    near = cv2.dilate(face.astype(np.uint8), margin) > 0
    touching = np.isin(labels, np.unique(labels[near & hands])) & hands & (labels > 0)
    if not touching.any():
        return faces, None
    # Kept whole from the original only where both pictures show the hand: anything the edit puts in front of it (a cuff,
    # a sleeve) or between its fingers is the edit's, and the original's collar seen between the fingers is not a part
    # of the hand. Where the two hands lie too far apart (less than HAND_SAME of them in common: the pose moved) the
    # hand is the edit's, whole.
    was = (np.asarray(hands_was.convert("L").resize(size, Image.BILINEAR)) > 127) & touching
    now = (np.asarray(hands_now.convert("L").resize(size, Image.BILINEAR)) > 127) & touching
    both = cv2.morphologyEx((was & now).astype(np.uint8), cv2.MORPH_OPEN,
                                np.ones((2 * max(1, round(0.002 * size[0])) + 1,) * 2, np.uint8)) > 0
    if both.sum() >= HAND_SAME * (was | now).sum():
        part = both
    else:
        part = now if now.any() else was
    part = cv2.morphologyEx(part.astype(np.uint8), cv2.MORPH_CLOSE, _disc(2)) > 0
    out = (face & ~(cv2.dilate(touching.astype(np.uint8), margin) > 0)) | part
    return Image.fromarray((out * 255).astype(np.uint8)), Image.fromarray((part * 255).astype(np.uint8))


def original_back(original, pasted, faces=None, clothes=None, hair=None):
    """`pasted` (RGB, a character on a flat colour whose outfit the edit drew again) with the original's own pixels put
    back wherever the edit did not really change them (`SAME_SHIFT` and its neighbours): `original` is the same picture
    before the edit at `pasted`'s size, `faces`, `clothes` and `hair` (L, None for none) what the segmentation found in
    it (`clothes` and `hair` make smaller differences count where the old clothes were, hair apart). The mask of what
    was put back is returned as well: (image, mask L)."""
    o = np.asarray(original.convert("RGB"), np.float32)
    p = np.asarray(pasted.convert("RGB"), np.float32)
    height, width = o.shape[:2]
    grow = lambda a, share: cv2.dilate(a.astype(np.uint8), _disc(max(1, round(share * width)))) > 0
    ob, pbl = _blur(o, 1.0), _blur(p, 1.0)
    kernel = _disc(max(2, round(SAME_SHIFT * width)))

    def beyond(x, y, within=kernel):
        return _beyond(x, y, within)

    far = np.maximum(beyond(ob, pbl), beyond(pbl, ob))
    odd = far > SAME_TOL
    hair_m = np.zeros((height, width), bool) if hair is None else \
        np.asarray(hair.convert("L").resize((width, height), Image.BILINEAR)) > 127
    # a figure where the other has the flat ground (an old garment of a colour near the ground's), or the faint remains
    # of the old figure on the edit's ground, is a change at any difference, unless it is only as wide as the shift;
    # hair, whose fine strands the edit leaves out, apart
    ghost = (beyond(ob, pbl) > SAME_GHOST) & (np.abs(pbl - _flat_colour(p)).max(-1) <= SAME_GHOST)
    shape = _figure(np.clip(o + 0.5, 0, 255).astype(np.uint8)) ^ _figure(np.clip(p + 0.5, 0, 255).astype(np.uint8))
    clear = ~grow(hair_m, SAME_BLOB * 2)
    near_ground = (ghost | shape) & clear
    odd |= cv2.morphologyEx(near_ground.astype(np.uint8), cv2.MORPH_OPEN, _disc(max(2, round(SAME_BLOB * width)))) > 0
    if clothes is not None:
        worn = np.asarray(clothes.convert("L").resize((width, height), Image.BILINEAR)) > 127
        odd |= worn & ~hair_m & (far > SAME_WORN)
    core = cv2.morphologyEx(odd.astype(np.uint8), cv2.MORPH_OPEN, _disc(SAME_THIN)) > 0
    # any mark of the original on plain ground, away from the edit's figure and from hair, is a remain of the old one
    plain = cv2.erode((np.abs(pbl - _flat_colour(p)).max(-1) <= SAME_GHOST).astype(np.uint8),
                      _disc(max(1, round(SAME_NEAR * width)))) > 0
    core |= (beyond(ob, pbl) > SAME_TOL) & plain & clear
    changed = core | (odd & grow(core, SAME_MARGIN))
    if faces is not None:
        face = np.asarray(faces.convert("L").resize((width, height), Image.BILINEAR)) > 127
        count, labels = cv2.connectedComponents(face.astype(np.uint8), connectivity=8)
        for i in range(1, count):
            part = labels == i
            if odd[part].mean() > SAME_FACE:
                changed |= part
    changed = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_CLOSE,
                               _disc(max(1, round(SAME_FILL * width / 2)))) > 0
    same = ~grow(changed, SAME_MARGIN)
    # what is left between the changes is not the original's unless a disc of SAME_ROOM of the width fits in it (a patch
    # of the old garment the new one happens to match in colour) or it joins such a place within SAME_JOIN
    distance = lambda a: cv2.distanceTransform(a.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    deep = distance(same) > SAME_ROOM * width
    same &= distance(~deep) <= SAME_ROOM * width + SAME_JOIN * width
    # a ragged edge (specks of difference in a flat place) is smoothed, by a median
    same = cv2.medianBlur(same.astype(np.uint8), 2 * max(1, round(SAME_SMOOTH * width)) + 1) > 0
    # joined only where the two agree: an outline drawn further aside is the edit's from the kept edit on, up to where
    # it meets the original's
    thin = _disc(SAME_THIN)
    apart = ((np.maximum(beyond(ob, pbl, thin), beyond(pbl, ob, thin)) > SAME_TOL) & same).astype(np.uint8)
    count, labels = cv2.connectedComponents(apart, connectivity=8)
    if count > 1:
        edge = (cv2.dilate((~same).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (apart > 0)
        touching = np.unique(labels[edge])
        same &= ~np.isin(labels, touching[touching != 0])
    soft = _blur(same.astype(np.float32), SAME_FEATHER) * same
    result = p + (o - p) * soft[..., None]
    return (Image.fromarray(np.clip(result + 0.5, 0, 255).astype(np.uint8)),
            Image.fromarray(np.rint(soft * 255).astype(np.uint8)))


def paste_back(original, edited, mask=None, include=None, only=None, detail=True, as_drawn=None, keep=None,
               faces=None, ring=True, rebuilt=False, props=None, front=None, hands=None, old=None, enlarge=None,
               hold=None):
    """`edited` pasted onto `original` (cut to the part the model saw, at the original's resolution) where `mask` says, by default where it changed. `include`
    is a region taken from the edit as well, wherever it changed (a body slider reshapes the person a little all over,
    much of it below what counts as a change). `only` limits all of it to a region (one person of several), grown a
    little like `include`; the edit is then never kept whole. `detail` False takes the edit as drawn, without the
    original's fine detail and colour put back (`restore`): for an edit that redrew all of a region, where the
    original's texture would show through (a flowered shirt under a plain dress). `as_drawn` (L) is such a region within
    an edit that otherwise gets the original's detail back. `keep` (L) is left out of `include`, grown or not: there
    the edit is taken only where it changed (faces and hair, which an edit model redraws softer and a little changed),
    without the original's detail. `faces` (L), within `keep`, are each taken whole or not at all (`heads`). `ring` False
    takes `include` as it is, not grown, whole up to its outline in either picture (`_edged`): around it only what
    changed (a model that redraws the background around the people as well, a little off, where a grown ring of it
    would lie blurred and doubled beside the original's). `rebuilt` (with `ring` False): `include` was drawn again as a
    whole: all of it is taken, up to its outline in either picture, and nothing outside it (a coarse look's blocks
    beside a prop on the flat ground would be a tinted patch over it); faces still each whole or not at all. `props` (L,
    with `rebuilt`): the props the original keeps (`kept_props`): instead of `include`, all of the edit is taken
    except there, so nothing of the old figure stays beside the new one. `front` (L, with `props`): the figure the edit drew:
    where it lies in front of a prop, the edit is taken (`in_front`). `hands` (L): the hands within `faces` (`hands_apart`). `old` (L, with `props`): the people as they were
    (`prop_trimmed`). `enlarge(image, size)`: how `edited` is scaled up onto the original's resolution (the one place it
    is), by default LANCZOS (a Qwen drawing: `upscale.enlarged`). `hold` (L): never taken from the edit, changed there
    or not (the head an instruction did not ask to change: an edit model redraws it softer and drops small things worn
    in the hair); it does not count towards an edit of the whole picture either, which is still kept whole."""
    edited = edited.convert("RGB")
    source = original
    original = fit(original, edited.size)
    given = mask is not None
    mask = mask.convert("L").resize(edited.size, Image.BILINEAR) if given else change_mask(original, edited)
    take = leave = None
    if faces is not None:
        take, leave = heads(faces, original, edited, hands=hands)
    edged = outline = None
    kept = _soft(keep, edited.size) if keep is not None else None

    def held(mask, most):
        # Across an outline the edit left as it was, nothing is taken (`matte.within`): not what a coarse look
        # (`change_mask`) says changed, a dress of another colour reaching a dozen pixels along the bare arm
        # beside it, which took the arm's redrawn edge after all. Hair and faces (`keep`) are taken by that look
        # alone: within them it stays, up to their outline and not feathered beyond it (hair hangs beside bare
        # shoulders).
        most = _level(most)
        if keep is None:
            return ImageChops.darker(mask, most)
        free = _beside(keep, mask.size, 0).filter(ImageFilter.GaussianBlur(1.5))
        return ImageChops.darker(mask, ImageChops.lighter(most, free))

    if rebuilt and props is not None and not ring:
        # Taken everywhere but over the props, feathered a little at their edge, where both pictures show the ground.
        side = max(1.0, PROP_FEATHER * edited.width)
        keep_props = np.asarray(props.convert("L").resize(edited.size, Image.BILINEAR), np.float32) / 255
        edited = ground_flattened(original, edited)
        keep_props = cv2.GaussianBlur(keep_props, (0, 0), side)
        covered = None
        if front is not None:
            # Not over the figure the edit drew in front of a prop (`in_front`).
            covered = in_front(original, edited, front, props)
            keep_props = keep_props * (1 - cv2.GaussianBlur(covered, (0, 0), side / 2))
        edited = prop_continued(original, edited, props, front)
        edited = prop_trimmed(original, edited, props, old, front)
        edited = matched_to_props(original, edited, props, covered)
        mask = _level(1 - keep_props)
        include = None
    if include is not None:
        if ring:
            region = grown(include, edited.size)
        else:
            outline = _edged(include, original, edited, rebuilt)
            region = edged = _level(outline.alpha)
            mask = held(mask, outline.most)
        if kept is not None:
            region = ImageChops.subtract(region, kept)
        mask = region if rebuilt and not ring else ImageChops.lighter(mask, region)
    if only is not None:
        only_region = grown(only, edited.size, GROW / 3)
        if edged is not None:
            # The people's own outline within `only`, not `only`'s feather across it; other people's stay out.
            mine = _beside(only, edited.size, 2 * _reach(edited.size))
            only_region = ImageChops.lighter(only_region, ImageChops.darker(edged, mine))
        mask = ImageChops.darker(mask, only_region)
        if take is not None:
            take = ImageChops.darker(take, only_region)
    if faces is not None:
        # Each face whole from one of the two, never half of each.
        mask = ImageChops.lighter(ImageChops.subtract(mask, leave), take)
    changed = float(np.asarray(mask, dtype=np.float32).mean() / 255)
    if not given and only is None and not rebuilt and changed > WHOLE:
        return PasteBack(edited, Image.new("L", edited.size, 255), 1.0, True)
    if hold is not None:
        # Up to its outline, the blend a pixel or two outside it (as a face left whole, `heads`).
        # All of it the original's: the blend lies wholly outside.
        never = hold.convert("L").resize(edited.size, Image.BILINEAR).point(lambda v: 255 if v > 127 else 0)
        soft = never.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(SEAM_BLUR))
        mask = ImageChops.subtract(mask, ImageChops.lighter(never, soft))
        changed = float(np.asarray(mask, dtype=np.float32).mean() / 255)
    # An original larger than the edit keeps its own resolution: the edit is scaled up to it and pasted where it
    # changed, so what was not changed keeps every pixel of the original.
    # Where the edit is taken as drawn, none of the original's detail goes back: least of all on faces and hair, drawn
    # a few pixels off the original's, where the original's edges would show beside the edit's.
    restored = mask
    if as_drawn is not None:
        # The same outline as the region it was taken by, or a rim of the original's detail goes back along it.
        drawn = edged if edged is not None and _alike(as_drawn, include) else _soft(as_drawn, edited.size)
        restored = ImageChops.subtract(mask, drawn)
    if kept is not None:
        restored = ImageChops.subtract(restored, kept)
    full = pasted_over(source, edited.size)
    if full.size != edited.size:
        mask = mask.resize(full.size, Image.BILINEAR)
        if outline is not None:
            # The original's outline is finer than the edit's pixels: an edge that falls within one of them, scaled
            # up, would lie pixels wide over the original's background. Held to the outline as the original has it.
            on = np.asarray(include.convert("L").resize(full.size, Image.BILINEAR)) > 127
            was = refine(on, np.asarray(full.convert("RGB")))
            mask = held(mask, within(was, outline.kept, _reach(full.size)))
        pasted = Image.composite(edited.resize(full.size, Image.LANCZOS) if enlarge is None else enlarge(edited, full.size),
                                 full, mask)
        return PasteBack(restore(full, pasted, restored.resize(full.size, Image.BILINEAR), full.width / edited.width)
                         if detail else pasted, mask, changed, False)
    pasted = Image.composite(edited, original, mask)
    return PasteBack(restore(original, pasted, restored, 1.0) if detail else pasted, mask, changed, False)


# `follow_back`: differences above this (0-255, after a slight blur) are a change; the region of a change reaches out to
# where the difference is still above FOLLOW_LOOSE. A change thinner than FOLLOW_SOLID of the width (an outline drawn a
# little off) or smaller than FOLLOW_LEAST of the picture is not one.
FOLLOW_CHANGED, FOLLOW_LOOSE = 22, 10
FOLLOW_SOLID, FOLLOW_LEAST = 0.006, 0.0008
# A small object recoloured outright (a ribbon, black to red) is below FOLLOW_LEAST once opened by FOLLOW_SOLID: a
# difference of at least FOLLOW_STRONG levels (the colour replaced, not drawn a little differently), opened by only
# FOLLOW_SMALL_SOLID of the width (still thicker than an outline or the rim of glasses), is a change as well when it
# covers at least FOLLOW_SMALL_LEAST of the picture.
FOLLOW_STRONG, FOLLOW_SMALL_SOLID, FOLLOW_SMALL_LEAST = 60, 0.0025, 0.0004
# A change that takes at least FOLLOW_BIG of the picture (a garment, not a detail) is filled: what lies between its
# parts, up to FOLLOW_FILL of the width apart, within either figure (the character as it was and as the edit drew
# it), is taken as well wherever the edit differs from the original by more than FOLLOW_SAME at all. A new skirt
# the colour of the old one's lining, or skin where white socks were, differs by less than FOLLOW_CHANGED and would
# otherwise stay the original's, a patchwork of old and new.
FOLLOW_BIG, FOLLOW_FILL, FOLLOW_SAME = 0.04, 0.05, 6
# The flat colour a picture is drawn on is whatever its border shows; a place within FOLLOW_FLAT of it is background.
FOLLOW_FLAT = 10


def _follow_blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def _follow_diff(a, b, sigma=1.5):
    return np.abs(_follow_blur(a.astype(np.float32), sigma) - _follow_blur(b.astype(np.float32), sigma)).max(-1)


def _disc(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))


def _figure(a):
    """The figure in `a` (H, W, 3 uint8: a character on a flat colour, as the edge shows) as a bool array: whatever is
    not flat colour connected to the border, holes filled."""
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    flat = np.median(edge, axis=0).astype(np.float32)
    near = (np.abs(_follow_blur(a.astype(np.float32), 1.0) - flat).max(-1) <= FOLLOW_FLAT).astype(np.uint8)
    near = cv2.morphologyEx(near, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels = cv2.connectedComponents(near, connectivity=4)
    touching = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    return ~np.isin(labels, touching[touching != 0])


def _flat_colour(a):
    """The flat colour `a` (H, W, 3) is drawn on, as its border shows."""
    return np.median(np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]), axis=0).astype(np.float32)


def _same_ground(original, moved):
    """`moved` (uint8) with the flat colour it is drawn on shifted to `original`'s: the edit model draws the ground a
    little lighter or tinted (141 for 128), and where its drawing is taken the ground around the figure would show as
    a patch beside the original's."""
    shift = _flat_colour(original) - _flat_colour(moved)
    if np.abs(shift).max() < 1:
        return moved
    ground = 1 - _follow_blur(_figure(moved).astype(np.float32), 1.5)
    return np.clip(moved + shift * ground[..., None] + 0.5, 0, 255).astype(np.uint8)


def _filled(region, d, figure, width):
    """`region` (uint8, 0 or 1) of a big change with what lies between its parts taken as well: where `d` (the
    difference) is above FOLLOW_SAME, within `figure` (bool), and closed over by FOLLOW_FILL of `width`."""
    if region.mean() < FOLLOW_BIG:
        return region
    reach = max(3, round(FOLLOW_FILL * width))
    closed = cv2.morphologyEx(region, cv2.MORPH_CLOSE, _disc(reach))
    return region | (closed.astype(bool) & figure & (d > FOLLOW_SAME)).astype(np.uint8)


def follow_aligned(original, edited):
    """`edited` (RGB) moved into `original`'s place and its flat ground brought to the original's, as a PIL image of
    `edited`'s size: the edit model draws the picture a little shifted and stretched, unevenly; pasted back as drawn,
    every outline it kept shows twice. The shift is read along the original's own outlines, where following it really
    gives the original back, and not in or beside what the edit redrew (there it would follow the new drawing and bend
    it); smoothed, refined over a few passes."""
    return Image.fromarray(_follow_moved(np.asarray(fit(original, edited.size)), np.asarray(edited.convert("RGB"))))


def _follow_moved(o, e):
    """`e` moved into `o`'s place (both uint8, the same size) along `o`'s own outlines (`follow_aligned`)."""
    height, width = e.shape[:2]
    xx, yy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    og = cv2.cvtColor(o, cv2.COLOR_RGB2GRAY)
    lines = np.abs(cv2.Laplacian(_follow_blur(og.astype(np.float32), 1.5), cv2.CV_32F)) > 2
    lines = cv2.dilate(lines.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    flow_of = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    field = np.zeros((height, width, 2), np.float32)
    moved = e
    r = max(3, round(FOLLOW_SOLID * width))
    solid = np.zeros((height, width), bool)
    for sigma in (0.06 * width, 0.04 * width, 0.03 * width, 0.03 * width):
        flow = flow_of.calc(og, cv2.cvtColor(moved, cv2.COLOR_RGB2GRAY), None)
        trial = cv2.remap(moved, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ok = (_follow_diff(o, trial) < 14) & lines & (np.hypot(flow[..., 0], flow[..., 1]) < 0.04 * width) & ~solid
        # far from trusted pixels the step fades to nothing instead of taking the rejected flow
        w = ok.astype(np.float32)
        step = _follow_blur(flow * w[..., None], sigma) / (_follow_blur(w, sigma)[..., None] + 1e-5)
        # moved(x) = e(x + field(x)); the new field(x) = step(x) + field(x + step(x))
        field = step + cv2.remap(field, xx + step[..., 0], yy + step[..., 1], cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
        moved = cv2.remap(e, xx + field[..., 0], yy + field[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        core = cv2.morphologyEx((_follow_diff(o, moved) > FOLLOW_CHANGED).astype(np.uint8), cv2.MORPH_OPEN, _disc(r))
        solid = cv2.dilate(core, _disc(4 * r)) > 0
    return _same_ground(o, moved)


def _small_changes(d, width, height):
    """The small objects `d` (the difference of the original and the moved edit) shows recoloured outright, as uint8
    (0 or 1): differences above FOLLOW_STRONG, opened by FOLLOW_SMALL_SOLID of the width, parts of at least
    FOLLOW_SMALL_LEAST of the picture (`follow_back`)."""
    r = max(2, round(FOLLOW_SMALL_SOLID * width))
    core = cv2.morphologyEx((d > FOLLOW_STRONG).astype(np.uint8), cv2.MORPH_OPEN, _disc(r))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    out = np.zeros_like(core)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] >= FOLLOW_SMALL_LEAST * width * height:
            out[labels == i] = 1
    return out


def follow_back(original, edited):
    """`edited` pasted onto `original` for a picture with little background to follow (a character on a flat colour):
    `align` reads the shift from the background, which here has nothing to read. The edit is moved into place along
    the original's own outlines (`follow_aligned`); then only solid changes are taken, grown out to their full extent:
    differences as thin as an outline go."""
    edited = edited.convert("RGB")
    width, height = edited.size
    o = np.asarray(fit(original, edited.size))
    r = max(3, round(FOLLOW_SOLID * width))
    moved = _follow_moved(o, np.asarray(edited))
    d = _follow_diff(o, moved)
    core = cv2.morphologyEx((d > FOLLOW_CHANGED).astype(np.uint8), cv2.MORPH_OPEN, _disc(r))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    region = np.zeros_like(core)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] >= FOLLOW_LEAST * width * height:
            region[labels == i] = 1
    region |= _small_changes(d, width, height)
    loose = (d > FOLLOW_LOOSE).astype(np.uint8)
    reach = cv2.dilate(region, _disc(6 * r))
    for _ in range(12 * r):
        grown_region = cv2.dilate(region, _disc(1)) & loose & reach
        if (grown_region == region).all():
            break
        region = grown_region
    region = _filled(region, d, _figure(moved) | _figure(o), width)
    region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, _disc(r))
    soft = _follow_blur(cv2.dilate(region, _disc(2)).astype(np.float32), 1.5)
    changed = float(region.mean())
    full = full_crop(original, edited.size)
    size = full.size
    m = cv2.resize(soft, size, interpolation=cv2.INTER_LINEAR)[..., None]
    big = cv2.resize(moved, size, interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    f = np.asarray(full, np.float32)
    out = f * (1 - m) + big * m
    out[m[..., 0] < 1 / 255] = f[m[..., 0] < 1 / 255]
    mask = Image.fromarray(np.uint8(np.clip(m[..., 0] * 255 + 0.5, 0, 255)))
    return PasteBack(Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8)), mask, changed, False)


def front_pieces(was, now):
    """The candidates for what lies in front of a person (`FRONT_OPEN`...): `was` (L, the person as the original shows
    them) and `now` (L, the figure the edit drew), the same size; L, 255 on the candidates. A band across the person:
    where the edit drew the figure and the original shows something else with the person on both sides of it."""
    was = np.asarray(was.convert("L")) > 127
    now = np.asarray(now.convert("L").resize(was.shape[::-1], Image.BILINEAR)) > 127
    out = np.zeros(was.shape, bool)
    rows = np.flatnonzero(was.any(axis=1))
    if not len(rows):
        return Image.fromarray(out.astype(np.uint8) * 255)
    tall = rows[-1] - rows[0] + 1
    width = was.shape[1]
    new = (now & ~was).astype(np.uint8)
    new = cv2.morphologyEx(new, cv2.MORPH_OPEN, _disc(max(1, round(FRONT_OPEN * width))))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(new, connectivity=8)
    height = was.shape[0]
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < FRONT_LEAST * was.size:
            continue
        piece = labels == i
        thick = 2 * float(cv2.distanceTransform(piece.astype(np.uint8), cv2.DIST_L2, 3).max())
        if thick > FRONT_THICK * tall:
            continue
        ys, xs = np.nonzero(piece)
        points = np.stack([xs, ys], 1).astype(np.float32)
        middle = points.mean(0)
        _, vectors = np.linalg.eigh(np.cov((points - middle).T))
        along, across = vectors[:, 1], vectors[:, 0]
        span = np.ptp((points - middle) @ along) + 1
        if span < FRONT_LONG * thick:
            continue
        # every few pixels of it: is the person on both sides across it?
        sample = points[:: max(1, len(points) // 400)]
        steps = np.arange(1, ceil(FRONT_LOOK * thick) + 3)
        sides = []
        for sign in (1, -1):
            at = sample[:, None, :] + sign * steps[None, :, None] * across[None, None, :]
            x = np.clip(np.rint(at[..., 0]).astype(int), 0, width - 1)
            y = np.clip(np.rint(at[..., 1]).astype(int), 0, height - 1)
            sides.append(was[y, x].any(axis=1))
        if (sides[0] & sides[1]).mean() >= FRONT_BOTH:
            out |= piece
    return Image.fromarray(out.astype(np.uint8) * 255)


def front_back(original, pasted, pieces, objects):
    """`pasted` with `original`'s pixels back (both RGB, the same size) over the candidates `pieces` (L,
    `front_pieces`) that the original shows as `objects` (L: what it names as in front of the person), grown a little
    and feathered (`FRONT_GROW`); `pasted` itself when there are none."""
    size = pasted.size
    on = np.asarray(pieces.convert("L").resize(size, Image.BILINEAR)) > 127
    things = np.asarray(objects.convert("L").resize(size, Image.BILINEAR)) > 127
    grow = _disc(max(1, round(FRONT_GROW * size[0])))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8), connectivity=8)
    keep = np.zeros(on.shape, bool)
    for i in range(1, count):
        piece = labels == i
        # the piece is of the named thing when that covers most of it
        if (piece & cv2.dilate(things.astype(np.uint8), grow).astype(bool)).sum() >= 0.5 * piece.sum():
            keep |= piece
    if not keep.any():
        return pasted
    # the thing's own outline, within the piece grown: not a band of the old clothes beside it
    keep = cv2.dilate(keep.astype(np.uint8), grow).astype(bool) & cv2.dilate(things.astype(np.uint8), grow).astype(bool)
    soft = _blur(keep.astype(np.float32), FRONT_FEATHER)[..., None]
    o = np.asarray(original.convert("RGB"), np.float32)
    p = np.asarray(pasted.convert("RGB"), np.float32)
    return Image.fromarray(np.clip(o * soft + p * (1 - soft) + 0.5, 0, 255).astype(np.uint8))
