"""Whole-outfit change, the base: before the MOSS editor changes a whole outfit, the Qwen editor dresses the figure in plain
sportswear that shows the limbs. MOSS keeps what of its reference already fits the instruction and copies the rest,
so it is given a picture with nothing of the old outfit in it and nothing of the new one either: the new outfit is
then all its own drawing, on limbs it can see.

What is here: the picture and the region the base is drawn from, what of it is never drawn, the feet MOSS is not to
copy, how far the hair hangs, and the sentences of both steps. No model is loaded here."""
import cv2
import numpy as np
from PIL import Image

from . import texts
from .outfit_zones import FIGURE, FOOT, GROUND_NEAR, KEPT, WORN, _corner, _grown, beyond_hand, by_hand, carried, far_end, feet_of

BUILDS = ("auto", "thin", "standard", "full", "custom")  # custom: the user's own words (`build_text`)
BUILD_TEXT = 200  # the most characters of those words
LONG_HAIR = "long hair"   # hair below the shoulders is found by this, not by "hair"
NAMED = ("hair", "held object", *WORN, LONG_HAIR)  # what is the figure's own by its name; "head" takes in a collar
GROWN_ON = ("wings", "tail")  # the figure's own and no clothing, looked for in the base: a find of the person takes them in
FEET_GROW = 0.06          # the feet's zone, widened by this share of the picture's shorter side (a boot is wider
                          # than the foot, and a zone that ends at the toes leaves them to be copied)
FEET_MOST = 0.08          # a feet zone larger than this share of the picture is a wrong find
HAIR_KNEE, HAIR_FLOOR = 0.62, 0.9  # how far down the figure the hair ends, as a share of its height
TAKEN_OFF = 64            # the level in `own` (0, 255) of what the base took off
OFF_SEEN, OFF_EDGE = 60, 30  # what the base shows this far (0..255) from the original is gone; its edge, this far
OFF_LEAST = 0.004         # nowhere narrower than twice this share of the shorter side: less is a line drawn aside
OFF_BLUR = 0.0015         # both are softened by this share of it first: the base is drawn smaller
BESIDE_ALIKE = 45         # what the base still shows beside the body, this near (0..255) to the original, is its own
BESIDE_PIECE = 0.1        # a piece of the figure smaller than this share of its largest is none (a doll taken for a person)
BESIDE_RIM = 0.003        # not this near the body (a share of the shorter side), and nowhere narrower than twice this
BESIDE_PRINT = 0.05       # what it encloses, up to this large across (a share of the shorter side), is its own print
BESIDE_HELD = 0.4         # this much of its outline is an outline in both, or the body: less, and it is old clothes
LINE_SOFT = 0.0008        # a line is told softened by this share of the shorter side,
LINE_LEAST, LINE_PART = 12, 0.65  # from this steep (levels a pixel) on; the base has lost it with less than this of it
STRAP_KEPT = 0.5          # a strap is still in the base when this much of it is within BESIDE_ALIKE of the original
STRAP_COLOUR = 0.15       # and what the base shows of it beyond the hand is as near to at least this much of it

# The words are in `texts.json`. One piece, not a top and shorts: a hem across the thigh or a waistband would stay as a
# line on the skin when the clothes drawn over the base end higher (the dressing step reads the base through the vision
# encoder too, so no zone hides it). The suit's edges sit where nearly all clothes cover them.
def hair_reach(hair, figure):
    """How far the hair hangs: None, "knee" or "floor". `hair`, `figure`: bool arrays of the picture (what is found
    as hair, long hair included, and as the person)."""
    rows = np.flatnonzero(figure.any(1))
    hair_rows = np.flatnonzero(hair.any(1))
    if rows.size < 2 or hair_rows.size == 0:
        return None
    share = (hair_rows[-1] - rows[0]) / (rows[-1] - rows[0])
    return "floor" if share >= HAIR_FLOOR else "knee" if share >= HAIR_KNEE else None


def base_instruction(build, hair=None, text="", strap=False, measured=False, plain=False):
    """What the Qwen editor is told for the base. `build`: one of `BUILDS`; `text`: the user's words for "custom";
    `strap`: whether a held thing hangs from a strap (`carried`), which stays; `measured`: whether it is drawn over the
    measured body (`base_hold`); `plain`: the plain suit of a change of clothes, with skirts and what is on the head gone
    too (`hair_clothes.plain_instruction`)."""
    # `buildSentence`: the same in both steps, as Qwen draws a hidden body slim, MOSS a slim one fuller. No build chosen
    # ("auto"): nothing here can read one (the vision model answers the same for every figure, and the old outfit hides
    # the proportions a measure would need), so the picture itself is pointed at.
    if build == "custom":
        body = texts.get("buildCustom", text=text.strip().rstrip("\u3002."))  # U+3002: the Chinese and Japanese full stop
    else:
        body = texts.get("build" + build.title())
    # `clothSentence`: drawn over the measured body, what the old clothes add to it is still seen in the original.
    hair_said = _after(texts.get("hair" + hair.title()) if hair else "", texts.get("clothSentence") if measured else "")
    said = texts.get("baseInstruction", removed=texts.get("plainRemoved" if plain else "baseRemoved"),
                     kept=texts.get("plainKept" if plain else "baseKept"),
                     legs=_after(texts.get("plainLegs")) if plain else "", build=_after(body), hair=hair_said)
    return said + (_after(texts.get("strapSentence")) if strap else "")


def _after(*said):
    """Each of `said` that is not left out, after `sentenceJoin`: how one sentence of the base follows another."""
    return "".join(texts.get("sentenceJoin") + each for each in said if each)


def outfit_instruction(prompt, build, strap=False):
    """The user's instruction for the MOSS step, with the body said to be the base's: the build is settled in the
    base (`build` chose it there), and MOSS left to itself draws a fuller figure into a tight outfit. The arms and,
    with a `strap` in the base (`strap_back`), that strap are said to stay before the new clothes."""
    # MOSS draws a long hem over the forearms and the hands in front of the skirt, and what hangs over the clothes under them.
    before = texts.get("armsBefore") + (_after(texts.get("strapOver")) if strap else "")
    return texts.sentences(prompt.rstrip(), before, texts.get("sameBody")).lstrip()


def source(zones, behind=None):
    """(picture, region) the base is drawn from: `zones.picture` (the reference without what hangs beside the body,
    the props' own pixels laid in where the outfit hid them) and where the editor draws (L): the three zones
    together, less what of the outfit beside the body lay over a prop (`behind`, RGBA: the props' layers): the
    picture has the prop there already, and drawn again it comes out smeared with the cloth that covered it. The
    outfit over the body stays in the picture: painted out, the arms and hands under it are gone too, and the
    editor then draws them wherever it likes (a hand let go of what it held, an arm behind the back)."""
    size = zones.picture.size

    def on(name):
        mask = getattr(zones, name)
        return np.zeros(size[::-1], bool) if mask is None else np.asarray(mask.convert("L").resize(size)) > 127

    beside = on("ground") | on("first_step")
    if behind is not None:
        beside &= ~(np.asarray(behind.convert("RGBA").resize(size))[..., 3] > 127)
    return zones.picture.convert("RGB"), Image.fromarray(np.uint8(on("hidden") | beside) * 255)


def kept(parts, region, behind=None):
    """What the base's drawing never touches (L): head, hair (long hair too, under `LONG_HAIR` in `parts`), what is
    worn on the head, what the hands hold and the props' own layers, where they lie outside `region` (L, what is
    drawn: a find or a prop's layer reaches under the outfit). Not the hands: gloves are outfit, and the editor,
    which sees the hands in the picture, draws them where they are."""
    keep = np.zeros(parts[KEPT[0]].shape, bool)
    for phrase in (*KEPT, *WORN, LONG_HAIR):
        if phrase in parts:
            keep |= parts[phrase]
    if behind is not None:
        keep |= np.asarray(behind.convert("RGBA").resize(keep.shape[::-1]))[..., 3] > 127
    k = round(min(keep.shape) * 0.012) * 2 + 1
    drawn = np.uint8(np.asarray(region.convert("L").resize(keep.shape[::-1])) > 127)
    keep &= ~(cv2.dilate(drawn, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0)
    # a strap a held thing hangs from runs between what is drawn, and is narrower than the margin kept from it
    keep |= carried(parts) & ~(drawn > 0)
    return Image.fromarray(np.uint8(keep) * 255)


def named_parts(parts):
    """Where hair, head wear, a held thing or its strap was found (bool)."""
    named = carried(parts).copy()
    for phrase in NAMED:
        if phrase in parts:
            named |= parts[phrase]
    return named


def prop_parts(parts, behind=None):
    """What shows beside the figure of the props' own layers (`behind`, RGBA; bool): theirs for certain, also where the
    base draws them anew or not at all."""
    person = np.uint8(parts[FIGURE])
    if behind is None:
        return np.zeros(person.shape, bool)
    k = round(min(person.shape) * 0.004) * 2 + 1
    layer = np.asarray(behind.convert("RGBA").resize(person.shape[::-1]))[..., 3] > 127
    return layer & ~(cv2.dilate(person, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0)


def own_parts(parts, keep):
    """Of `keep` (`kept`, L), what is surely the original's own head, hair and props (L): a prop's layer can hold a
    strip of the clothes before it, so what the figure covers counts only where hair, head wear or a held thing was
    found. For a caller that puts the original's pixels back there."""
    own = np.asarray(keep) > 127
    named = named_parts(parts)
    if "head" in parts:
        named |= parts["head"]
    k = round(min(own.shape) * 0.004) * 2 + 1
    worn = cv2.dilate(np.uint8(parts[FIGURE] & ~named), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    return Image.fromarray(np.uint8(own & ~(worn & ~named)) * 255)


def body_of(parts):
    """The figure (bool) as found in the base, without its wings and its tail: beside the body as a case or a flask is,
    and drawn over when the new outfit is, so a caller wants the original's pixels back there too (`beside_body`)."""
    body = parts[FIGURE].copy()
    for phrase in GROWN_ON:
        if phrase in parts:
            body &= ~parts[phrase]
    return body


def _steep(px, soft):
    """How steep `px` (H, W, 3) is at each pixel, in levels a pixel: high along a line and an outline."""
    px = cv2.GaussianBlur(np.float32(px), (0, 0), soft)
    across, down = (cv2.Sobel(px, cv2.CV_32F, *way, ksize=3) / 8 for way in ((1, 0), (0, 1)))
    return np.sqrt(across ** 2 + down ** 2).max(-1)


def beside_body(person, picture, base):
    """What both pictures show beside the figure, and show alike (bool): a tail, a flask, the case it sits on; and what
    of the original's lines the base has lost there (bool): the outline of the old clothes before it. The base has none
    of the old clothes, so what still stands there is no clothing, whatever it is, and whatever the finds in the
    original took it for. But a white coat before a white gun, a brown sole before a brown case are alike too: a line
    the base has lost ends a piece, and a piece that is held by few others than such lines is of the old clothes.
    `person` (bool): the figure as found in the base; `picture`: the original; `base`: the drawing, of any size."""
    size, short = person.shape[::-1], min(person.shape)
    was, now = (np.asarray(image.convert("RGB").resize(size, Image.LANCZOS)) for image in (picture, base))
    shown = np.ones(person.shape, bool)
    for px in (was, now):
        shown &= np.abs(px.astype(np.int16) - _corner(px)).sum(-1) >= GROUND_NEAR
    soft = max(0.5, short * OFF_BLUR)
    apart = np.abs(cv2.GaussianBlur(np.float32(was), (0, 0), soft) - cv2.GaussianBlur(np.float32(now), (0, 0), soft))
    k = round(short * BESIDE_RIM) * 2 + 1
    disc, small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), np.ones((3, 3), np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(person))
    areas = stats[1:, cv2.CC_STAT_AREA]
    body = np.isin(labels, 1 + np.flatnonzero(areas >= BESIDE_PIECE * areas.max())) if count > 1 else person
    body = cv2.dilate(np.uint8(body), disc) > 0
    beside = shown & ~body
    steep, still = (_steep(px, max(0.5, short * LINE_SOFT)) for px in (was, now))
    line, there = steep > LINE_LEAST, cv2.dilate(still, disc) >= LINE_PART * steep
    lost = cv2.dilate(np.uint8(line & ~there), small) > 0
    alike = cv2.morphologyEx(np.uint8(beside & (apart.max(-1) < BESIDE_ALIKE) & ~lost), cv2.MORPH_OPEN, disc)
    held = (cv2.dilate(np.uint8(line & there), small, iterations=3) > 0) & ~(cv2.dilate(np.uint8(lost), disc) > 0)
    held |= body
    count, labels, stats, _ = cv2.connectedComponentsWithStats(alike)
    old = np.zeros(person.shape, bool)
    for piece, (x, y, w, h, _) in enumerate(stats[1:], 1):
        there = np.s_[max(y - k, 0):y + h + k, max(x - k, 0):x + w + k]
        of = labels[there] == piece
        around = (cv2.dilate(np.uint8(of), disc) > 0) & ~of
        if (around & held[there]).sum() < BESIDE_HELD * around.sum():
            old[there] |= of
    alike = np.uint8((alike > 0) & ~old)
    closed = (cv2.morphologyEx(alike, cv2.MORPH_CLOSE, disc) > 0) & ~lost
    # print the base lost: a gap in what is alike all around it
    _, labels, stats, _ = cv2.connectedComponentsWithStats(1 - alike)
    print_lost = stats[:, cv2.CC_STAT_AREA] < (short * BESIDE_PRINT) ** 2
    own = ((alike > 0) | closed | print_lost[labels]) & beside & ~old
    return own, (lost | old) & ~own


def own_after(own, named, picture, base, person=None):
    """`own` (`own_parts`, L) once the base is drawn: `TAKEN_OFF` where the base no longer shows what the original has.
    A collar or a scarf is found as part of the head, and its edge beside the face as nothing at all: only the base,
    which has none of the old clothes, tells them from the figure's own. `named` (bool): what stays whatever the base
    draws there, the props (`prop_parts`) and what is hair or held in the one and the other (`named_parts` of both; a
    dark collar can be found as hair, and is none in the base). `picture`: the original; `base`: the drawing, of any
    size. `person` (bool, or None): the figure as found in the base; what stands beside it in both is the original's own
    as well (`beside_body`)."""
    size, short = own.size, min(own.size)
    was, now = (cv2.GaussianBlur(np.asarray(image.convert("RGB").resize(size, Image.LANCZOS), np.float32), (0, 0),
                                 max(0.5, short * OFF_BLUR)) for image in (picture, base))
    apart = np.abs(was - now).max(-1)
    k = round(short * OFF_LEAST) * 2 + 1
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    gone = cv2.morphologyEx(np.uint8((apart > OFF_SEEN) & ~named), cv2.MORPH_OPEN, disc)
    gone = (cv2.dilate(gone, disc, iterations=2) > 0) & (apart > OFF_EDGE) & ~named
    levels = np.where(gone, np.uint8(TAKEN_OFF), np.asarray(own))
    if person is not None:
        beside, lost = beside_body(person, picture, base)
        levels = np.where(beside, np.uint8(255), np.where(lost & ~named & (levels == 0), np.uint8(TAKEN_OFF), levels))
    return Image.fromarray(levels)


def carried_zone(parts):
    """What a held thing hangs from (L, `outfit_zones.carried`), for a caller that lays the original's own pixels
    back there whatever the drawing shows: the dressing step draws it over as part of the old clothes. None without."""
    found = carried(parts)
    return Image.fromarray(np.uint8(found) * 255) if found.any() else None


def far_zone(parts):
    """The far end of that strap, beyond the hand that holds it (L, `outfit_zones.far_end`), for the base alone: it runs
    behind the arm, and the original's own pixels of it would lie over the new sleeve. None without."""
    found = far_end(parts)
    return Image.fromarray(np.uint8(found) * 255) if found.any() else None


def near_zone(parts, still):
    """What is seen of that strap between the hand and the arm (L, `outfit_zones.by_hand`), for the base as well; its
    caller is given it with the rest of the strap (`strap_shown`). None without."""
    found = by_hand(parts, still)
    return Image.fromarray(np.uint8(found) * 255) if found.any() else None


def strap_parts(parts, still):
    """All that is seen of that strap (bool): what hangs free, what lies between the hand and the arm, its far end."""
    return carried(parts) | by_hand(parts, still) | far_end(parts)


def _open(strap, before):
    """The `strap` (bool) with its outline, half of which a find leaves out, less what lies `before` it (bool, or None)."""
    strap = _grown(strap, OFF_BLUR)
    return strap if before is None else strap & ~_grown(before, BESIDE_RIM)


def strap_shown(rest, near, before):
    """What a caller lays over the new clothes from the base (L, or None): the `rest` of the strap (`strap_rest`) and
    what of it is laid back `near` the hand (`near_zone`), behind the hand and the arm (`before`)."""
    if near is None:
        return rest
    shown = _open(np.asarray(near) > 127, before)
    if rest is not None:
        shown |= np.asarray(rest) > 127
    return Image.fromarray(np.uint8(shown) * 255) if shown.any() else None


def strap_back(base, picture, strap, before=None):
    """The drawing `base` with the strap a held thing hangs from (`strap`, `carried_zone`) as the original `picture` has
    it, where the base was drawn without it, for all that is asked for (`strapSentence`). MOSS draws the outfit from
    the base alone: a strap that is not there gets no place on the new clothes, and ends in the air wherever a caller
    lays the original's back. What the base still has of it stays as it is drawn there, beside the body it was drawn on.
    `before` (bool, or None): what lies before the strap, as found in the base: the hand it goes into, by that hand
    (`near_zone`) the arm too, for its far end (`far_zone`) the whole figure. Drawn without glove and sleeve, they are not
    quite where the original's are."""
    if strap is None:
        return base
    size, short = strap.size, min(strap.size)
    was, now = (cv2.GaussianBlur(np.asarray(image.convert("RGB").resize(size, Image.LANCZOS), np.float32), (0, 0),
                                 max(0.5, short * OFF_BLUR)) for image in (picture, base))
    alike = np.abs(was - now).max(-1) < BESIDE_ALIKE
    count, labels = cv2.connectedComponents(np.uint8(np.asarray(strap) > 127))
    lost = np.isin(labels, [piece for piece in range(1, count) if alike[labels == piece].mean() < STRAP_KEPT])
    if not lost.any():
        return base
    edge = Image.fromarray(np.uint8(_open(lost, before)) * 255).resize(base.size, Image.LANCZOS)
    return Image.composite(picture.convert("RGB").resize(base.size, Image.LANCZOS), base.convert("RGB"), edge)


def strap_rest(base, picture, strap, found, hand, figure):
    """Where the `base` shows the rest of that strap, over the body beyond the hand that holds it (L; None without any):
    the old clothes hid it, and drawn on the body it runs on to where it ends. MOSS takes a strap over what it dresses for
    clothing and leaves it out, whatever it is told, so a caller lays it over the new clothes from here. `picture`: the
    original; `strap`: `carried_zone`; the others (bool): what is found in the base as a strap (`outfit_zones.STRAP`), as
    a hand and as the figure. Only a piece in the strap's own colours counts: the base's suit has straps too."""
    if strap is None:
        return None
    size, strap = strap.size, np.asarray(strap) > 127
    was, now = (np.asarray(image.convert("RGB").resize(size, Image.LANCZOS), np.float32) for image in (picture, base))
    out = np.zeros(strap.shape, bool)
    for piece in beyond_hand(found, strap, hand, figure):
        if (np.abs(was[strap] - np.median(now[piece], 0)).max(-1) < BESIDE_ALIKE).mean() >= STRAP_COLOUR:
            out |= piece
    return Image.fromarray(np.uint8(_grown(out, OFF_BLUR)) * 255) if out.any() else None


def feet_zone(parts, pose=None, behind=None):
    """The feet (L) for MOSS's detail pass not to copy: shoes are outfit, and a foot it can copy stays as the base
    has it, whatever the instruction says. None without feet in the picture, or with a find too large to be feet."""
    feet = parts[FOOT] if pose is None else feet_of(parts[FOOT], pose)
    ground_rows = np.flatnonzero(parts["person"].any(1)) if "person" in parts else np.array([])
    if not feet.any() or ground_rows.size < 2:
        return None
    # Feet are at the figure's lower end: a "foot" found above its middle is something else.
    middle = (ground_rows[0] + ground_rows[-1]) // 2
    feet = feet.copy()
    feet[:middle] = False
    if not feet.any():
        return None
    grown = _grown(feet, FEET_GROW)
    if behind is not None:
        # a prop is kept out of what is grown around the feet, never out of the feet themselves: it lies under them too
        grown &= ~(np.asarray(behind.convert("RGBA").resize(feet.shape[::-1]))[..., 3] > 127)
    feet = feet | grown
    if not feet.any() or feet.mean() > FEET_MOST:
        return None
    return Image.fromarray(np.uint8(feet) * 255)


__all__ = ["BUILDS", "GROWN_ON", "LONG_HAIR", "TAKEN_OFF", "base_instruction", "beside_body", "body_of", "carried_zone", "far_zone",
           "feet_zone", "hair_reach", "kept", "named_parts", "near_zone", "outfit_instruction", "own_after", "own_parts", "source",
           "strap_back", "strap_parts", "strap_rest", "strap_shown"]
