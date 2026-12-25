# Engine worker protocol

An application (a client) runs one long-lived Python worker and talks to it with JSON Lines. "The app" below means
such a client; no client is part of this repository.

Start: `engine/.venv/bin/python engine/worker.py`, on Windows `engine\.venv\Scripts\python.exe engine\worker.py` (see On a
PC). Requests arrive on stdin, one JSON object per line. Events go to
stdout, one JSON object per line, flushed immediately. Human-readable logs go to stderr only (the app writes them to
its error log after sanitising). The worker never prints anything else on stdout.

## Folders and environment

`engine/aigc_engine/paths.py` is the one place that says where the engine keeps things. By default everything is where it
always was (`engine/models/`, `engine/.state/`). Environment variables, all optional, read when the worker starts:

| variable | effect |
|---|---|
| `AIGC_ENGINE_HOME` | Absolute folder that holds `models/` (including `models/loras`, `models/.download`) and `.state/` (the Hugging Face cache `hf-home`). The code, `versions.lock.json` and the Python environment stay where the code is. `model_presence.py` follows it when `--engine-dir` is not given. |
| `AIGC_MODEL_LOCK` | Path of the model lock file (default `/tmp/aigc-model.lock`, on Windows `aigc-model.lock` in the user's temporary folder); see Model lock. Not under the home: it excludes across the whole machine. |
| `AIGC_MODEL_LOCK_HELD` | Set by `tools/when-quiet.sh` (pid of the command): the lock is already held by a parent. |
| `AIGC_ENGINE_PYTHON` | Interpreter `gen.py` and `moss.py` re-run themselves on (default `engine/.venv/bin/python`, on Windows `engine\.venv\Scripts\python.exe`). |
| `AIGC_ENGINE_BACKEND` | `mlx` or `torch`. By itself MLX on a Mac and PyTorch anywhere else. |
| `AIGC_ENGINE_DEVICE` | PyTorch only: `cuda`, `cuda:1`, `mps`, `cpu`. By itself the graphics card with the most memory; graphics inside a processor only where there is no card; never the CPU. |
| `AIGC_ENGINE_DTYPE` | PyTorch only: `bfloat16`, `float16`, `float32`. By itself what the card computes well. |
| `AIGC_ENGINE_VRAM_GB` | PyTorch only: use no more of the card's memory than this. |

## Requests

Every request has a client-chosen string `id`, and may carry `texts` and `keep_prompt` (see Texts and Keeping the
words).

| cmd | fields | effect |
|---|---|---|
| `load` | `model`: `zit` \| `anima` \| `moss`, `quality` (bool), `loras` (optional) | Load that model (unloading any other first). Emits `loading`, then `loaded` or `error`. |
| `generate` | `model`, `quality`, `loras` (optional), `prompt`, `negative` (string, optional), `cfg` (number, optional), `width`, `height`, `count`, `seed` (int or null = random), `steps` (int or null = default), `output_dir`, `reference` (optional, MOSS), `image_strength` and `shift` (optional, MOSS edits) | Loads the model if needed, then makes `count` images. Jobs run one at a time in arrival order; a `generate` sent while one runs is queued by the worker. |
| `outpaint` | `image`, `output_dir` or `output`, `prompt`?, `steps`?, `seed`?, `lora_scale`?, `width`?, `height`?, `klein_dir`?, `lora_path`? | Fills the pure green area of a picture (FLUX.2 klein 4B with the outpaint LoRA); see Outpaint. Queued and cancelled like `generate`. |
| `list_loras` | | Emits `loras` immediately, including while a generate job is running. |
| `reshape` | `path`, `mask`, `joints`, `scale`, `output_dir`, `chest`?, `skin`?, `pieces`? | Makes a person taller or shorter (height, in editing a picture). Done at once, also while a generate job runs. Emits `reshaped`. |
| `select` | `path`, `points` (1 to 16 `[x, y, in]`, at least one in), `output_dir`, `pin` (optional, true with exactly one point) | Click selection: three masks around the points, small to large (SAM 3's tracker). With `pin` (a marker): what the one point means as the whole item (the one of the three the model scores best, but never a whole person, and one of somebody's shoes with the other) and as the whole person, each mask with `scope` `"thing"` or `"person"`, only those found. Runs next, after the job running now. Emits `selected`. |
| `joints` | `path`, `mask`? (a grey PNG as large as the picture, white where the person is) | The 17 body joints of the person in a picture (`models/pose`), to measure how it is built. Without a mask it looks at the whole picture. Done at once, also while a generate job runs. Emits `joints`. |
| `segment` | `path`, `phrases` (1 to 6 short English phrases), `output_dir` | Masks what each phrase names (SAM 3, `models/sam3`). Runs next, after the job running now. Emits `segmented`. |
| `smaller` | `path`, `part` (`chest`), `level` (1 to 3), `output_dir` | Makes a drawn person's bust smaller by moving the picture's own pixels; see Smaller. Runs next, after the job running now. Emits `reshaped`. |
| `cancel` | `target`: id of a `generate` or `outpaint` job | Running job: stops after the current step, emits `cancelled`. Queued job: removed, emits `cancelled`. |
| `unload` | | Frees the model. Emits `unloaded`. |
| `shutdown` | | Finishes nothing further and exits 0. |

`quality` and `cfg`/`negative` follow `gen.py -q`: anima uses Anima Aesthetic (30 steps, CFG default 4, negative
prompt used); moss uses the dmd8 LoRA (8 steps); zit ignores `quality`.

`loras` is a list of up to four `{name, scale}` objects. Each `name` is a unique string naming a local file stem,
with no leading dot, slash, backslash, or NUL. Each `scale` is a finite number from -2 to 2 inclusive. Omission is
equivalent to an empty list. A non-empty list requires `model: "moss"`. MOSS applies these LoRAs in request order
after the step LoRA (`turbo4` or `dmd8`). The list and its scales are part of the loaded model's identity, so
changes trigger a reload.

### Texts

Every sentence the engine itself adds to a request is listed in `engine/aigc_engine/texts.json`, which a client reads
from disk to show the defaults (as it reads LoRA sidecars):
`{"version": 1, "texts": [{"id", "group", "label", "text", "needed"?, "word"?}, ...]}`, in the order to show them. `id` is
camelCase (`[A-Za-z][A-Za-z0-9]{0,47}`), `label` a short English name, `group` one of `engineBase` (the body base of a
change of outfit and the sentences of its two steps), `engineParts` (hair, clothes, the new picture of a figure),
`enginePose` (pose change), `engineRepair` (wings, tail, long hair) and `engineAsk` (questions to the vision model). A
placeholder is `{lowercaseletters}` and is replaced as it stands; any other braces are plain text.

`texts` (feature `texts` in `ready.capabilities`) is an object `{id: string}`, each string at most 2000 characters,
used in place of the default sentences for that one request only. Unknown ids are ignored. Anything else than such an
object is a `bad_request`. An override that lacks a placeholder of its default is not used. An empty (or blank) string
leaves that text out, except where the entry has `needed: true` (a whole instruction, a question, a word or list a
sentence cannot do without): there the default is used. The engine puts the spaces between sentences itself, so a
sentence brings none at its ends; between the sentences of the body base it puts `sentenceJoin` (a space; `""` for
languages written without one). Words and joiners that go inside a sentence are entries too (labels beginning `Word:`
or `Kept:`, and `portraitBare`, `poseWithHand`), with whatever spaces and commas they need. Those that are no use to edit
by themselves have `word: true`: a client leaves them out of a list for its user, and sends them when its sentences are in
another language. Segmentation search words,
the default `negative` (the request's replaces it) and a LoRA's trigger (its sidecar) are not among the entries; the
request's `prompt` replaces the `outpaint` text.

### Keeping the words

`keep_prompt` (bool, default `true`; feature `keep_prompt` in `ready.capabilities`): with `false`, no file made for the
request holds any words of the client: the `prompt` and `negative` in the `aigc` metadata are `null`, also in
`<stem>.whole.png` and in an outpaint's picture. Instructions the engine words from the request's words or `texts` are
in `prompt` and so are left out too. All other parameters are written as ever. A value that is no boolean is a
`bad_request`.

### MOSS reference edits

MOSS `generate` accepts `reference: {"path": "/absolute/path/to/source.png", "edit_lora": "name"}`.
The image must be a readable PNG or JPEG. `edit_lora` is the local file stem of a LoRA whose sidecar has
`kind: "edit"` and an `edit_format` of `ai-toolkit`, `ai-toolkit (kv_cache off)`, `ai-toolkit (512 px vision)`, or `Moss-Image-Edit`.
The engine applies its `default_scale` and prepends the sidecar's trigger with a period and space.
Style LoRAs in `loras` apply after the edit LoRA. Setting `step_lora: true` in the edit sidecar applies the step
LoRA selected by `quality` before the edit LoRA. Edit LoRAs default to running without a step LoRA.

The engine scales the reference to the output's size and VAE-encodes it, so the output and the reference
have the same grid of tokens: the model places both by their distance from the middle, and a reference of
another size would line up with the output only around the middle (a reference twice the output's size
gives the middle half of it, twice as large). A reference of another shape is not stretched: it is scaled
to cover the output's size and cut to it around the middle. Each omitted or null output dimension defaults
to the corresponding dimension of the reference scaled to approximately 1 MiPx with sides rounded to
multiples of 16. Explicit dimensions must be positive multiples of 16. CFG uses an empty negative prompt
with the same references.
`steps`, `cfg`, and `shift` take request values first, then sidecar values when present. With both omitted,
steps default to the step LoRA's usual count or 50, CFG defaults to 3.0, and sampling uses the native MOSS
schedule. An explicit positive shift uses the ComfyUI AuraFlow/SD3 flow shift with the normal Euler schedule.

The two ai-toolkit layouts also pass the reference to the text encoder through the Qwen3.5 vision tower.
`image_strength` ranges from 0 to 100 and defaults to 1. It weights attention to the vision tokens. Zero
omits the vision prefix and leaves the reference latents active. Vision conditioning requires
`engine/models/q8-vision/model.safetensors`, produced by `engine/tools_vision_extract.py`.
An unreadable reference returns `bad_request`. Missing vision weights return `model_missing` when vision
conditioning is enabled. A missing LoRA, a style LoRA supplied as `edit_lora`, or an unsupported edit format
returns `bad_lora`.

`redraw_from` (integer 1 to 8, MOSS reference edits without `start_image`) starts the edit from the reference itself,
noised to that step's level, so only the later steps redraw it: a smaller change the later it starts. The chest levels of editing a picture
use it (of 4 steps: 3 light, 2 medium, 1 nearly the whole change).

### Paste-back (editing a picture)

`paste_back: true` on a reference edit without `start_image` keeps the reference's own pixels wherever the edit did not
really change the picture. An original larger than the edit keeps its resolution: the PNG is the part of the
original the model saw, at the original's size, with the edit scaled up and pasted only where it changed. Both are compared at 1/8 size (so a texture redrawn a little differently is not a change);
places differing by more than 18 of 255 on average are taken from the edit, grown and feathered. When more than 60% of
the picture changed the edit is kept whole. The PNG holds the pasted-back picture; the edit as the model drew it is
written beside it as `<stem>.whole.png`, so replacing the whole picture needs no second run. The `image` event and the PNG metadata carry
`paste_back: {changed, whole}` (`changed` is the share taken from the edit, 0 to 1); the event adds `whole_path`.
With `paste_back: true`, `paste_people` (absolute path of a PNG mask) gives the people as the user corrected them,
used instead of the people the segmentation part finds: MOSS takes the edit only there, Qwen draws in a box around
them. `paste_back` is for an edit of the whole picture by words, whose place is not known beforehand; an edit whose
place is known is a region edit (below).
`paste_follow: true` (with `paste_back: true`; not with `paste_people` or `edit_model`) is for a character on a flat
colour (a game portrait), where there is no background to read the edit's shift from. One rule for either editor: a
figure the edit redrew as a whole (a whole new outfit) is taken whole, as an `edit_model: "qwen"` edit is: the new
figure with the reference's props, and nothing of the old figure beside it (this needs the segmentation part).
Otherwise the edit is moved into place along the reference's own outlines, and only solid changes are taken, grown
out to their full extent (a difference as thin as an outline drawn a little off is none). An outfit, MOSS or Qwen, is drawn by one model in one pass:
no field hides a part of the reference from the edit or has another model draw a base layer first.
Qwen draws at the request's size: up to about a megapixel as ever, above it on the model's own grid of that size (at the most about 2.3 megapixels, 6 to 8 minutes, 15 GB). The finer drawing, in the request's shape, is what is pasted back; the `.whole.png` and the image the app gets stay at the request's size. Where a drawing is scaled up onto a larger original (paste-back's one scale), it goes through waifu2x swin_unet v3 ("art", 2x, no denoise; weights in `models/waifu2x-swin-unet-v3/art/scale2x.pth`) as often as it takes to be larger, then LANCZOS to the exact size; a drawing as large as the original, or short of it by under 10%, is only resized, and without the weights every scale is plain LANCZOS. It is loaded for that step, runs on MPS inside the job's model-lock turn and is freed after. No request or reply field changes.

`full_size: true` (a reference edit of the whole picture without `paste_back`, `start_image`, `local`, `people` or
`inpaint`; feature `full_size` in `ready.capabilities`) gives the drawing as the model made it, enlarged to the size of
the part of the reference it shows (the same one scale as paste-back's: waifu2x, then LANCZOS; a Qwen drawing finer than
the request is the one enlarged), then moved as one piece (one shift, one even scale, read from what the drawing kept)
back onto the reference's place: the MOSS edit LoRA draws the whole about 2% zoomed. Nothing of the reference is pasted in. For a client that shows the whole drawing and
needs it at the original's resolution (a game portrait rebuilt from the picture).

### Region edits (markers, selections, people)

The place to change is decided before drawing; the edit model is given only the box around it, draws there, and the
drawing is put back into the reference at the reference's resolution. Nothing of a whole edit exists, so there is no
`paste_back` and no `.whole.png`.

`local` (not with `paste_back`, `start_image`, `refine` or `inpaint`) is the region: the absolute path of a PNG mask
(white: what the prompt points at), drawn by the request's `prompt`; or a list of one to eight `{mask, prompt}`
(markers, each with its own sentence), drawn one after another into one picture, each on the result of the one before.
A region is where to look, not a hard edge: it is grown a little (more for a small one) so the model can draw the
thing whole, the latents further out are held to the reference's own and let go from the region outwards as the
noise falls (a place of weight w in the steps that start with less noise than w), and the drawing is put back only
where it was let go: whole where early, less where late; where it was held to the end the pixels are the
reference's exactly. Faces the region does not point at (most of
the region on the face, or most of the face in the region) are found (SAM 3) and never drawn, with their glasses.

`regrow: true` (redraw in a larger box; only with `local` and `edit_model: "qwen"`, otherwise a `bad_request`; off when absent or
`false`): what the sentence asks for may be larger than the box around the region (stockings from a dab on a thigh),
and the drawing is then eased out where it ran into a cut edge of its box, a patch that fades away. With `regrow`, a
region whose drawing still differs from the reference in the ramp towards a cut edge (2% of that ramp or more, at a
coarse look) is drawn once more, in the box grown by one and a half of its own side towards each such edge, within the picture (and to the picture's
edge when less than half of that would be left to it), and only that second drawing is put back. One more drawing a region at most, each as long as the first; a region that
stayed within its box is drawn once, as without `regrow`. `progress` events of a second drawing carry `regrow: true`,
and from the moment it starts `steps` is larger by one drawing's steps (`step` goes on counting, so it never goes
back). The `image` event and the PNG metadata carry `regrown`: how many regions were drawn a second time (absent
when none).

`people: true`, or `people` an absolute mask path (the people meant: one of several, or as the user corrected them),
draws the people with a little room around them; the other people are kept. `keep_faces: true` also keeps faces,
glasses, hair (the hair not where it lies over the clothes) and what is worn on the head (a pin, a ribbon, an
earring, a hat: SAM 3 "hair ornament" and "headwear" next to the face or hair). `also` (absolute mask path) is drawn with the people:
the band a person made shorter left bare. Both need part `moss/segment` (`error` `model_missing` without it); the
segmentation model is released before the edit model draws, and another loaded model is unloaded before it loads.

Before it is put back, a drawing is brought into the reference's colours (read where it was held to the reference),
and the reference's fine detail goes back where the drawing kept its shapes. Around what the edit is of (around the
people; around a `local` region) the drawing is taken only where it changed the reference; elsewhere the pixels are
the reference's own.

Progress of a `local` list counts `step` of `steps` over all its parts and adds `part` of `parts`. The `image` event
and the PNG metadata carry `local: true` (and `regions` for more than one) or `people: true` with `keep_faces`.
An empty region, one too small to draw, nobody found, or nothing of the people left to draw is a `bad_request`.

The head in an edit by words (`people` without `keep_faces: true`; `paste_back: true` without `paste_follow` or
`refine`, when part `moss/segment` is there): an edit model handed a head redraws it, softer and a little another
face, and small things in the hair are gone, whether the words asked for that or not. So with part `qwen/edit`
installed (whichever model draws) the engine first asks that model's Qwen3-VL, with the picture, whether the
instruction asks to change the face (features, expression, make-up, glasses) and whether it asks to change the hair
or what is worn on the head; a few seconds, everything else unloaded first. "Keep the hair ornament" and "leave the hairpin", in any language, count as
not asking; a reply that cannot be read keeps nothing. What it does not ask to change keeps the reference's pixels:
- in a `people` edit it is never drawn, as with `keep_faces: true`. A face kept while the hair changes is kept below
  the brow only (a fringe, a brim comes over the forehead). When the head is all there is of the person (a close
  portrait), nothing is kept.
- in a `paste_back` edit it is never taken from the drawing, person by person: only for a person whose head the
  drawing shows where it was (not after another pose or framing), the face only where the drawing still shows a face
  (not under a new brim or a hand), the hair only where it lies over no clothes, old or new. Not when the drawing is
  kept whole (more than 60% changed), nor for a whole new outfit on the reference's flat ground.
What is worn on the head is what SAM 3 finds as "hair ornament" or "headwear" next to the face or the hair on the head,
unless it lies on the clothes (a hood down on the shoulders, a bow at the collar). The `image` event and the PNG
metadata carry `head_kept`, a list of `"face"`, `"hair"`: what kept the reference's pixels in this picture (absent
when nothing did). Without part `qwen/edit` nothing is asked and nothing is kept, as before.

`inpaint` (absolute path of a PNG mask; not with `paste_back`, `start_image`, `redraw_from` or `refine`) is redraw selection:
the region is drawn anew by the prompt with plain MOSS on the 4-step LoRA (the reference's edit LoRA, its trigger and
the vision weights unused; `loras` apply). The region's box, grown by its own size each way and to at least half the picture's sides (512 px at most), is drawn at about a megapixel, the
latents outside the mask held to the reference's own, and put back feathered at the reference's resolution. The image
event carries `reference` and `inpaint: true`, no `edit_lora` or `paste_back`. An empty region is a `bad_request`.
A list of up to 8 `{mask, prompt}` instead of the path (marker edits, redraw) draws each region anew by its own prompt, one
after another on the picture as the one before left it; the image event then carries `regions`.
`edit_model: "qwen"` (on a reference edit; not with `loras`, `start_image`, `redraw_from`, `refine` or `inpaint`) draws
the edit with Qwen-Image-2.1-Turbo, 8 steps at 8 bits (part `qwen/edit`; the optional enlarging of its drawing is part `qwen/upscale`, a GitHub release zip pinned by URL, size and SHA-256 of which only `scale2x.pth` is unpacked), instead of the
reference's edit LoRA, whose trigger, steps, CFG and vision weights are unused. It is built per picture in phases (the
text encoder dropped before the transformer runs), so nothing stays loaded. With `paste_back`, the people
(SAM 3 "person" in the reference and in the edit) are taken from the edit whole and as drawn,
without the original's detail put back; the rest stays the reference. The edit is first moved into the reference's place
by the shift read from places that have structure in the reference and show the same once moved (a prop, a background);
flat colour and what the edit redrew tell nothing, so a character on one colour is not moved, bent or stretched (a new
shoe next to the picture's bottom edge stays as drawn). On a flat ground (a character on one colour, as
the app's still is), the edit's ground is first shifted to the original's, and where the edit drew the people again as a
whole (at least 30% of their region differs by a coarse look: a new outfit) all of that region is taken as drawn, hair
included and nothing of the old clothes' outline kept, except the faces, which stay the original's unless the edit
changed them; nothing is taken outside it, so a prop beside the figure keeps the original's pixels. Events name the model `moss` and the version `qwen-image-2.1-turbo-q8`; the image event carries
`reference` and `edit_model: "qwen"`, no `edit_lora`.

A whole outfit drawn on a body base (`reference.outfit` with `make: "base"`): the image event's `outfit_base` says how the base was
made, `build` as asked for. With `build: "auto"` the base's legs are made as thick as the original shows them bare, by at most
22 %; `outfit_base.legs` then gives the factors, `{"thigh": 0.8, "calf": 1.0}`. It is absent when nothing was changed: no bare
leg to measure by, or legs that were already right.
With `build: "auto"` and the figure's joints found, the base is drawn over the body as it was measured on the original (widths of
the limbs, the trunk's outline as one plain shape), so it has the figure's own build; the event's `outfit_base.measured` is then
`true`, and absent when the base was drawn from the picture alone. The body is held to that for the first step, hands, bare skin and
the strap a held thing hangs from for longer. `reference.outfit.grown` (feature `base_grown` in
`ready.capabilities`; with `make: "base"`; a list of `wings` and `tail`) names what
grows on the figure and is no clothing: it is looked for in the original and put back on the base, and where the old clothes hid its
root, that is drawn on in a second pass (once more the time of a drawing). A client leaves it out when it does not know.

`let_go` (on a reference edit with `edit_model: "qwen"`; feature `let_go` in `ready.capabilities`; not with `paste_back`,
`full_size`, `local`, `people`, `inpaint`, `refine`, `start_image`, `redraw_from` or `reference.outfit`) is for a client
that decides itself where the model may draw, and puts the drawing back itself. The reference is the picture drawn on, as
the client has cut it out; the engine looks for no region, crops nothing, pastes nothing back and changes no colours.
- An absolute path of a picture of the reference's size (read as grey) says how early each place is let go: white from
  the first step, black never (it is held to the reference to the end), grey once the noise is below that share. Several
  places that do not touch are fine; a soft edge of some 60 px of a megapixel drawing meets the reference best. A picture
  of another size, or all black, is a `bad_request`.
- `true` lets all of it go: with a small `width` and `height` a quick draft, to learn where something will be drawn.

`width` and `height` (both required) are the size it is drawn at, each to the nearest 32 px on the grid the reference is
seen on: at least 256 a side, from 512 × 512 to 1504 × 1504 pixels together. `reference.extra` may give up to
three pictures: the model then sees these and not the reference ("the first picture" in the prompt is the first of them),
so that they can show what the picture drawn on no longer has, as an arm that is to be drawn in a new pose.
One request is one drawing with one prompt. The image event carries the drawing as the model made it at `width` ×
`height`, and `let_go: true`; what was held comes back through the model's decoder, so a client keeps its own pixels
there. The same request with the same `seed` draws the same picture; progress and `cancel` are as for any job.

`change` (on a reference edit with `edit_model: "qwen"`; feature `change` in `ready.capabilities`; not with `let_go`, any field
`let_go` excludes, `reference.outfit` or `reference.extra`) draws the pose, the clothes or the hair of a figure on a flat ground
anew, each by words of its own, and leaves everything else as it is: an object with at least one of the first three.

| field | meaning |
|---|---|
| `pose` | how she holds her arms, in the user's words ("raise her right hand and wave") |
| `clothes` | all she wears: what the words leave out (a hat, gloves) she no longer has; what ties her hair is no clothes |
| `hair` | the hairstyle, its colour and what ties it |
| `cover` | absolute path of a picture of the reference's size (read as grey, white = covered): where the client lays pictures of its own over the result, as a game does with the expressions of a face |
| `moves` | the same, of where those pictures differ from each other |
| `whole` | `true`, without `cover` and `moves`: a new picture of her by all the words at once, her face drawn too |
| `body` | what grows on her, comma separated (`demon horns, wings`), so that it is not taken for clothes or hair; without `whole` only with feature `change_body` |

- The picture that comes back has the reference's size and, wherever the change does not reach, its very pixels; a ground that
  is a little off from place to place, as a model draws it, comes back in one colour. The engine words the instructions
  itself; `prompt` is only written into the file. The pose is changed first, the hair last.
- `pose`: a draft of the whole tells which arms moved; only where an arm was and where it is now is drawn (at about a
  megapixel for each such place) and put back. An arm that stays keeps what it holds; what a hand that moves away held goes
  with it. Nothing is drawn on `cover` but where an arm was, or comes, in front of it. An arm the words
  leave where it is and the draft leaves out is the reference's own. A draft that shows a third hand, leaves out one that the
  words move and do not put out of sight, or leaves one on her weapon though they move both, is drawn again, from `seed` + 1000
  and then + 2000, the first being taken when none is better; the `seed` told stays the first one's, and the same request draws
  the same picture.
- `clothes` and `hair`: one drawing of all of it, held to the picture; the hair takes a small draft first, which tells its new
  colour, and hair from clothes of the same colour. The face is never drawn, `moves` neither: hair that crosses it keeps its shape
  and its lines and changes only its colour. Where what
  she wears hides how she is built (hardly anything of her legs shows, as under a long skirt), she is drawn in a plain suit
  first and the new clothes over that: one drawing more, or two when the first leaves some of the skirt on her (left again, there
  is no plain suit); for `whole` too.
- Ears and horns that `body` names stay as the reference shows them when the hair changes. Where the client's own pictures raise or
  lower them (a patch of `moves` at them that is not at her face), the result covers those: what they uncover is her old hair.
- The image event carries `change`, by part. `pose`: `{"whole": false, "arms": ["left"], "places": 1}`, `arms` being the figure's
  own left and right, `places` how many were drawn. `clothes`: `{"whole": false}`. `hair`: `{"whole": false, "table": [[r, g, b], …]}`, the new
  colour of the hair by its old lightness (0.299 R + 0.587 G + 0.114 B, 256 of them), null when the colour stayed.
- Beside the result, their paths in `change`: `over`, written when something was changed on `cover` outside `moves` (or at such ears): the client
  must lay the result over its own pictures where it is white (other hair or clothes) or 224 (a new arm, to its outline, not
  what shows between the fingers); 128 is where an old arm was taken off them, 160 the same with other hair or clothes there
  now, black elsewhere. `tint`, written with a `table`: how much of each pixel is hair that changed only its colour; the
  client gives its pictures the new colour there by the table.
- `{"whole": true}` for a part: all of the picture was drawn, and the client treats it as any drawing of the whole. For the
  pose when the draft changed more than the arms (she sits down, turns her head), or changed nothing, or the figure's joints
  were not found: the result is then laid on the reference by the head when that can be told, and is drawn last, from the
  picture with the other parts changed, which `before` is the path of (when there were any). For the clothes and the hair
  when none are found on the picture.
- With `whole` there is one drawing (or up to three, see above), at up to 2.2 megapixels, laid at the reference's size; a weapon no word asks for is not in
  it, and who sat on it stands. A figure that is to stand is drawn on a picture as high as she stands, by the lengths of her
  bones when she sits in the reference: one much higher (a weapon upright beside her) made her too tall. Where one who sat
  there came out with too small a head for her body, her head is made larger, the rest staying as drawn. Drawn from the plain suit, she keeps its trunk unless the words say how she holds her
  legs, and what stood beside her is left out unless a weapon is asked for. `change` then has `{"whole": true}` for each part and `face`: `{"scale": 1.0, "x": -3.5, "y": 12.0}`,
  how the client lays the picture so that her face is where the reference has it, and as large (a point p of the picture goes to
  scale * p + (x, y), in pixels), by her eyes and her chin; null when a face is not found on both.
- Wings or a tail of `body` that end in the air in what was drawn, since in the reference her clothes, her arm or her weapon hid how
  they grow out of her, are joined to her by one drawing more, whatever was changed; it changes nothing but that place, is not
  kept when they end in the air still, and is not made where it could not join them.
- `progress` counts all drawings together, with `part` and `parts`; a pose reckons with one draft and one place until
  its draft is there, and nothing with the drawing that joins her wings, so `steps` may grow.
- `width` and `height` may be left out: they are the size of a drawing of the whole. Needs the edit model, the segmentation
  model and `models/pose/rtmpose-l.onnx` (`model_missing`). A reference that is no figure on a flat ground, or a `cover` or `moves` of
  another size, is a `bad_request`.

### Outpaint (painting beyond the picture)

`image` (absolute path of a PNG or JPEG) is the picture whose area to fill is pure green `(0, 255, 0)`; the model
draws the green and keeps the rest. The job is one `mflux` `Flux2KleinEdit` call with the checkpoint as it is and the
outpaint LoRA baked in.

| field | meaning |
|---|---|
| `image` | absolute path of the input picture (required) |
| `output_dir` or `output` | exactly one. `output_dir`: the PNG is `<output_dir>/<YYYYMMDD-HHMMSS>_flux2-klein-4b-outpaint.png` (`-2`, `-3` when it exists), the folder is created. `output`: absolute path ending in `.png`, written there (replacing a file), parent folders created. |
| `prompt` | string; absent, null or empty: the fixed outpaint prompt (the LoRA's own instruction plus "continue the scene past its edge, no seam") |
| `steps` | 1 to 50, default 4 |
| `seed` | integer, default 7; `null` is random |
| `lora_scale` | -2 to 2, default 1.1 |
| `width`, `height` | multiples of 16 from 16 to 4096; each defaults to the input's own side on the 16 px grid. The client chooses the size (about 1.5 MP in the input's shape); guidance is 1.0 |
| `klein_dir` | absolute folder holding the FLUX.2 klein 4B diffusers checkpoint (`model_index.json`, `scheduler`, `tokenizer`, `text_encoder`, `transformer`, `vae`); default `models/outpaint/klein` |
| `lora_path` | absolute path of `flux-outpaint-lora.safetensors`; default `models/outpaint/lora/flux-outpaint-lora.safetensors` |

The two weights parts (below) are checked before anything else: a folder that is not a complete checkpoint, or a LoRA
file that is missing or empty, is `error` `model_missing` at once, before the model lock is asked for and with nothing
built. A picture that cannot be read is `bad_request`.

The job runs like a one-image `generate`: it queues behind the jobs before it (`queued`, counted together with
`generate` jobs; an `id` a queued or running job already uses is `bad_request`), takes the model lock first (`waiting`
while another process has it; `cancel` ends the wait), and unloads any other model (the main model, the segmentation
and fill models) before it builds the pipeline, since memory holds one model (the pipeline is about 16 GB resident).
The pipeline stays loaded for the next `outpaint` with the same `klein_dir`, `lora_path` and `lora_scale`; any other
job (a `generate`, `load`, `segment`, `select`, `smaller`), `unload`, a yield to a waiting process and the exit free it first.
Events, in order: `loading` and `loaded` (`model` `"outpaint"`, `version` `"flux2-klein-4b-outpaint"`; a
`seconds` close to 0 when the pipeline was kept), `started` (`count` 1), `progress` per denoising step (as `generate`'s:
`index` 1, `count` 1, `step`, `steps`, `elapsed`, `eta`), `image`, `done`. `cancel` stops the job after the current step
and emits `cancelled`; no file is left.

`image` carries `id`, `index` 1, `path`, `seed`, `seconds`, `width`, `height`, `steps`, `model`, `version`,
`lora_scale` and `reference` (`{file, sha256}` of the input). The PNG has the `aigc` metadata chunk (`prompt`, `seed`,
`steps`, `cfg` 1.0, `reference`, ...). Existing clients ignore the `loading`, `loaded` and `image` events of a model
name they do not know.

Weights parts, in `model_presence.py` (`status` and `download`): `outpaint/klein` (`black-forest-labs/FLUX.2-klein-4B`,
18 files, 15.9 GB, into `models/outpaint/klein`) and `outpaint/lora` (`fal/flux-2-klein-4B-outpaint-lora`, 76 MB, into
`models/outpaint/lora`), both in the status group `outpaint`, at pinned Hugging Face revisions. A client whose weights
are elsewhere names them with `klein_dir` and `lora_path` and needs no copy.

### A client's own parts

`model_presence.py status` and `download` take `--parts FILE` (after the command): more LoRA parts, which the client
brings. A part from the file behaves like a built-in one of group `moss` (listed after the built-in ones, the same
progress and `ok` lines, retries that resume, cancel), and each file's size and SHA-256 are checked before anything is
installed. As for every part, `status` goes by sizes alone. Repositories are on Hugging Face, at the same host as the
built-in parts'. The file is only read, and the same file goes with `status` and `download`. It is UTF-8 JSON of at most
64 KB:

```json
{"version": 1, "parts": [{"id": "moss/<name>", "label": "<shown name>", "repo": "<owner>/<name>",
  "revision": "<40 hex>", "files": [{"path": "models/loras/<file>.safetensors", "size": 1,
  "name": "<path in the repository>", "sha256": "<64 hex>"}]}]}
```

No other keys, and none left out. At most 20 parts of 1 to 4 files. `id` matches `^moss/[a-z0-9-]{1,40}$`, is not
built in and is given once. `label` is one line of at most 100 characters. `revision` and `sha256` are lower case.
`size` is a positive integer. `path` is a file directly in `models/loras/`, given once, ignoring case, and not a
built-in part's. `name` is a relative path, given once in its part. No file name (in `path` or `name`) starts with a
dot, hyphen or space, ends with a dot or space, contains `..`, a control character or one of `<>:"|?*[\`, or is a
Windows device name. Anything else refuses the whole file, with exit code 2 and one line: `{"ok": false, "error":
"parts file: ..."}`, from `download` with `part` (the first one asked for).

### Matte model part

`matte/anime-seg` (status group `matte`): anime-seg's `isnetis.onnx` (`skytnt/anime-seg`, 176 069 933 bytes, SHA-256
`f15622d8...6e99` in `versions.lock.json`), into `models/matte/`. `status` and `download` cover it. The engine has no
command that runs it yet.

### Reshape (height)

`path` is the picture, `mask` a PNG of the person (white on the person, any size; Vision person segmentation),
`joints` maps Vision body-pose joint names to `[x, y, ...]` in the picture's pixels with y from the top (needs
`neck_1_joint`, `left_upLeg_joint`/`right_upLeg_joint`/`root`, and a foot joint), `scale` from -0.15 to 0.15 the change
as a share of the person's height. The person is warped vertically: feet fixed, head moved without changing shape,
legs taking 70% of the change and the torso 30%. A shorter person's old outline is filled: by Big-LaMa when part
`moss/fill` is installed (`models/lama/big-lama.safetensors`; the app then needs no edit-model repair), else smoothly
from the background around it. `reshaped` carries `path`, `width`, `height` and `bare_path`: null when taller, else a mask PNG of the band filled
in, for the repair by the edit model (`also` of a people edit, or a `local` region). The PNG metadata holds `{version: "reshape", reshape, filled, reference, width,
height, created}`, `filled` "lama" or null. A missing joint, a person not upright or an out-of-range scale returns `bad_request`.
An optional `chest` (1 to 3) first pulls the breasts in by that level (chest smaller, which no edit model does), placed
from `left_shoulder_1_joint` and `right_shoulder_1_joint`; with `scale` 0 only that is done and the joints the height
needs are not. It is two pinches placed from pose joints, which also warp what is in front of the chest: a client that
only wants a smaller chest uses `smaller` (below), which finds the bust itself. A shorter person's old outline now counts every faint pixel of the mask, grown by about 1.5% of the
picture, so loose hair leaves no ghost.
An optional `skin` `{skin, face, match?, shift?}` recolours the body's skin first (body skin tone only): `skin` and `face` are
mask PNGs, the body is the skin mask without the face grown by 2% of the picture. `match` (default true) moves the
body's median LAB colour to the face's (lightness fully, colour half way, since blush reddens a face); `shift` (-5 to
5) then makes it lighter (> 0) or darker by 3 L* a step. With `scale` 0 and no `chest`, `joints` may be empty.
An optional `pieces` (up to 4 mask PNGs, such as SAM 3's `halo`) adds to the person each blob that sits above the neck,
over the head's columns and no more than a fifth of the person's height above its top, so it moves with the head; the
others are ignored.

### Smaller (chest reduction)

`path` is the picture, `part` what becomes smaller (`chest` is the only one), `level` 1 to 3. Nothing is redrawn: the
picture's own pixels are moved (`aigc_engine/bust.py`), so the levels are graded by construction, and pixels that do
not move come back as they were. It needs part `moss/segment` (`error` `model_missing` without it) and takes the model
lock; the edit model is not used.

- What is found, by SAM 3 at a low threshold (a shirt under a coat scores 0.2 to 0.3 as a chest): the best `chest`
  and the best `breasts`, together when they are of the same place; `face` (its width is the unit of length), `neck`
  (the body's upright line; the face's middle without one), `person`, `weapon` and `hand` (what is held), `sleeve`,
  `arm` and `shoulder`. Ten phrases, about 2 s each on an M2 Max.
- The bust without the arms found over it is narrowed about the body's line as one piece: level 1, 2, 3 moves each
  place 6%, 12%, 18% of its distance from the line towards it (no more than a quarter of the face's width), less over
  the top third of the bust, where it joins the shoulders. The line is clamped into the bust, so a bust seen from the
  side moves on its far side only.
- Around the new outline the picture is drawn out to follow: the person for four times the move, an arm and what is
  behind the person only next to the bust (the move and 0.25 or 0.12 of the face's width), never to less than 0.15 of
  its width (the slopes are widened, then the move is made smaller).
- What is held stays where it is, and the bust moves less next to it. A side of the bust whose outline lies against
  what is held does not move at all: a bust between a weapon and the body's line is left as it is.

`reshaped` carries `part`, `level`, `found`, `path`, `moved`, `box`, `width` and `height`. `found` is false when the
picture shows no face or no chest (or a chest that is on nobody); `moved` is how far the bust's outline moved at most,
in pixels, and `box` `[left, top, right, bottom]` the pixels that changed. With `found` false, or with `moved` 0
(nothing can move), `path` and `box` are null and no file is written; that is no `error`. The PNG metadata holds
`{version: "smaller", part, level, moved, box, reference, width, height, created}`. A wrong part or level returns
`bad_request`.

Waist, hips and weight have no command: SAM 3 finds no `hips` on drawn people and a `waist` only now and then (0.23
to 0.76 on five official portraits), so there is nothing to place the move by.

### Segment (masks for editing a picture)

`segmented` carries `masks`: one `{phrase, path, share}` per phrase, `path` a mask PNG in `output_dir` and `share` the
part of the picture it covers. The model loads on first use and stays beside the loaded model; without it the reply is
`error` `model_missing`. `select` takes points in the picture's pixels; `in` false leaves that spot out. The picture's
image features are kept while the same file (path, modification time and size) is asked again, so a further click
takes about 0.1 s. The app asks for `person` (height), `skin` and `face` (body skin tone) and `clothes` (clothes change).

## Handshake

The `ready` event is the engine's first line and says what it speaks:

- `protocol_version`: integer, `1` now. It goes up only when a request or event changes in a way a client written for the
  older number cannot ignore (a field changing meaning, a command removed, an event a client must answer). A new optional
  request field, a new event or a new field on an event never changes it.
- `capabilities`: the command names this worker accepts (`load`, `generate`, `list_loras`, `reshape`, `joints`, `segment`,
  `select`, `smaller`, `cancel`, `unload`, `shutdown`, `outpaint`; a later engine may add more), followed by the request
  features that are no command (none at present); an engine that does not list one answers its fields with
  `bad_request`. A client that needs a command or a feature checks it here instead of sending it and waiting for
  `bad_request`.
- `backend`: what the models run on. `"mlx"` on a Mac. With PyTorch: `"cuda"` (NVIDIA), `"rocm"` (AMD), or `"none"` when
  there is no graphics card it can use; `"mps"` and `"cpu"` only when asked for by `AIGC_ENGINE_DEVICE`.
- `device`, `device_memory` (with PyTorch): the card's name and its memory in bytes (null where it cannot be told). With
  `"none"`, `device` is null and `device_error` says in English what PyTorch did not find, or that the card had no memory
  left when the worker started (the next job asks it again).
- `mflux_version`: null on a PC.

A client must ignore fields and events it does not know: read the fields it needs by name from the JSON object and drop
an event whose name it has no case for. Then the fields above and the `waiting` event below change nothing for it.

## Model lock

Memory holds one model at a time, also across processes (another worker, `gen.py`, ComfyUI, a test). The worker takes an
exclusive `flock` on the machine-wide lock file `/tmp/aigc-model.lock` (`AIGC_MODEL_LOCK` moves it; it is not under
`AIGC_ENGINE_HOME`) before it loads anything, and keeps it for as long as a model is loaded: the main model, the
segmentation model, the fill model or the outpaint pipeline. It lets go when the job that loaded nothing that stays (an edit that builds its
model per picture, a failed load) is over, on `unload`, and at exit.

- The lock is taken at the start of `load`, `generate`, `outpaint`, `segment`, `select` and `smaller`, before the first model is loaded. While
  another holder has it the worker emits `waiting` with the job's `id` at once, then every 5 s, and goes on when the lock
  is free: `resumed` at once, then `loading`, `started` and so on as usual (finding the zones comes before `loading`
  and can take minutes). `cancel` of that `generate` job ends the wait: `cancelled`
  comes within a fraction of a second and nothing was loaded. A `load`, `segment`, `select` or `smaller` waiting for the lock can
  only be ended by `shutdown`, as `cancel` only knows generate jobs.
- An idle holder yields to a waiter. A worker may hold the lock for a long time (the app keeps its model loaded), so a
  waiting process (a worker's `acquire`, in a second client, or `tools/when-quiet.sh`) keeps a marker file `<lock>.wanted` holding its pid and
  touches it about every second; it removes it when it has the lock, is cancelled or exits. A worker that holds the lock,
  has no job running or queued, and sees a marker that is under 5 s old, names another live process and is not its own,
  unloads everything (model, segmentation, fill, outpaint pipeline) and releases the lock, checking about once a second. It emits
  `unloaded` with `reason: "yielded"` and no `id`; nobody asked for it. A running or queued job is never interrupted:
  the worker yields only when its queue is empty. Its next `generate` loads the model again and, like any job, waits for
  the lock if someone else has it by then. A worker that just yielded and has no job does not wait for the lock, so two
  idle workers never take it from each other; only a job asks for it. A marker of a dead process or an old one is
  ignored and removed. An inherited lock (`AIGC_MODEL_LOCK_HELD`) is never yielded. `tools/when-quiet.sh` keeps the same
  marker (its own pid) while it waits in lockf, so a script job makes an idle worker yield too; it removes the marker once
  it has the lock.
- `reshape` runs beside a job and never waits: when another process holds the lock it fills a shorter person's outline
  smoothly instead of with the fill model.
- `tools/when-quiet.sh` takes the same lock with lockf(1), which is BSD `flock` locking, so the script and the worker
  exclude each other (checked both ways). lockf removes the lock file when it finishes, so the worker compares the
  file it locked with the path and opens again when it was replaced.
- Callers of `tools/when-quiet.sh` are served in the order they came: each keeps a ticket `<lock>.queue/<number>` (its pid and
  start time), only the oldest live one waits at the lock, and the ticket of a process that is gone is dropped. Workers
  take no ticket and compete for the lock with the caller in front.
- A command run by `when-quiet.sh` already holds the lock: lockf's child inherits the locked descriptor, and a second
  `flock` from inside it would wait for its own parent for ever. The script therefore exports
  `AIGC_MODEL_LOCK_HELD=<pid of the command>`. A worker that finds that variable naming a running process treats the
  lock as held for its whole life and never takes or releases it (no `waiting`). A stale value (process gone) is
  ignored. Anything else that holds the lock around a worker, whatever tool it uses, sets the same variable.

## On a PC

Windows, with an NVIDIA or AMD card. The requests, events and model files are the same as on the Mac; the models run on
PyTorch (`aigc_engine/pytorch/`), each written after the Mac's and compared with it on small random models. Tried
on Windows Server 2025 with an NVIDIA L4 (24 GB, and held to 6 GB): drawing, LoRAs, edits, redrawing and selecting with
MOSS, Qwen and SAM 3. **Not yet tried: any AMD card; outpainting, Z-Image and Anima on a real card; and what was added after that trial: the
installer's `--json`, its checks and its rebuilding of an environment, and the errors `oom` and `no_device`.** With 16 GB of
memory and a page file of 1 GB the card was out of memory at 11 of its 24 GB (the engine made room and went on), with
32 GB it was not: Windows backs what is on the card with memory and page file, so leave the page file to Windows.

- Install with `tools\install.cmd` (Python 3.12, 64 bit). It looks which card there is and takes the PyTorch build for it;
  `--dry-run` only says which, `--json` is for an application (below). `engine\.venv\Scripts\python.exe -m aigc_engine.pytorch.check`, run in `engine`, tells
  whether the card computes.
- A model that does not fit on the card runs from the computer's memory a block at a time, slower. Models stay on the card
  beside each other, and make room when another needs it; on the Mac the worker unloads one before it loads another.
- The model lock is a locked byte of the lock file, not a `flock`; `<lock>.wanted` and `AIGC_MODEL_LOCK_HELD` are the same.
  There is no `when-quiet.sh`: `gen.py` takes the lock itself.
- Windows cannot ask a process to stop. End the worker with `shutdown` or by closing its standard input. Start
  `model_presence.py download` with `--stop-with-stdin` and close its standard input to cancel: it then removes what it had
  downloaded so far, as on SIGTERM. A download that is simply killed takes its helpers with it and leaves that folder for the
  next download to remove.
- Windows does not replace a folder whose files are open. Updating a model that is loaded ends in an error that says so, and
  the old one stays.
- Describing a picture with Claude Code, Codex or Antigravity needs the program itself (`.exe`) on the PATH. What npm puts
  there is a `.cmd`, which would read its arguments anew, and counts as not installed.
- `model_update/` (switching between engine versions) is the Mac's only, and needs the engine's Git repository. In an
  engine unpacked from a package (`tools/pack.py`) each of its app commands (`--jsonl`) answers with one `error` line
  that says so and exits with code 1; a newer package is how such an engine is updated.

### Installing from an application

`tools/install_pc.py --json [--dry-run] [--pip-cache DIR]`, run with a Python 3.12 of 64 bits, is not the worker's protocol: it writes one
JSON object per line to standard output until it is over. What pip and the other programs say goes to standard error.
`--pip-cache` is the folder of pip's downloads (several GB, free to delete afterwards); without it they stay in the
user's own pip cache, since the user's pip settings are not read.

| event | fields |
|---|---|
| `plan` | `build`, `card` (null when `--build` named the build), `vendor` (`nvidia`, `amd`, `cpu`), `vram_bytes` (null where it cannot be told), `driver` (string or null), `requirement`, `index`, `notes`: `vram_slow` (the card has under 11 GB), `amd_untested` |
| `step` | `step`: `venv`, `requirements`, `pytorch`, `check`; each as it begins. A finished environment is only checked again, as long as it still fits (below) |
| `refused` | `code`, `message`, and with some codes `need` and `have`; nothing was changed |
| `failed` | `step` (also `plan` and `python` before the first), `message` (the last words of the program that failed) |
| `ready` | `python`: the environment's Python |

It ends with exit code 0 after `ready` (with `--dry-run`: after `plan`) and 1 after `refused` or `failed`. The codes of
`refused`, in the order they are looked for:

| code | the PC | `need`, `have` |
|---|---|---|
| `unsupported` | is not 64-bit x64 Windows | |
| `path_long` | has the engine's folder at a path of more than 90 characters | characters |
| `no_card` | has no NVIDIA or AMD card | |
| `driver_missing` | has such a card without its maker's driver | |
| `driver_old` | has a driver too old for the card's PyTorch | NVIDIA's version numbers, as strings |
| `vram_low` | has a card with under 5.5 GB of its own | bytes |
| `busy` | has another installation of this engine under way (not looked for with `--dry-run`) | |

Card memory is `nvidia-smi`'s `memory.total`, else what the display driver recorded in the registry
(`HardwareInformation.qwMemorySize`); memory that cannot be told refuses nothing. The computer's memory and the free
disk are the application's to check. An installation that broke off or was killed leaves `engine/.venv-unfinished`, and
the next one builds the environment anew. So does one that finds a finished environment built for another PyTorch
build (the card was changed), from another `requirements-pc.lock` or by a Python elsewhere (noted in
`engine/.venv/engine-stamp.json`, so one without that file too), or whose Python no longer starts.
The user's `PIP_*` and `PYTHON*` variables and pip configuration files are not used; the proxy variables are.

## Events

| event | fields |
|---|---|
| `ready` | `engine_version`, `mflux_version`, `python_version`, `protocol_version`, `capabilities`, `backend` (sent once at start; see Handshake) |
| `loading` | `id`, `model`, `version` (`model` may be `outpaint`) |
| `loaded` | `id`, `model`, `version`, `seconds` |
| `queued` | `id`, `position` |
| `waiting` | `id`, `seconds` (how long the job has waited for the model lock, 0.0 at first); see Model lock |
| `resumed` | `id`: the wait is over and the job's own work begins; only after `waiting` |
| `started` | `id`, `count` |
| `progress` | `id`, `index` (1-based image number), `count`, `step`, `steps`, `elapsed` (s, this image), `eta` (s, whole job, may be null) |
| `retry` | `id`, `index`, `reason`: `"nan"`, `old_seed`, `new_seed` |
| `image` | `id`, `index`, `path`, `seed`, `seconds`, `width`, `height`, `steps`, `model`, `version`, `loras` (when a style LoRA was requested), `reference` and `edit_lora` (MOSS edits), `paste_back` (when requested); an `outpaint` job's adds `lora_scale` |
| `loras` | `id`, `items` (LoRA records sorted by `name`) |
| `joints` | `id`, `joints` (17 of `[x, y, score]` in px of the picture, in COCO's order: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles, the left one of each pair first), `width`, `height` |
| `reshaped` | `id`, `path`, `width`, `height`; after `reshape` also `bare_path` (or null); after `smaller` also `part`, `level`, `found`, `moved`, `box` (`path` and `box` null when nothing was moved) |
| `segmented` | `id`, `masks` (list of `{phrase, path, share}`) |
| `selected` | `id`, `masks` (three `{path, score, share}`, small to large) |
| `done` | `id` |
| `cancelled` | `id` |
| `unloaded` | `id` (the `unload` request's), or without `id` and with `reason: "yielded"` when the worker let go of the model lock on its own (see Model lock) |
| `error` | `id` (may be null), `type` (short machine word, e.g. `oom`, `model_missing`, `bad_request`, `bad_lora`, `no_device` (a PC without a card the engine can use, or whose card stopped answering), `internal`), `message` (no prompt text in it) |

A job that runs out of the card's or of the computer's memory (on Windows also a page file that is too small) ends with
`oom`. The worker then lets go of every model and goes on: the next job loads what it needs anew.

On a PC without a card it can use, every command that needs one (`load`, `generate`, `outpaint`, `segment`, `select`,
`smaller`, `ask`) ends with `no_device`, and the worker goes on. A card that stopped answering (a driver reset, a CUDA
error that breaks the process) cannot be used again by the same process: the job and those waiting behind it get
`no_device`, and the worker exits with code 3. A client treats an engine that ended this way, or any other, as gone and
starts a new one for its next request.

Invalid `loras` fields return `bad_request`. A missing or unusable LoRA returns `bad_lora` with message
`LoRA <name> could not be applied.`

`loras.items` lists visible `.safetensors` files directly under `engine/models/loras/`. An optional JSON sidecar
`<name>.json` supplies the settings below. The `loras` request field accepts style LoRAs. The `reference` request
field selects an edit LoRA.

| field | value |
|---|---|
| `name` | File stem |
| `size` | File size in bytes |
| `kind` | `style` (default) or `edit` |
| `trigger` | String or null (default) |
| `default_scale` | Number, defaults to `1.0` |
| `edit_format` | String or null (default) |
| `steps` | Positive integer or null (default) |
| `cfg` | Finite number or null (default) |
| `shift` | Positive finite number or null (default) |

## Output files

- Path: `<output_dir>/<YYYYMMDD-HHMMSS>_<version>.png`; when that exists, append `-2`, `-3`, ...
- Versions: `z-image-turbo-q8`, `anima-turbo-q8`, `anima-aesthetic-q8`, `moss-image-q8-turbo4`, `moss-image-q8-dmd8`.
  MOSS reference edits use `moss-image-q8-edit`, with a `-turbo4` or `-dmd8` suffix when a step LoRA is active.
  Outpaint uses `flux2-klein-4b-outpaint`.
- PNG metadata: one `iTXt` chunk with keyword `aigc` holding JSON `{prompt, negative, model, version, seed, width,
  height, steps, cfg, seconds, created}` (`created` ISO 8601 with offset). No other personal data. With
  `keep_prompt: false`, `prompt` and `negative` are `null`.
- When the request uses style LoRAs, both the PNG metadata and `image` event include `loras: [{name, scale}]`.
- For reference edits, both carry `reference: {file, sha256}` and the `edit_lora` file stem. `file` is the source
  basename and `sha256` hashes the original PNG or JPEG bytes. The PNG records the prompt with the trigger prepended.
- NaN in the decoded image (the `invalid value encountered in cast` warning) is retried with `seed + 1000`, at most
  3 times, each attempt announced with a `retry` event.

## Tag database

`engine/.venv/bin/python engine/tags_sync.py --db <sqlite path> [--full]` fills or updates the Danbooru tag table and
prints JSON Lines progress on stdout (`{"event":"progress","fetched":N,"total":M|null}`, then
`{"event":"done","added":N,"updated":N,"total":N}` or `{"event":"error","message":...}`). Schema it owns:

```sql
CREATE TABLE IF NOT EXISTS danbooru_tags(
  id INTEGER PRIMARY KEY,          -- Danbooru tag id
  name TEXT NOT NULL UNIQUE,       -- as Danbooru spells it, with underscores
  post_count INTEGER NOT NULL,
  category INTEGER NOT NULL,       -- 0 general, 1 artist, 3 copyright, 4 character, 5 meta
  is_deprecated INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sync_state(key TEXT PRIMARY KEY, value TEXT);
```

The app owns every other table (history, images, user categories, combos, favourites, Chinese glosses) in the same
database file and never writes `danbooru_tags` or `danbooru_tag_groups`.

### Tag groups

`engine/.venv/bin/python engine/tag_groups_sync.py --db <sqlite path>` syncs semantic tag groups from Danbooru's wiki
pages into the same database. It fetches the `tag_groups` index page and each linked `tag_group:*` page via
`https://danbooru.donmai.us/wiki_pages.json?search[title]=<title>&only=title,body` with User-Agent
`image-engine/0.1`, extracts tags from DText `[[...]]` links and `* ` list items (excluding meta links and
See-also/Related sections), and atomically replaces the engine-owned table:

```sql
CREATE TABLE IF NOT EXISTS danbooru_tag_groups(
  tag TEXT NOT NULL,
  grp TEXT NOT NULL,
  PRIMARY KEY(tag, grp)
);
```

`tag` is normalized lowercase with underscores (matching `danbooru_tags.name`); `grp` is the normalized `tag_group:`
suffix (e.g. `hair_styles`, `attire`). The script prints JSON Lines on stdout:
`{"event":"progress","fetched":N,"total":M}`, then `{"event":"done","groups":G,"mappings":M}` or
`{"event":"error","message":...}`. The app runs it after `tags_sync.py` and maps group slugs to its own labels with a
fixed table.

### Character appearance

`engine/.venv/bin/python engine/character_tags.py --name <danbooru character tag>` looks up a character's typical
appearance, outfit, and CJK wiki names for MOSS prompts. Pass the Danbooru tag with underscores, for example
`hatsune_miku`. The lookup sends the tag to `https://danbooru.donmai.us/related_tag.json` twice, for `general`
(limit 60) and `copyright` (limit 5), with User-Agent `image-engine/0.1`, a 20-second timeout, and up to two retries
per request. It then queries
`https://danbooru.donmai.us/wiki_pages.json?search[title]=<tag>&only=title,other_names` once with a 5-second timeout
and no retries so wiki failures cannot delay or abort an already-succeeded appearance lookup.

The result uses the general response's top-level `post_count`. Tags are split into two lists: `appearance` keeps body
features with frequency at least 0.25, and `outfit` keeps clothing and accessories with frequency at least 0.15 (tags
matching both sets belong to `outfit`). The filter excludes pose, expression, background, and other blocked tags. In
`appearance`, it keeps the more frequent of `long_hair` and `very_long_hair` when both qualify, favoring
`very_long_hair` on a tie. In each list, a retained tag such as `blue_bow` replaces its generic suffix `bow`, and at
most 10 tags are kept in API order. The first copyright tag with frequency at least 0.5 supplies `copyright`, which is
null if no tag qualifies. `cjk_names` lists the wiki page's `other_names` entries made solely of CJK ideographs (no
kana, no Latin), or `[]` when the wiki lookup has no matching page or fails.

The lookup prints one JSON line to stdout and exits with code 0 on success or 1 on failure.

| event | fields |
|---|---|
| `done` | `character` (requested tag), `copyright` (string or null), `post_count` (int), `appearance` (list of body tag strings), `outfit` (list of clothing/accessory tag strings), `cjk_names` (list of CJK-only name strings) |
| `error` | `message` (string) |
