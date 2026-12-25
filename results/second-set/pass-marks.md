# Pass marks for the second public set

**Second public set (set 24 Dec 2026, about 12:15, before any picture of either set was opened).** Method frozen:
`scripts/ghost/check.py` and `features.py` as of commit b79d881, no value changed, Mac CPU features. Scored once.
Images not aligned to each other, unlike the piston set; crop and zone drawn from the training pictures only.
- *MVTec LOCO `juice_bottle`* (fixed view, part always in the same pose, like Gate 2). Before = a picture with the
  label missing, after = a good picture, live = every other picture of the same juice. Truth from the set's own masks.
  Marks as Gate 2: at least 95 % of missing labels found, at most 5 % false alarms, right place in at least 90 % of
  the finds, at most 10 % "cannot tell". New: a wrong or swapped label accepted as done in at most 5 % of checks.
- *MVTec LOCO `pushpins`* (fixed view, pin lying in **any** pose): the same marks, compartment by compartment. This
  is the stress test for parts that never look the same twice, like a gear. I expect it to fail as frozen; a fail
  here says "key the parts or change the method", not "tune until it passes".
- *IMPACT, top view:* only used if the object stays put between steps. Looked at on a single person first
  (AL07EJ17), who is then out of any test. If the grinder is turned in the hands, it is not a test of this method.

## Protocol added before scoring, after looking at training pictures only
- `juice_bottle` as shot is the pass or fail. The bottles move sideways by up to 100 of 800 px between pictures, so the
  same pictures shifted to a common middle are scored too and reported next to it, never in its place.
- Steps: top label and bottom label. 8 good training pictures per juice serve as "after".
- "Wrong or swapped label": the set's `swapped_labels` and `wrong_juice_type` (a small fruit icon is the only difference).
- Crops, zone and steps: `scripts/second_set/juice.py` as committed with this line.
- `pushpins`: 3 empty and 3 good references per compartment, 8 good test pictures (`scripts/second_set/pins.py`). "Right
  place" is not scored: the crop is a single compartment. The pins vary in place as well as direction, so this is
  harder than a part that turns on a post.
