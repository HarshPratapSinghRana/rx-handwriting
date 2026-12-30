# Task 3 — Proposed evaluation task (~300 words)

**Task: "Transcribe-and-reconcile a handwritten prescription page into safe structured orders."**

The agent gets a scanned handwritten prescription page (several lines), the pharmacy formulary (brand → generic
→ available strengths/forms) and the patient's current medication list. It must output one JSON order per line:
`{drug, strength, form, dose, frequency, duration, status}`. `status` is `ok`, `needs_clarification` (with the
reason) or `interaction_flag`. It must also emit an explicit `unreadable` for fields it cannot read, rather
than guessing.

**Why a frontier agent would likely fail.** Doctors' handwriting plus heavy abbreviation ("1+0+1 x 7d",
"Tab. Napa 500 ½ bd pc", Bangla/English code-mixing) defeats generic OCR and VLM reading. The hard part is
calibrated reconciliation, not reading. The agent has to notice that a plausible read ("Dexter 60") is a
strength the formulary doesn't stock, or that a near-homonym ("Losectil" vs "Lostat") changes the drug class,
and *abstain*. Models are trained to always produce a fluent answer, so they confidently snap illegible
strokes to the nearest real drug: the exact dangerous error.

**Automatic verification.** Each page has pharmacist-adjudicated gold orders. Scoring is per field. A
wrong-but-real drug or strength is −5. `unreadable` / `needs_clarification` on a genuinely ambiguous field
(adjudicators disagreed or marked it ambiguous) is +1, and on a clear field it is −0.5. A correct field is +1.
JSON is schema-validated. Drug/strength must resolve to a formulary SKU or `unreadable`. Interaction flags are
checked against a fixed DDI table.

**Two ways to pass without really solving it.**
1. *Strategic abstention.* Marking every hard field `unreadable` and copying only the easy, high-frequency
   drugs can beat an honest attempt if the −0.5 for over-abstaining is too cheap. Mitigation: include pages
   where the gold is clearly legible and report coverage at fixed precision.
2. *Formulary prior exploitation.* Ignoring the image and outputting the most common drug/strength/frequency
   combinations for the page's specialty (e.g. "Omeprazole 20 mg 1+0+1") scores well on common
   prescriptions. Mitigation: counterfactual pages with rare but valid combinations, plus an image-ablation
   control. The score must drop to near zero when the image is blanked.
