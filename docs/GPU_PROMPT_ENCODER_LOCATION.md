# Machine prompt — A81 location test with two more encoders

```
NEW TASK (hossam1999/Where_shortcut_sits, branch claude/festive-bohr-95evo5): A81, the location test with two more encoders, DermLIP PanDerm-B and DINOv2-L.
Pull and read docs/extensions/encoder_location_20261223/PROTOCOL.md in full. It is the registration of record and wins over anything below. Addendum 1 at its end applies: MSKCC is NOT part of this study.

- Two data sets only: the disc on HIBA, and natural hair on ISIC 2019 (A79 main design). Do not extract, fit or score anything on MSKCC.
- Only the encoder changes. Reuse the images, masks, disc places, folds, sets and code of A74 and A79 unchanged, checked by hash. Do not recompute, refit or edit anything of A74 to A80.
- FIRST check whether the DermLIP PanDerm-B weights are on this machine. If not, tell me at once and start DINOv2 while you wait. I will accept the Hugging Face terms and put a read token on the machine myself. Never ask for the token in chat, never print or commit it, never accept a licence for me.
- Before scoring, reproduce PanDerm-L's two interactions (HIBA disc, hair) from the committed predictions.
- Four primary tests at 98.75 %. Tests -> features and hashes pushed -> selection -> choices.json pushed and verified on the remote -> each test scored once -> report.
- Run CPU fits beside GPU extraction where memory allows. Do not try any other encoder, layer, crop or setting after a score.
- Report every result, including nulls. I know DermLIP may fail on natural hair; that result is as important as the others.
- I approve committing the per-image predictions described in section 7 (public image IDs, labels, scores, anonymous group numbers only).
- New spend: at most US$2. If the forecast is higher, stop and ask.
- Push only to this branch, no force-push, no new branch, no pull request. Never destroy the machine.
- At the end tell me: the four interactions with 98.75 % intervals and the wording that applies, M0 - N0 with hair inside and outside for each encoder, total spend, and confirm from a fresh clone that everything is pushed.
```
