# Status — LLM Research Engineer course

**COMPLETE.** 21 modules · 67 lessons · 30 verified papers · one coherent `llmre` codebase · 159 passing tests · 3 cheat sheets + glossary + 96-card Anki deck.

**Repo:** https://github.com/tal-giladi/llm-research-engineer-course
**Live:** https://tal-giladi.github.io/llm-research-engineer-course/ (Pages enabled, HTTP 200)

Verify locally: `cd code && py -m pip install -e . && py -m pytest -q` (159 pass).
Run the whole pipeline tiny/CPU: `py code/scripts/capstone.py` (~20s; pretrain loss 5.9 → 0.07).

## Build order (commit + push after each — partial work is always safe)
- [x] Scaffold: docsify site, `code/` package skeleton, curriculum map, dependency graph, readiness matrix.
- [x] Paper curriculum: all 30 URLs web-verified, ordered reading guide with per-paper template.
- [x] Module 0 — PyTorch foundations
- [x] Module 1 — Probability & LM (+ evaluation/metrics)
- [x] Module 2 — Gradients & backprop (+ model/micrograd)
- [x] Module 3 — Optimization (+ optim/)
- [x] Module 4 — Tokenization & data (+ tokenizer/, data/)
- [x] Module 5 — Transformer (+ attention/, model/)
- [x] Module 6 — GPT-2 (+ model/gpt.py, 124.4M verified)
- [x] Module 7 — Pretraining infra (+ training/)
- [x] Module 8 — GPU performance (+ attention/flash, bench)
- [x] Module 9 — Distributed training (+ distributed/)
- [x] Module 10 — Scaling laws (+ evaluation/scaling, experiments/)
- [x] Module 11 — Data engineering (+ data/ quality,minhash,contamination)
- [x] Module 12 — Modern architectures (+ rope,rmsnorm,swiglu,gqa,moe)
- [x] Module 13 — Evaluation (+ evaluation/harness,calibration)
- [x] Module 14 — SFT (+ sft/ chat,masking,lora)
- [x] Module 15 — RLHF/DPO (+ preference/, rl/ppo)
- [x] Module 16 — Reasoning RL (+ rl/grpo, reasoning/rlvr,verifiers)
- [x] Module 17 — Reasoning models (+ reasoning/cot,r1_pipeline)
- [x] Module 18 — Tool use (+ tools/)
- [x] Module 19 — Agents & research eng (+ agents/)
- [x] Module 20 — Capstone (+ scripts/capstone.py, runs end-to-end on CPU)
- [x] Reference: cheat sheets, glossary, Anki CSV exports
- [x] GitHub Pages enabled — live at https://tal-giladi.github.io/llm-research-engineer-course/

## To publish the site
GitHub → repo Settings → Pages → Source: "Deploy from a branch", branch `main`, folder `/ (root)`.
`.nojekyll` is already present so docsify serves correctly.

## Notes
- All paper links verified to resolve (Sep 2026). GPT-2 → the OpenAI PDF, not an arXiv lookalike.
- `code/` is CPU-first; GPU-only tasks are marked with a hardware track in the lesson.

## Weekly modernization system (added 2026-09-26)
- Everything lives in `research/` — start at `research/README.md`. Behaviour is defined by
  `research/PROTOCOL-daily.md` and `research/PROTOCOL-weekly.md`; edit those to change it.
- Cloud routines (manage/delete at https://claude.ai/code/routines):
  - The original per-course routines (`trig_013Pzqv4qmGhPcdHdGPsj7oK`, `trig_013gjKGjxBCmYqNBriaAhy5V`) are disabled since 2026-09-30.
  - Now run by the shared routines for all tracked courses (instructions and reimport ledger in tals-academy `docs/course-upkeep/`): daily `trig_0197DJzS31b1zxrdDYoYqvfE` (03:00 UTC, Sonnet 5), weekly `trig_01L8E3QX1JtHd5BMCpbJoKpX` (Sundays 05:00 UTC, Opus 5.5).
  - After Israel moves to winter time (late Oct) both fire one hour earlier local time.
- Both push to `main`; if the cloud environment refuses pushes to `main`, they fall back to
  `claude/research` / `claude/weekly-YYYY-Www` branches and the next run merges them.
- Student-facing log: `research/CHANGELOG.md` (sidebar → Reference → Course changelog).
- F.1/F.2 recorded retroactively: MLPerf RLVR + GRPO fixes = ADD, GVPO = WAIT (review 2026-11-26).

## Practice pages in the tracker (added 2026-10-03)
- `course.py` tracks `lessons/module-NN/practice-AA[-BB].md` as ids `NN.PAA[-BB]` (e.g. `07.P4`). The 01.3–01.4 practice set is now a regular lesson, `01.5` (`lessons/module-01/lesson-05.md`).
- Practice pages follow the existing course style (`<div>` boxes, docsify links, `<details>`-free solutions section), not the Academy importer rules; the importer may not map `practice-*.md` to an id.

## Question bank (2026-10-18)
- `quiz/questions.json`: 4,585 MCQs, one per substantive lesson line, 4 options + explanation each. Distractors were rewritten to remove the "longest answer is correct" giveaway; 35 answer indices were re-pointed after that pass and spot-checked. Questions were not individually human-reviewed.

## Post-training data lessons (added 2026-11-13)
- Added 14.4 (SFT data), 15.5 (preference data) and 16.5 (RL prompt data) at the end of their modules; no lesson renumbered, only the "Next" links of 14.3, 15.4 and 16.4 changed.
- Code: `llmre/sft/data.py`, `llmre/preference/data.py`, `llmre/rl/data.py`, `tests/test_posttrain_data.py`; labs `code/scripts/lab_sft_data.py`, `lab_preference_data.py`, `lab_rl_data.py` (need `datasets==5.2.0`, `math-verify==0.9.0`; part 4 of the RL lab needs `transformers`).
- All three labs were run on real Hugging Face data on 2026-11-13; the numbers in the lessons are from those runs. Dataset facts (rows, licenses, gating) were read from cards and the HF API the same day.
- Each new lesson has a `lesson-NN.quiz.yaml` (5 MCQs) per the Academy guidelines. The rest of the course still has no YAML quizzes, no front-matter and no module quizzes, so the Academy importer will still report the legacy-format problems.
- Not run: the TRL `GRPOTrainer` example in 16.5 (needs a GPU); its API was checked against trl 1.17.1 (defaults and `accuracy_reward` signature).
- Not reviewed by a human: the license notes are pointers to each card, not legal advice.

## 08.6 split and 08.7 → 08.8 renumber (2026-11-30)
- Speculative decoding moved out of 08.6 into a new `lessons/module-08/lesson-07.md` (08.7); quantization moved from `lesson-07.md` to `lesson-08.md` (08.8). This renames a published path, which the Academy guidelines forbid by default; done because you asked. If the course is already imported, progress stored for `lessons/module-08/lesson-07.md` now points at the speculative-decoding lesson.
- Quiz bank: 08.6 kept 11 questions, 08.7 has 3 moved + 2 new, 08.8 has the old 08.7 questions with new ids (`08.8-NNN`). Old `08.7-NNN` ids now mean different questions.
- `serving.py`: cache length renamed `S` → `T`, chunk length `T` → `T_new` to match the lessons; behaviour unchanged, full test suite passes.
- Historical research logs (daily/weekly) still say 08.6/08.7 as they were at the time; forward-looking deferred/accepted files got a dated renumbering note.

## course.py — 4-pass schedule (2026-12-02)
- New: `today` (due repeats, else one new lesson), `pass <id> [--half]`, `code <id>`; `struggle <id>` note now optional and never affects recommendations.
- Pass n+1 is due 1 / 7 / 30 days after pass n (counted from the previous pass, so a late repeat does not make the next one due immediately).
- Lessons done before this change were migrated as pass 1 (completed → exercises done) but kept OFF the schedule, otherwise ~60 old lessons would all be due today. Running `pass <id>` on one puts it back on the schedule.
- `read` / `complete` still work and record pass 1 if the lesson has none.

- 2026-12-14: Lesson 16.1 got Exercise, Debugging exercise and Check yourself sections at your request. Note: tals-academy new-course-instructions.md (section 1) forbids open <details> Q&A in markdown; Check yourself is ungraded self-check, kept as in other lessons since you asked in chat.

## Module 21 · final evaluation (2026-12-16)

- All labs ran end to end on an online Linux machine (GitHub Actions, CPU): `.github/workflows/module-21-labs.yml`, started by hand. It uses small limits, so it checks the commands, not the scores.
- Not run: the GPU path of `code/scripts/serve_model.sh`, the vLLM command in 21.2, and the optional AutomationBench (21.5) and IFBench (21.3) steps. The GPU path needs one run on a rented GPU machine.
- HLE and HLE-Diamond need your own Hugging Face login and acceptance of their terms. The lessons explain them and do not run them.
- The parallelism simulations moved from 21.x to 22.x, so the Academy import will see renamed lesson ids.
- `progress/progress.json` was left alone. If it holds progress on the old 21.x simulation lessons, it now points at the new 21.x lessons.
