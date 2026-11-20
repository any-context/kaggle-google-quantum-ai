---
name: headroom-round
description: Run one round of parallel GQAI agents (one per spot) as a Workflow — own-patch audits of a new base, re-ports, exact proofs, public sweep — and record results. EA / GPU tracks are discontinued (2026-11-20). Use when asked for a multi-agent round or "伸びしろの箇所を探索して".
---

# headroom-round

One round = one Workflow of 2–5 agents (max ~7), one headroom spot each. Read `AGENTS.md` first.

## 1. Before launching

1. **Previous round finished?** Never overlap rounds. Check the last `build/evoN/` and running jobs
   (`ps aux | grep -E 'kissat|cadical|nohup|\.cu|python'`, lock holders via `fuser /tmp/claude-1000/*.lock`).
2. **Base.** Current base portfolio = `AGENTS.md` §6 (`build/sub/P*/pf`). If a sweep moved the base, update §6 first.
3. **Pick tracks** from the `headroom` lists of the last round (bottom of `notes/EVO_LOG.md`), ranked by
   ceiling × probability. Rules:
   - include `public-sweep` if the last sweep is > 12 h old;
   - resume any track that died (usage limit, reboot) from its NOTES.md, with the same label;
   - at most one track per lock (heavy1, heavy1b, heavy2, heavy2b, gpu) — assign the lock in the brief;
   - check that no long job from earlier rounds holds a lock you assign (say "do NOT kill it" in the brief).
4. **Write each track brief**: label, the spot, its price (ceiling in Toffoli/T and score %), the breakeven, the
   files/tools from prior notes to read FIRST, the lock, the budget (wall-clock), and what counts as done
   ("verified circuit in build/evoN/<label>/pf" or "exact closure").

## 2. Launch

Copy `template.js` to `build/evoN/rN-workflow.js`, set N, BASE text, and TRACKS, then run it with the Workflow
tool (`scriptPath`). The template's PREFIX already carries the shared rules; keep it in sync with `AGENTS.md` §5.
Tell the user the round number, tracks and expected duration in one short message.

## 3. When the round reports

1. For every `gain_found`: re-verify yourself (do not trust the report) with the `verify-stage` skill.
   If it beats the base: stage `build/sub/P<next>/`, registry line `status=ready`, tell the user to submit.
2. Append a "Run N" section to `notes/EVO_LOG.md` (and mirror to the memory file `feedback-evolutionary-focus.md`):
   tracks, gains (cost before/after, md5, portfolio), CLOSED (proof type/count), OPEN (ceiling + next step),
   running background jobs with log paths.
3. Update `AGENTS.md` §6 if the base or the open list changed. Update memory `project-gqai-cv-state.md` on a new P.
4. Report to the user: gain/no gain, new P and its CV, what to submit, what is still running, next round's tracks.

## Track types that recur

- **profile / premise check** of a new base (stage map, liveness, counts vs bounds) — run after every base move.
- **bound + exact search** on one gadget family (lever-proof rungs 3–5).
- **own-patch audit** of a new base (C/D/E/F/G patterns) and **re-port** of our patches — the proven gain sources.
- **transplant / port** of own patches onto a new public base.
- **public-sweep** (see that skill).
- **architecture recon** (frontier-gap: what does the leader need per task) every few days.
