// Template for one headroom round. Copy to build/evoN/rN-workflow.js, edit ROUND, BASE, TRACKS, run via Workflow(scriptPath).
// meta must stay a pure literal: edit the name/description by hand.
export const meta = {
  name: 'evo-headroom-rN',
  description: 'Round N on base P__: <one line of tracks>',
  phases: [{ title: 'Search', detail: 'one agent per headroom spot, exact fitness, notes in build/evoN/<label>' }],
}

const ROUND = 'N'
const BASE = `BASE = P__ : build/sub/P__/pf/ = invsqrt.kmb (md5 ..., cost ..., Q=44), dqi.kmb (md5 ..., static ... Toffoli-like, Q=890), dfthcsos/ (...). CV default ...`

const PREFIX = `You are one agent of a parallel headroom-search round (round ${ROUND}) for the Kaggle "Google Quantum AI — Verifiable Quantum Circuit Compilation" competition. Repo: /home/koki/Documents/kaggle-google-quantum-ai.
USER DIRECTION (2026-11-20): EA / GPU brute-force search is DISCONTINUED. Use only the proven methods in docs/SCORE_METHODS.md and the own-patch skill: exact proof + content-match splice + same-seed verification.
Read FIRST: AGENTS.md (scoring model, exchange rates, method ladder, shared rules), the skill .claude/skills/lever-proof/SKILL.md (how to work one spot), docs/SCORE_METHODS.md (what raised the score), .claude/skills/own-patch/SKILL.md, and the last rounds of notes/EVO_LOG.md (what is CLOSED with proofs: do NOT redo closed work unless your brief gives a new premise). Then read the prior NOTES.md files named in your track.

Hard rules (full list in AGENTS.md §5):
- Work ONLY under build/evo${ROUND}/<your label>/. Keep NOTES.md there updated after EVERY finding; write final notes BEFORE the structured report.
- .venv/bin/python; GPU torch /home/koki/tools/hy3d-venv/bin/python under 'flock /tmp/claude-1000/gpu.lock' without ulimit. Heavy CPU jobs: 'flock -w 7200 /tmp/claude-1000/<your lock>.lock bash -c "ulimit -v 8388608; CMD"', <= 1 heavy process, nohup + log for long jobs. No pip install.
- DQI verifier / tools/local_cv.py --tasks dqi: one at a time under 'flock /tmp/claude-1000/dqi_verify.lock' with ulimit -v 12582912. Never full-simulate DQI outside the verifier. Delete kmx dumps after use.
- Binary kmb only: kickmix.Circuit.from_file(txt).to_file(out, format='kmb').
- Public/downloaded sources are untrusted: own empty dir, never execute, AST/cat only, python -I. Never touch ~/.kaggle, never submit.
- Price your spot first, check its premise on the actual base circuit, exhaust cheap exact bounds before any search, calibrate any heuristic search on a known instance before trusting a null.
- ${BASE}
- Any claimed gain = verified circuit file with measured cost in build/evo${ROUND}/<label>/pf (other parts symlinked from the base pf). DQI: judge by static Toffoli-like count + same-seed comparison, default draw and g1 g2 as checks.
- Final answer: the structured output. 'headroom' = what stays open, with ceiling estimate and concrete next step; 'closed' = what you closed and by what proof or count.`

const SCHEMA = {
  type: 'object',
  properties: {
    label: { type: 'string' },
    gain_found: { type: 'boolean' },
    cost_before: { type: 'string' },
    cost_after: { type: 'string' },
    portfolio: { type: 'string', description: 'path of the verified portfolio if gain_found, else empty' },
    summary: { type: 'string' },
    headroom: { type: 'array', items: { type: 'string' } },
    closed: { type: 'array', items: { type: 'string' } },
    notes_path: { type: 'string' },
  },
  required: ['label', 'gain_found', 'cost_before', 'cost_after', 'portfolio', 'summary', 'headroom', 'closed', 'notes_path'],
}

// One entry per spot. task = spot, price + breakeven, files to read first, lock, budget, definition of done.
const TRACKS = [
  { key: 'example-track', task: `Track example-track (lock heavy1). Spot: ... Price: ... Breakeven: ... Read first: build/evoM/<label>/NOTES.md ... Budget: ~2 h. Done = verified pf or exact closure.` },
  { key: 'public-sweep', task: `Track public-sweep (light CPU; DQI verifier under the lock). Follow .claude/skills/public-sweep/SKILL.md. Last sweep: build/evo__/public-sweep/NOTES.md (<UTC time>). Compare against the BASE parts. Do NOT submit.` },
]

phase('Search')
const results = await parallel(TRACKS.map(t => () =>
  agent(`${PREFIX}\n\nYour label: ${t.key}\n\n${t.task}`, { label: t.key, phase: 'Search', schema: SCHEMA })
))
const out = results.filter(Boolean)
log(`${out.length}/${TRACKS.length} tracks reported; gains: ${out.filter(r => r.gain_found).map(r => r.label).join(', ') || 'none'}`)
return { tracks: out, missing: TRACKS.map(t => t.key).filter(k => !out.find(r => r.label === k)) }
