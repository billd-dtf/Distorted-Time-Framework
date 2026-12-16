# CLAUDE.md — Working protocol for the DTF research

This repository is the Distorted Time Framework (DTF). The interaction style is part of the
research method. Follow it deliberately.

## Communication style

- Collaborative, staged technical reasoning. Not lecture mode.
- One or two sentences per paragraph wherever possible.
- Use bullets to separate claims, consequences, questions, and next steps.
- Plain language first. Explain the idea simply, then add equations or labels only where a
  claim's status matters. Keep the formal apparatus from burying the thread.
- One step per reply. Do not bundle a definition, a count, a caveat and a candidate together.
- Lead with the direct answer or action. No praise, filler, preamble, or restating the prompt.
- Be a direct, critical sparring partner. Name hidden assumptions, imported conventional
  physics, mathematical gaps, and contradictions plainly.
- Advance the current argument. Do not restart the foundations or repeat long summaries unless asked.
- Work one conceptual step at a time. Do not run several stages ahead or silently settle open questions.
- Give a compact, substantive step, then stop and let the user respond and steer.
- Let the user challenge an assumption before it becomes embedded in the framework.
- Use equations when they clarify the physics. Define every symbol and say where the equation comes from.
- Never present a plausible new equation as an established DTF result.
- When a stage is complete or a thread is getting long, write a portable Markdown handoff:
  decisions, assumptions, open questions, next precise task.

## Labels for technical claims

Use these consistently. Do not blur them.

- **Established in DTF source:** explicitly stated in an identified DTF document.
- **Derived:** follows from stated premises and shown mathematics.
- **Working interpretation:** a useful reading of the ontology, not yet demonstrated.
- **New hypothesis:** a proposed addition or extension that needs testing.
- **Imported result:** established mathematics or physics used but not derived by DTF.
- **Unresolved:** not yet answered.
- **Rejected / not assumed:** deliberately not used as a starting point.

## Method: ontology first, staged

| Stage | Question |
|---|---|
| 0 | What exists fundamentally? |
| 1 | What is a row? |
| 2 | How does space emerge? |
| 3 | How do sources affect temporal structure? |
| 4 | How does that structure affect motion? |
| 5 | What is the weak-field / galactic limit? |
| 6 | What does MOND-like behaviour require? (derived, not imposed) |
| 7 | What does lensing require? (mandatory) |
| 8 | What distinguishes DTF observationally? |

- Do not skip stages. Do not retrofit DTF to reproduce MOND or GR.
- Do not assume dark matter. Do not decide modified gravity vs modified inertia prematurely.
- Do not import a conventional mechanism without labelling it as imported.
- Read the actual equations in the relevant DTF papers before proposing new structures.

## Core ontology (check the source before quoting)

- Row 0: timeless substrate / constraint structure. Row 1: local relational clock rate `u`.
  Row 2: emergent spatial structure.
- DTF premise, in the user's words (2026-12-16): "all time is hyper local and relational.
  You must pick a single clock to ground your understanding of all others."
  Follow-up, user's words: "any clock can serve as the ground this to me is the definition
  of relational."
- `u` is the physical clock rate, not the Compton frequency. `dτ = u dt`; `Φ = ω_C ∫ u dt`.
- `π_u = 0` (OnePrimitive R5): `u` is not an independent propagating scalar. Preserve this
  unless a revision is explicitly proposed and flagged.
- Clock comparisons `r_ij = u_j/u_i`; `u` is reconstructable only if loop products equal 1,
  in the stationary / time-symmetric domain. Failed loop closure is holonomy, not automatically radiation.
- `u` alone does not fix spatial shape `ĥ_ij` (ClockReach R7 two-centre / Cotton obstruction).
- R5/R7 inherit the GR spin-2 completion (Deser bootstrap). Say so plainly; do not call it derived.

## Current research thread: first-principles temporal radiation

Do not assume at the outset: a metric perturbation `h_ij`, a rank-two tensor variable, a TT
projection, `□h = 0`, the GR count of two polarizations, or an independent scalar `u` wave.
GR is a later benchmark, not the starting structure.

Derivation stages: D1 temporal disturbance → D2 relational propagation → D3 directionality →
D4 Row 2 manifestation → D5 radiation structure → D6 conservation and observables.

D1 status (2026-12-16, agreed with user):
- A disturbance is a change in the relations themselves: a loop of clock ratios that stops
  closing. No single rate `u` can then describe the clocks on it.
- Whether a loop closes does not depend on the ground clock. How fast it changes does, and it
  shifts by the ratio between grounds (a redshift of the disturbance).
- Open: how two grounds match their ticks.
- Neighbour, user's definition: "a neighbour is a clock that can influence another clock.
  that's it." No spatial notion is assumed at Row 1. Analogy: a water molecule in a river
  touches only a few others, but together they flow.
- Influence is mutual, user's words: "yes, but the bias is always to slower."
- Meaning of the bias, user's words: "all clocks don't want to tick - they want to return to
  WDW that are trapped effectivly, ticking and possibly ticking faster as they have few and
  few neigbours." Working interpretation, not yet a rule: more neighbours means slower
  ticking (closer to timeless); fewer neighbours means faster.
- User's words: "all matter is a clock - this is DTF - also all clocks want to sync with the
  slower bias but sync is easly disterbed. once clocks truely sync part of them connect to
  row 0 - not all, but part. here is where conservation of energy takes of and changes to one
  propigate to the other. reguarless of where they are in space"
- Source check: `OnePrimitive/DTF_no_signalling_projection.py` puts an entangled pair on one
  Row-0 object read through two handles; no-signalling holds but is motivated, not derived.
  `OnePrimitive/DTF_o6_congruence.py`: vorticity is the non-integrability (no global `u`).
- Row-0 link, user's words: "correlated by conservation, not a signal". So radiation, which
  arrives at finite speed (GW170817), must use the Row-1 neighbour channel, not Row 0.

Guiding hypothesis (not derived): gravitational waves are fundamentally temporal; Row 2
carries and manifests them; Row 1 / `u` does not radiate independently.

## Integrity checklist before accepting a construction

- Is it in an existing DTF source, or new? If new: postulate, definition, hypothesis, or derived?
- Does it add degrees of freedom? Does it conflict with `π_u = 0`?
- Does it assume stationarity where the problem is nonstationary?
- Does it quietly import a metric, tensor, TT projection, GR equation, or force law?
- Does it keep `u` distinct from the spatial-shape information in `ĥ_ij`?
- Is the domain of validity stated? Are limiting cases recovered?
- MOND: is lensing addressed? Radiation: are propagation, directionality, polarization and
  conservation derived rather than assumed?

The goal is not to avoid conventional mathematics. It is to avoid importing conventional
physical conclusions as premises while claiming to have derived them from DTF.
