# AGENTS.md

## Mandatory principles for this repository

1. Do not declare a roadmap phase "complete" until its code, validation, and handoff documentation are all updated.

2. After each completed phase, create or update a handoff document under `docs/` named for that phase, such as `docs/phase1-handoff.md`.

3. Every phase handoff document must record:
   - phase goal and scope
   - what was completed
   - files and artifacts produced
   - validation commands and key metrics
   - problems encountered during the phase
   - root cause, fix, and remaining limitation for each problem
   - recommended next step

4. If a roadmap phase includes publication work such as creating a GitHub repository, committing, or pushing, the phase may only be called:
   - `engineering complete` when local code and validation are done
   - `fully complete` after the publication step is finished, or explicitly marked blocked

5. When a user-facing project status changes, update the relevant files in the same round of work:
   - `README.md`
   - `results/`
   - the current phase handoff document in `docs/`
   - the session `plan.md`

6. When validation reveals a limitation instead of a bug, record it honestly in the handoff document and avoid presenting a diagnostic workaround as a completed algorithmic result.

7. Keep evidence with the phase:
   - exact commands used
   - output metrics
   - unresolved risks
   - why the next phase is justified

8. Before starting the next phase, read the latest handoff document and confirm that any open issues from the previous phase are either resolved, accepted, or explicitly deferred.

9. If a target backend is missing a required operator, use the narrowest deterministic fallback possible, document the fallback in the phase handoff, and prove parity against the reference implementation before calling the backend ready.
