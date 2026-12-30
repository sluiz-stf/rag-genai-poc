# AI-assisted decision log

Claude and Codex act as engineering assistants. Stênia Luiz Santos decides.

| Date | Suggestion | From | Outcome |
| --- | --- | --- | --- |
| 2026-12-30 | Reduce the initial ten-front platform to one project with one agent | Claude | Accepted |
| 2026-12-30 | Split the work into deliveries A–E, alternating implementer and reviewer | Claude and Codex | Accepted |
| 2026-12-30 | Reduce experiments, because the B–D estimate exceeds R$ 30 | Codex | Accepted. To be sized after the pilot |
| 2026-12-30 | pgvector, fixed tools and English-only corpus (ADR-001 to 003) | Claude | Accepted |
| 2026-12-30 | Claude implements and Codex reviews every delivery | Claude | Replaced by alternating roles |
| 2026-12-30 | Make configuration injectable in the first week | Claude | Deferred to B, where it is first needed |
| 2026-12-30 | Owner writes the Recall@5 function | Claude | Replaced. The delivery A brief assigned the benchmark to Claude |
| 2026-12-30 | Use the FEMP O&M guide and the OSHA booklet | Claude | Rejected by Claude during source checks. See [SOURCES.md](../../corpus/SOURCES.md) |
| 2026-12-30 | Do not commit the PDFs, only URLs and hashes | Claude | Accepted with ADR-003 |
| 2026-12-30 | Report false refusals and passage-level recall as well as the requested metrics | Claude | Implemented, pending approval |
| 2026-12-30 | Use exhaustive search in the benchmark, because default results changed between rebuilds | Claude | Implemented, pending approval |
| 2026-12-30 | B01: validate the benchmark store and collection before deleting | Codex | Accepted and implemented |
| 2026-12-30 | B02: align MC-04 with one criterion, because NASA p. 60 gives a 0.002 inch maximum and p. 310 gives less than 0.002 inch | Codex | Accepted. The question now refers to the table on p. 60 |
| 2026-12-30 | Tune the 50% refusal filter after seeing the results | Considered by Claude | Rejected. It would bias the baseline |

The 15 questions and expected answers were drafted by Claude from the documents before the benchmark ran. The owner accepted them for the pilot without a case-by-case check, so results stay provisional.
