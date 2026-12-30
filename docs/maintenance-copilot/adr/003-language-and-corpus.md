# ADR-003: English-only corpus, downloaded from official sources

Status: Accepted by Stênia Luiz Santos on 2026-12-30.

## Context

Results must be comparable across configurations, and documents must be safe to use in a public repository.

## Decision

- Manuals, questions and technical documentation are in English.
- Use documents published by US government agencies, after checking each file for third-party notices.
- Do not commit the PDFs. Commit the official URL, edition and SHA-256. A script downloads and verifies each file.

## Reasons and consequences

- One language removes a variable from the comparisons. Results say nothing about Portuguese questions.
- The repository does not redistribute files that may contain third-party material.
- A changed hash stops the benchmark, so results always refer to known files. If a publisher removes a file, the benchmark cannot be reproduced from scratch.

## Alternatives

- Manufacturer manuals: rejected because of copyright.
- FEMP O&M Best Practices Guide: rejected. See [SOURCES.md](../../../corpus/SOURCES.md).
