# ADR-002: Use fixed, parameterized tools instead of free-form SQL

Status: Accepted by Stênia Luiz Santos on 2026-12-30.

## Context

The agent needs asset data, failure history and work orders.

## Decision

Expose a small set of typed tools with parameterized queries. The model chooses a tool and its arguments and never writes SQL. Submitting a work order requires human approval.

## Reasons and consequences

- The set of possible actions is known, so permissions and approval can be tested.
- Tool choice and arguments can be scored against expected values.
- Questions outside the available tools must be declined. A new kind of query needs a code change.

## Alternatives

- Text-to-SQL: more flexible, but it widens the security and evaluation surface. Out of scope for v1.
