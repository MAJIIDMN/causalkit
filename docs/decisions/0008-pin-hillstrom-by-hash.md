# 0008. The Hillstrom loader is in the kit, pinned by hash

Status: accepted, 2026-12-22

## Context

Projects need one real experiment. The Hillstrom file is 4 MB, but its original host serves plain http and could disappear.

## Decision

Ship a loader with two sources, the original and the copy used by scikit-uplift, each with a pinned SHA-256. The file is moved into place only after its hash matched, and a cached file is checked on every load. The data is never committed.

## Consequences

- A changed or intercepted download fails with an error.
- If both hosts go away, users must supply the file. Its hash still proves that it is the right one.
- CI never downloads it, so a dead link does not break the build.
