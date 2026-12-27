# Preserved selection-study implementations

The index records the original repository path, SHA-256, archive path and reason
for each preserved source file. These copies were made byte for byte before the
live validation API and JSON control were hardened. The completed study used
well-formed probe observations and its raw inputs, protocol and results remain
unchanged.

The live API now rejects an accepted probe that lacks an explicit result field.
An explicit null result is still valid. The JSON control additionally rejects
empty, duplicate and malformed probes, matching the native API's guards.
Rejected writes do not replace an existing receipt.

Replay the original study implementation in a temporary workspace:

    python3.12 -S revalidation-study/replay_frozen_selection.py --output replay-audit.json

The helper verifies original source hashes, resolves changed files only through
this explicit index, copies the frozen observation grids and runs the original
selector. It compares the generated selection result against the preserved
result. It performs no model inference or library execution. The old runner's
newly generated protocol and result exist only in the temporary workspace.

The common storage module and package initializer were not separately pinned by
the original selector protocol. The replay receipt exposes their current hashes
as supporting sources rather than claiming an original hash binding.
