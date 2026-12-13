# Branches

## What goes on `main`

A change merges to `main` after I have reviewed it and understand it. Who or what wrote the code does not decide this;
the commit history records that, with a `Co-Authored-By` trailer on every commit an AI agent contributed to.

`main` also builds the published library, so the library workspace (`src/`, `tests/`) has to stay at the quality of a
released package. The dev workspace (`dev/`) holds the workbench: experiments, studies and tools that I may not know as
thoroughly. Code can be promoted from `dev/` to `src/` once it meets the library's standard.

## Branch names

Most branches are named for the kind of change they carry: `dev/`, `feat/`, `fix/`, `refactor/`, `docs/`, `research/`.

Branches named `ai/` hold forward-scouting work that an AI agent started, to explore an open question in the project.
An `ai/` branch may still merge to `main` after review; the prefix says how the work began, not whether it is accepted.

Branch names from before this convention are left as they are.
