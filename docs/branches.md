# Branches

## What goes on `main`

Merging to `main` requires human review for all changes, including AI-authored changes.
If a change affects the expectation-isotonic package then I will only merge it once I have reviewed and understood it.
There is a dev workspace (`dev/`) which holds the project workbench: experiments, studies and tools that I may not know as thoroughly.
The standard of review is lower in the dev workspace, in that I might merge code I do not understand fully.
Code can be promoted from `dev/` to `src/` once it meets the library's standard.

The commit history records who wrote what, with a `Co-Authored-By` trailer on every commit an AI agent contributed to.

## Branch names

Most branches are named for the kind of change they carry: `dev/`, `feat/`, `fix/`, `refactor/`, `docs/`, `research/`.

Branches named `ai/` hold exploratory work that I asked an AI agent to complete autonomously.
This is especially applicable to research work that builds on code or ideas I did not yet understand at the time the research was initiated.
An `ai/` branch may still merge to `main` after review; the prefix says how the work began, not whether it is accepted.

Branch names from before this convention (before 2026-12-13) are left as they are.
