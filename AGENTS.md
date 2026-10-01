# Agents

## Tools

- `python` is the main language
- `uv` is the project manager
- `basedpyright` is the static analizer

## Instructions

To run any file, use `uv run`

## Static analysis

After any python modification, execute `basedpyright` and fix all warnings

If a warning is impossible to solve, diasble it for that line and write a comment above it explaining why it is impossibe to solve.

## Type hints

All generated code should have type hints. If a type is unknown, it should be marked as `Any`.
