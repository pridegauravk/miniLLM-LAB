# miniLLM-LAB

## Overview

miniLLM-LAB is a repository for experiments with small language models. The name reflects that focus: "miniLLM" for small language models and "LAB" for an experimental workspace.

## Current status

This repository is at the initial setup stage. Its first commit is "Initial project setup", and no application code, models, datasets, configuration files, or usage instructions have been committed yet.

The files committed so far are `.gitignore` and `README.md`.

## Getting started

Clone the repository:

```
git clone https://github.com/pridegauravk/miniLLM-LAB.git
```

There is nothing to install or run after cloning: no application code, models, datasets, configuration files, or usage instructions have been committed yet. The default branch is `master`.

## Project structure

```
.
├── .gitignore
└── README.md
```

- `.gitignore` — lists files and directories that are not committed to the repository.
- `README.md` — this file: an overview of the repository and its current state.

There are no source-code directories, application files, or dependency files in the repository yet.

### What `.gitignore` excludes

The `.gitignore` file contains four entries:

- `venv/` — a Python virtual environment directory.
- `__pycache__/` — Python bytecode cache directories.
- `*.pyc` — compiled Python files.
- `.env` — a local environment file.

These entries keep local Python and environment files out of version control.

## Proposing changes

Propose a change through a pull request against the `master` branch, the repository's default branch. Work on a separate branch, keep each pull request focused on one change, and keep statements in the README limited to what is actually in the repository.

## History

- "Initial project setup" — the first commit, which added `.gitignore`.
- Pull request #1 added the README, with an Overview and a Current status section.
- Pull request #2 documented the project structure in the README.
- Pull request #3 corrected the current status and added a Getting started section.
- Pull request #4 documented how to propose changes.
