# Contributing

## Branches

`main` is always stable. **Do not push to it directly.** This repository is private on the GitHub Free plan, so GitHub cannot enforce this: it is a team agreement. Do every piece of work on its own branch, created from the latest `main`:

```bash
git switch main
git pull
git switch -c feat/short-name
```

Branch name: `<type>/<short-description>`, lowercase, words separated by hyphens.

| Type | Use for |
|---|---|
| `feat/` | New feature |
| `fix/` | Bug fix |
| `docs/` | Documentation |
| `refactor/` | Code restructuring without behavior change |
| `test/` | Adding or fixing tests |
| `chore/` | Configuration, cleanup, dependencies |
| `ci/` | GitHub Actions and CI workflow |

## Commits (Conventional Commits)

Format: `<type>: <description>`.

```text
feat: add rerank option
fix: resume loading after interruption
docs: update installation guide
```

- Types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `ci`.
- Write commit messages in **English**: short, imperative mood (`add`, `fix`, `update`), lowercase, no trailing period.
- One meaningful change per commit. Mark a breaking change with `!` after the type, for example `feat!: change schema`.
- Never commit `.env`, API keys, passwords, or anything under `data/`.

## Pull requests

1. Update your branch with `main` before opening a PR to reduce conflicts:
   ```bash
   git fetch origin
   git rebase origin/main
   ```
2. Push and open a PR into `main`. The PR title follows Conventional Commits and is written in English, because PRs are **squash merged** and the title becomes the commit on `main`.
3. Fill in the PR template. Keep each PR small and focused on one thing.
4. Agreed rule (not enforced by GitHub): merge only when CI is green and at least one teammate has approved. Never merge a PR with a red CI run.
5. Delete the branch after merging.

If there are conflicts, rebase onto `main`, resolve them locally, then push again (`git push --force-with-lease`, only on your own branch).

## Checks before opening a PR

Run from `backend/`, using the Python in the root `.venv`:

```bash
cd backend
../.venv/Scripts/python.exe -m ruff check .
../.venv/Scripts/python.exe -m ruff format --check .
../.venv/Scripts/python.exe -m mypy
../.venv/Scripts/python.exe -m pytest tests/unit -q
```

Install the test and lint tools as described in the [README](README.md).
