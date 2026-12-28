# Contributing to sklearn-compat

## Development setup

This project uses [pixi](https://pixi.sh) for dependency management. Install pixi, then:

```bash
pixi run -e dev tests  # run tests
pixi run -e lint lint  # run linters
```

## Updating dependencies

### Python dependencies (`pyproject.toml`)

Dependabot automatically creates weekly PRs for Python dependencies. Review and merge them like any other PR.

### GitHub Actions (`.github/workflows/`)

Dependabot automatically creates weekly PRs for GitHub Actions. Actions are pinned by commit SHA (following [SPEC 8](https://scientific-python.org/specs/spec-0008/)). Review and merge them like any other PR.

### Pixi lock file (`pixi.lock`)

The `pixi.lock` file is **intentionally not auto-updated** by Dependabot. CI runs with `frozen: true` to ensure reproducible builds. Instead, update it manually when needed:

```bash
# Update all dependencies to latest compatible versions
pixi update

# Review the changes, run tests locally, then commit
pixi run -e ci-sklearn19 tests  # or any ci-* environment
git add pixi.lock
git commit -m "chore: update pixi.lock"
```

**When to update `pixi.lock`:**
- When a new scikit-learn version is released and you add a new `ci-sklearn1X` environment
- Periodically (e.g., monthly) to pick up bug fixes and security patches in transitive dependencies
- When a dependency has a known vulnerability

**Note:** Updating `pixi.lock` can introduce breaking changes in transitive dependencies. Always run the full test matrix locally before pushing.

## Branch protection

The `main` branch is protected:
- Pull requests require 1 approval, except `@glemaitre` can bypass the required-PR rule (including direct pushes)
- Stale reviews are dismissed when new commits are pushed
- Force pushes and branch deletions are blocked
- Linear history is required (no merge commits)
- Other rules apply to administrators as well
