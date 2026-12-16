# Contributor Guide
### Initial Setup

1. **Fork and clone the repository**
   ```bash
   git clone https://github.com/<your-github-user>/forecast_evaluation.git
   cd forecast_evaluation
   git remote add upstream https://github.com/bank-of-england/forecast_evaluation.git
   ```

2. **Set up development environment**
   ```bash
   conda create --name forecast_evaluation 
   conda activate forecast_evaluation
   conda install pip
   pip install -e .[dev] # Install package in editable mode with dev dependencies
   ```

3. **Install the `pre-commit` and `commit-msg` Git hooks**
   ```bash
   pre-commit install
   ```
These hooks run Ruff, pytest and doctests, and check Conventional Commit messages.

4. **Verify installation**
   ```bash
   pytest -n auto
   ```

## Development Workflow

### Branch Strategy

- **`main`**: Production-ready code
- **Feature branches**: `feature/your-feature-name`
- **Bug fixes**: `fix/issue-description`
- **Documentation**: `docs/topic-name`

## Protected Branches and Pull Requests

Branch from `upstream/main`, push to your fork, and open a pull request targeting `main`.
Use [Conventional Commits](https://www.conventionalcommits.org/) for the PR title and each non-merge commit.
**Package quality** checks those messages, builds and installs the wheel, runs Ruff,
builds the Sphinx site and reports branch coverage. The **Ecosystem gate** reports
public API changes and runs OPERA's contract and pipeline tests against the candidate wheel.

### Creating a Feature Branch

```bash
git fetch upstream
git switch -c feature/your-feature-name upstream/main
```

### Keeping Your Branch Updated

```bash
git fetch upstream
git rebase upstream/main  # Run on your feature branch
```

### Commit your changes

```bash
git add .
git commit -m "feat: describe your change"
git push -u origin feature/your-feature-name
```

## Code Standards

### Code Style

We use **Ruff** for formatting and linting:

```bash
# Format code
ruff format 

# Check for issues
ruff check

# Auto-fix issues where possible
ruff check --fix
```

### Naming Conventions

- **Variables**: `snake_case`
- **Functions/methods**: `snake_case`
- **Classes**: `PascalCase`
- **Constants**: `UPPER_SNAKE_CASE`
- **Private functions/methods**: `_leading_underscore`

## Submitting Changes

### Before Submitting

1. **Open an issue** to discuss the bug or feature you want to work on.

2. **Use the issue number to create a branch; i.e. fix/#1-prior**

3. **Make your changes**

4. **Add a test covering the new feature**

5. **Set up the documentation**
   ```bash
    .\make.bat html
   ```

6. **Format, document and test the code**
   ```bash
   ruff format # format code
   ruff check # format code
   pytest -n auto
   
   cd docs
   .\make.bat html # update documentation
   ```

7. **Commit and push your changes**
   ```bash
   git add .
   git commit -m "fix: describe the correction"
   git push origin fix/#1-prior
   ```

8. **Submit a pull request to `main`.**

## Releases

Maintainers squash reviewed topic PRs into `main`.

Release Please opens a version and changelog PR on `main` and enables squash auto-merge.
The ecosystem tests do not run on release PRs; package quality still runs.
The default bump is a patch. To request another version, put `Release-As: x.y.z` in a
commit footer that reaches `main`.

Publishing the GitHub Release starts PyPI publication and Pages deployment independently.
After PyPI publication, the pin workflow opens or updates the `opera-eco` dependency PR.
Both release workflows can also be run manually for a specific Git ref.
For a manual PyPI release, use a release tag or commit SHA: the pin workflow
checks out the same ref again after publication, so a moving branch could point
to a different version.

Before the first release, maintainers must:

- Allow squash merging and auto-merge, and require the package-quality check on `main`.
- Configure `RELEASE_PLEASE_TOKEN` so the bot can manage release PRs, labels and releases
  and trigger follow-on workflows. Keep `OPERA_ECO_PR_TOKEN` for pin PRs in `opera-eco`.
- Set the PyPI trusted publisher to this repository's `publish-pypi.yml` workflow and
  `pypi` environment. Set the Pages build source to **GitHub Actions**.