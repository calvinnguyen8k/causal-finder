# Releasing causal-finder

Releases are built and published by `.github/workflows/release.yml` with PyPI
trusted publishing, so no PyPI token is stored anywhere. The workflow builds
the sdist and wheel, checks them with `twine check --strict`, installs the
wheel on Linux and Windows and runs an estimate against a known truth, and
only then publishes.

## One-time setup (the project owner)

1. **PyPI account.** Sign in to [pypi.org](https://pypi.org) (and
   [test.pypi.org](https://test.pypi.org), a separate account, for dry runs).
   Turn on two-factor authentication.
2. **Pending trusted publisher on PyPI.** The project does not exist yet, so
   add a *pending* publisher under Your account > Publishing
   ([docs](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)):
   - PyPI project name: `causal-finder`
   - Owner: `calvinnguyen8k`
   - Repository name: `causal-finder`
   - Workflow name: `release.yml`
   - Environment name: `pypi`
3. **The same on TestPyPI**, with environment name `testpypi`.
4. **GitHub environments.** In the repository, Settings > Environments, create
   `pypi` and `testpypi`. Adding yourself as a required reviewer on `pypi`
   makes every real publish wait for your click.
5. **Repository visibility.** The README and package metadata link to the
   GitHub repository. Those links work for others once the repository is
   public; the package itself installs either way.

## Dry run on TestPyPI

Actions > release > Run workflow, target `testpypi`. Then, in a fresh
environment:

```bash
pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ causal-finder
python -c "import causal_finder as cf; print(cf.__version__)"
```

A version can be uploaded to TestPyPI only once; bump the version (for
example `0.1.0rc1`) for another dry run.

## Release

1. Set `__version__` in `causal_finder/_version.py` and move the
   CHANGELOG.md heading from "unreleased" to the date.
2. Merge that to `main` with CI green.
3. Create the tag: on GitHub, Releases > Draft a new release, a new tag such
   as `v0.5.0` on `main`, then Publish release. (Or from a clone:
   `git tag v0.5.0 && git push origin v0.5.0`.) The workflow refuses a tag
   that does not match `__version__`.

A version published on PyPI cannot be replaced, only yanked; publish a new
version to fix a mistake.
