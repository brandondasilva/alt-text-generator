# Contributing

Thanks for helping. Bug reports, fixes, new providers and documentation
improvements are all welcome.

## Reporting a problem

[Open an issue](https://github.com/brandondasilva/alt-text-generator/issues) with:

- the command or Python call you ran, and the JSON result (remove anything
  private, such as URLs or file paths);
- your provider and model, e.g. Ollama with `qwen3.5:4b`;
- `alt-text --version` and your Python version and operating system.

For a security problem, please don't open a public issue. Use GitHub's
[private vulnerability reporting](https://github.com/brandondasilva/alt-text-generator/security/advisories/new)
instead.

## Setting up

```bash
git clone https://github.com/brandondasilva/alt-text-generator.git
cd alt-text-generator
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[dev,heif]"
```

`-e` installs the package in editable mode, so the `alt-text` command runs your
working copy. `dev` adds pytest and ruff; `heif` adds HEIC support, so its tests
run too.

## Checks

Run both before sending a change. CI runs the same ones on every pull request.

```bash
ruff check .      # lint, import order and docstrings
pytest            # the full suite, in a few seconds
```

The tests never touch the real network or a real model. `tests/conftest.py`
provides a local `FakeServer` that plays the image host, Ollama and an
OpenAI-compatible API, and an autouse fixture that clears `ALT_*`, `OLLAMA_*` and
`OPENAI_*` variables so your own settings can't affect results. Tests that need
an optional decoder (HEIC, AVIF) are skipped when it isn't installed.

## Code style

- **Docstrings on everything.** Every module, class and function, in `src` and in
  `tests`, has a [Google-style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings)
  docstring saying what it does, with `Args`, `Returns` and `Raises` sections
  where they apply. Test docstrings say what behaviour the test protects. Ruff
  checks this.
- **One runtime dependency.** The package depends only on Pillow. Please don't
  add another without discussing it in an issue first; optional extras are fine.
- **Python 3.10+.** Lines are up to 110 characters.
- **The output contract.** The JSON keys, error codes and exit statuses are what
  users' automations depend on. Adding a field is fine; renaming or removing one
  is a breaking change and must be listed in the CHANGELOG.
- **Generated text rules.** Alt text must never contain emoji, and is plain ASCII
  unless `allow_unicode` is set. Changes to prompts or cleanup (`prompts.py`)
  should keep both, and add tests with the model output that prompted the change.

## Project layout

```text
src/alt_text_generator/
  api.py          generate_alt_text() and Settings: the Python API
  cli.py          the alt-text command: flags, help text, exit status
  pipeline.py     one request from start to finish, shared by the CLI and the API
  options.py      reading payloads and stdin, and merging settings by precedence
  config.py       defaults and environment variables
  sources.py      resolving and loading URLs, files, data: URLs and bytes
  network.py      downloads with redirect checks and private-network blocking
  imaging.py      format sniffing, resizing and re-encoding
  prompts.py      prompt presets per target, and cleanup of model output
  errors.py       ImageError and its codes
  providers/      the Provider interface, the registry, Ollama and OpenAI adapters
tests/            one test file per module, plus conftest.py
```

## Adding a provider

Most hosted models work through the existing `openai` provider. A new built-in
provider makes sense for an API that isn't OpenAI-compatible:

1. Add `providers/<name>.py` with a `Provider` subclass. Set `name`,
   `default_host`, `default_model` (or `None`), and the `host_env`, `model_env`
   and `api_key_env` variables it reads, then implement `generate`. Use
   `post_json` for HTTP, and raise `ImageError("model_error", ...)` on failure,
   never including the API key in a message.
2. Register it in `providers/__init__.py`.
3. Add tests in `tests/test_providers.py`, with a fake endpoint in
   `conftest.py`, covering the request shape, the reply mapping, and error
   handling.
4. Document it in the README's Providers section.

A provider that needs another dependency fits better in its own package, using
the `alt_text_generator.providers` entry point described in the README.

## Pull requests

- Keep each pull request to one change, with tests for anything it fixes or adds.
- Add a line under `## [Unreleased]` in `CHANGELOG.md` for anything users would
  notice.
- Make sure `ruff check .` and `pytest` pass.

## Releasing (maintainers)

1. Set the version in `src/alt_text_generator/_version.py`.
2. In `CHANGELOG.md`, rename `[Unreleased]` to the version and date, add a new
   empty `[Unreleased]` section, and update the links at the bottom.
3. Commit, push, and wait for CI to pass.
4. Create a GitHub release with the tag `v<version>` (e.g. `v0.1.0`).
   Publishing the release runs `.github/workflows/release.yml`, which checks that
   the tag matches the package version, builds the package, and uploads it to
   PyPI using trusted publishing (no API token is stored).
