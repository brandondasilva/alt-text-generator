# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/). Before 1.0, a minor release (0.x.0)
may include breaking changes; they are always listed under **Changed** or
**Removed**.

## [Unreleased]

## [0.1.0] - 2026-12-28

The first packaged release. Earlier versions were a single script,
`alt_text_generator.py`; the notes below say what changed for its users.

### Added

- An installable package (`pip install alt-text-generator`) with the `alt-text`
  command, `python -m alt_text_generator`, and a Python API: `generate_alt_text()`
  with a `Settings` object.
- Image sources beyond web URLs: local paths, `file://` URLs, `data:` URLs, and
  raw image bytes on stdin. The new `source_type` field says which was used.
- HEIC/HEIF support with the `heif` extra, and AVIF when Pillow supports it.
- Targets: `--target web|social|both`. Each has its own prompt, and `both`
  returns one description of each under the new `variants` field.
- Per-target character limits: `--max-chars-web` and `--max-chars-social`.
- Providers: an OpenAI-compatible provider (`--provider openai`) alongside
  Ollama, and a `Provider` interface with `register_provider()` and an entry-point
  group for adding more.
- Generic settings `ALT_PROVIDER`, `ALT_HOST`, `ALT_MODEL` and `ALT_API_KEY`. API
  keys are read from the environment or Python only.
- Security settings for untrusted input: `--block-private-urls` and
  `--block-local-files`, with matching environment variables.
- Settings that previously had no flag or variable: `--fetch-timeout`,
  `--max-mb` per request, `--allow-unicode`, `--exit-zero`, `--version`.
- `--help` names the environment variable behind each option.

### Changed

- **Exit status:** the command now exits 1 when a request fails; it used to
  always exit 0. Pass `--exit-zero` or set `ALT_EXIT_ZERO=1` to keep the old
  behaviour. The JSON is printed either way.
- **Default prompt:** the default target is `web`, which asks for one or two
  concise sentences. The old prompt, written for both websites and social media,
  asked for two or three, so default alt text is now shorter. Use
  `--target social` for fuller descriptions.
- **Plain ASCII output:** alt text, warnings and error messages are plain ASCII
  by default. Typographic quotes, dashes and accented letters are converted, and
  characters with no ASCII form are removed. Use `--allow-unicode` to keep them.
- **Output fields:** the `ollama` field is now `metrics`, holding the last model
  call's metrics whichever provider ran. New fields are `source_type`,
  `variants`, `target` in each `attempts` entry, and `target`, `provider`,
  `max_chars_web`, `max_chars_social`, `fetch_timeout`, `max_mb`,
  `allow_unicode`, `block_private_urls` and `block_local_files` in
  `effective_options`.
- **Host setting:** written as `host:port` or Ollama's bind form (`0.0.0.0:11434`)
  now works. `ALT_HOST` is checked first, then the provider's own variable
  (`OLLAMA_HOST` for Ollama).
- The default `--max-edge` is 1024 px; it was 1028, a typo.
- Malformed environment variables are reported as `invalid_config` in the JSON
  instead of crashing on start.

### Fixed

- `ALT_MAX_CHARS` was ignored; it now applies.
- `--num-predict` was overridden whenever a character limit was set; an explicit
  value is now always used.
- Emoji made of several characters (skin tones, flags, keycaps, joined
  sequences) could leave invisible characters behind; all are removed now.
- Length notes ("(124 characters)") and self-talk ("Wait, let me recount...")
  that models add after the description are removed before the length check, so
  they no longer push text over the limit.
- Ollama builds that reject the `think` option are retried without it.
- Redirects to non-http(s) URLs, such as `ftp://`, are refused.

### Removed

- The `alt_text_generator.py` script in the repository root. Replace
  `python3 /path/to/alt_text_generator.py ...` with `alt-text --exit-zero ...`
  (or `python -m alt_text_generator --exit-zero ...`). The input and JSON output
  are otherwise unchanged apart from the notes above.

[Unreleased]: https://github.com/brandondasilva/alt-text-generator/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/brandondasilva/alt-text-generator/releases/tag/v0.1.0
