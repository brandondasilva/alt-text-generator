# alt-text-generator

Generate complete, length-aware alt text for images with a vision model: a local
[Ollama](https://ollama.com) model by default, or any OpenAI-compatible API.

Give it an image (a URL, a local file, a `data:` URL or raw bytes) and it returns
alt text written for where it will be published: a web page, a social media post,
or both. Use it from the command line, from Python, or from any automation that
can run a command and read JSON (Node-RED, n8n, shell scripts, CI jobs).

```console
$ alt-text https://example.com/bike.jpg --max-chars 125
{"success": true, "alt_text": "A red bicycle leans against a brick wall beside a blue door.", ...}
```

- **Never truncated.** A character limit is given to the model as a constraint. If
  a draft runs over, it is sent back to be rewritten until it fits; the text is
  never cut off mid-sentence or ended with "...".
- **Web, social or both.** Concise alt text for web pages, fuller descriptions
  (including any text in the image) for social posts, or one of each in a
  single run, each with its own limit.
- **Safe to publish anywhere.** Output is plain ASCII by default, with no emoji,
  markdown, hashtags, "Image of..." framing, or model commentary.
- **One dependency.** Only [Pillow](https://python-pillow.org); HEIC/HEIF
  (iPhone photos) is an optional extra.
- **Ready for untrusted input.** Opt-in settings block private-network URLs and
  local files for webhooks, forms and bots.

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Image sources](#image-sources)
- [Targets: web, social or both](#targets-web-social-or-both)
- [Character limits](#character-limits)
- [Providers](#providers)
- [Python API](#python-api)
- [JSON payloads and automation](#json-payloads-and-automation)
- [Output](#output)
- [Settings reference](#settings-reference)
- [Security](#security)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [License](#license)

## Install

Requires Python 3.10 or newer.

```bash
pip install alt-text-generator
pip install "alt-text-generator[heif]"     # adds HEIC/HEIF support (iPhone photos)
```

For a local model, install [Ollama](https://ollama.com) and pull a vision model.
The default is `qwen3.5:4b`:

```bash
ollama pull qwen3.5:4b
```

To use a hosted model instead, see [Providers](#providers).

## Quick start

```bash
alt-text https://example.com/photo.jpg                     # web alt text, no length limit
alt-text ~/Pictures/photo.jpg --max-chars 150              # local file, at most 125 characters
alt-text photo.jpg --target social                         # fuller description for a social post
alt-text photo.jpg --target both --max-chars-web 150       # one of each
alt-text photo.jpg --context "concert photography"         # a hint about the image
alt-text < photo.jpg                                       # image bytes on stdin
```

`alt-text` prints one JSON object on stdout, on success and on failure. Read
`alt_text` for the description, or `error` and `error_code` if `success` is
`false`. `python -m alt_text_generator` works the same way.

## Image sources

| Source | Example | `source_type` |
|---|---|---|
| Web URL (http or https) | `https://example.com/a.jpg`, `//cdn.example.com/a.jpg` | `url` |
| Local path, absolute or relative | `~/Pictures/a.jpg`, `./a.png` | `file` |
| `file://` URL | `file:///home/me/a.jpg` | `file` |
| `data:` URL | `data:image/png;base64,iVBORw0KG...` | `data` |
| Raw image bytes on stdin, or `bytes` in Python | `alt-text < a.jpg` | `bytes` |

Supported formats are JPEG, PNG, WebP, GIF, BMP and TIFF, plus HEIC/HEIF with the
`heif` extra and AVIF when your Pillow build includes it. The format is checked
from the file's contents, not just its name, so a PNG saved as `.jpg` still works
and a web page saved as `.jpg` is rejected. Images are downscaled (longest edge
1024 px by default) and re-encoded as JPEG before they are sent to the model.
Images are never upscaled.

Large `data:` URLs are best sent on stdin (alone or inside a JSON payload),
because operating systems limit the size of a single command-line argument.

## Targets: web, social or both

`--target` sets where the alt text will be published. The default is `web`.

| Target | Written for | With no character limit |
|---|---|---|
| `web` | Screen reader users on a web page. Leads with the important content, leaves out decorative detail, and includes text from the image only when it matters. | One or two concise sentences |
| `social` | People following a post who can't see the image. Describes it more fully, including visible expressions, mood or humour, and transcribes legible text in full (memes, screenshots, signs). | Two to four sentences |
| `both` | One of each, generated separately. | As above, for each |

With `both`, the top-level `alt_text` is the web description and the social one
is at `variants.social.alt_text`. `both` makes at least two model calls, so it
takes about twice as long.

## Character limits

```bash
alt-text photo.jpg --max-chars 150
alt-text photo.jpg --target both --max-chars-web 150 --max-chars-social 400
```

- `--max-chars` applies to every target. `0` (the default) means no limit.
- `--max-chars-web` and `--max-chars-social` set one target's own limit,
  overriding `--max-chars` for that target. `0` removes the limit for that target
  only. They apply whenever their target is generated, not only with `both`.
- If the first description is too long, it is sent back for a text-only rewrite.
  The image isn't sent again, so this is quick. `--attempts` (default 3) is the
  most model calls per target, the first one included.
- If nothing fits after every attempt, the full text is returned with
  `over_limit: true` and a `warning`. It is never cut to fit.

Common limits: many accessibility guides suggest keeping web alt text short
(around 125 characters is a common rule of thumb), while social platforms usually
allow far more. Check the limits of the platforms you publish to.

## Providers

### Ollama (default)

```bash
alt-text photo.jpg                                   # http://localhost:11434, qwen3.5:4b
alt-text photo.jpg --model llava --host gpu-box      # another model or machine
```

The host can be written the way Ollama itself reads `OLLAMA_HOST`: `gpu-box`,
`gpu-box:11434` and `0.0.0.0:11434` all work. `OLLAMA_HOST` and `OLLAMA_MODEL` are
read if set. If your Ollama sits behind an authenticating proxy, set
`ALT_API_KEY` and it is sent as a bearer token.

### OpenAI-compatible APIs

`--provider openai` works with OpenAI and with any server that implements the same
Chat Completions API, such as LM Studio, vLLM, llama.cpp's server, Ollama's own
`/v1` endpoint, and many hosted services. Point `--host` at the API base, the part
before `/chat/completions`.

```bash
export OPENAI_API_KEY=sk-...
alt-text photo.jpg --provider openai --model <vision model name>

alt-text photo.jpg --provider openai --host http://localhost:1234/v1 --model <name>   # LM Studio
```

There is no default model for this provider: every server names its models
differently, so `--model` (or `ALT_MODEL`) is required, and the model must accept
images. The host defaults to `https://api.openai.com/v1`, or `OPENAI_BASE_URL` if
set. If a model refuses `max_tokens` or `temperature` (as OpenAI's reasoning
models do), the call is retried with `max_completion_tokens` or without
`temperature`.

### API keys

Keys are read from the environment only: `ALT_API_KEY`, or the provider's own
variable (`OPENAI_API_KEY` for `openai`). In Python, `Settings(api_key=...)` also
works. There is deliberately no `--api-key` flag, because other users of the
machine can see command-line arguments in the process list, and a JSON payload
can never supply one. The key never appears in the output or in error messages.

### Adding a provider

A provider is a small class with one method. Subclass `Provider`, implement
`generate`, and register it:

```python
from alt_text_generator import ModelReply, Provider, register_provider


@register_provider
class MyCloudProvider(Provider):
    """Describe images with MyCloud's vision API."""

    name = "mycloud"                         # --provider mycloud
    default_host = "https://api.mycloud.example/v1"
    default_model = "vision-large"           # or None to make --model required
    api_key_env = "MYCLOUD_API_KEY"          # read after ALT_API_KEY

    def generate(self, request):
        """Send one request and return the reply.

        request.prompt is the full prompt, request.image_b64 the image as a
        base64 JPEG (None for text-only rewrite passes), request.max_tokens the
        token cap (-1 for none) and request.temperature the sampling temperature.
        """
        ...  # call the API with self.host, self.model, self.api_key, self.timeout
        return ModelReply(text="...", done_reason="stop")   # or "length" if cut off
```

`post_json` in `alt_text_generator.providers` is a small helper for JSON-over-HTTP
calls. To make a provider available from the command line without code, publish
it in a package that declares an entry point:

```toml
[project.entry-points."alt_text_generator.providers"]
mycloud = "mypackage.provider:MyCloudProvider"
```

## Python API

```python
from alt_text_generator import Settings, generate_alt_text

result = generate_alt_text("photo.jpg", max_chars=125)
if result["success"]:
    print(result["alt_text"])
else:
    print(result["error_code"], result["error"])
```

`generate_alt_text(source, settings=None, *, environ=None, raise_on_error=False, **overrides)`

- `source`: a URL, a path (`str` or `pathlib.Path`), a `file://` or `data:` URL,
  or the image's bytes.
- `settings`: a `Settings` object. Every field is optional and matches a
  command-line flag (`provider`, `model`, `host`, `api_key`, `target`,
  `max_chars`, `max_chars_web`, `max_chars_social`, `context`, `allow_unicode`,
  `attempts`, `timeout`, `max_edge`, `block_private_urls`, and so on).
- `**overrides`: shortcuts for `Settings` fields, applied on top of `settings`.
- `environ`: where settings are read from. Defaults to `os.environ`; pass `{}` to
  ignore the environment.
- `raise_on_error`: raise `ImageError` (with `.code` and `.result`) instead of
  returning a failed result.

It returns the same dict the command line prints. Settings given in code outrank
environment variables, as command-line flags do.

```python
from pathlib import Path
from alt_text_generator import Settings, generate_alt_text

social = Settings(target="both", max_chars_web=125, max_chars_social=500)
for path in Path("photos").glob("*.jpg"):
    result = generate_alt_text(path, social)
    print(path.name, result["variants"]["web"]["alt_text"])

cloud = Settings(provider="openai", model="<vision model name>")
result = generate_alt_text(Path("photo.jpg").read_bytes(), cloud)
```

## JSON payloads and automation

Instead of a bare source, pass one JSON object, as an argument or on stdin:

```bash
alt-text '{"url": "https://example.com/a.jpg", "max_chars": 150, "context": "a gig"}'
echo '{"path": "photo.jpg", "target": "both", "max_chars_web": 150}' | alt-text
```

- The source can be under `url`, `image_url`, `path`, `file`, `thumbnail`,
  `value` or `payload`.
- A payload can set `target`, `max_chars`, `max_chars_web`, `max_chars_social`,
  `context`, `allow_unicode`, `attempts`, `model`, `host`, `provider`,
  `keep_alive`, `num_ctx`, `num_predict`, `timeout`, `fetch_timeout`, `max_mb`,
  `max_edge` and `dry_run`.
- It can't set API keys or security settings. See [Security](#security).
- Command-line flags beat payload values, which beat environment variables.

### Exit status

| Status | Meaning |
|---|---|
| `0` | Success |
| `1` | The request failed. The JSON is still printed; see `error_code`. |
| `2` | Invalid command-line flags (argparse prints usage to stderr) |

Some runners treat any non-zero status as a crash and discard the output. Pass
`--exit-zero` or set `ALT_EXIT_ZERO=1` to always exit 0, and branch on `success`
instead. Diagnostics go to stderr, prefixed `[alt-text]`; stdout only ever holds
the JSON, with no trailing newline.

### Node-RED

Use an **exec** node with the command `alt-text --exit-zero` and "append
msg.payload" enabled, then a **json** node. Send either a bare URL or a JSON
payload as `msg.payload`. If `alt-text` isn't on Node-RED's `PATH` (for example
when installed in a virtual environment), use the full path, such as
`/path/to/venv/bin/alt-text --exit-zero`.

## Output

```json
{
  "success": true,
  "alt_text": "A red bicycle leans against a brick wall beside a blue door.",
  "char_count": 60,
  "max_chars": 125,
  "over_limit": false,
  "complete": true,
  "warning": null,
  "error": null,
  "error_code": null,
  "source_url": "https://example.com/bike.jpg",
  "source_type": "url",
  "model": "qwen3.5:4b",
  "version": "0.1.0",
  "variants": {
    "web": {"alt_text": "A red bicycle leans against a brick wall beside a blue door.",
            "char_count": 60, "max_chars": 125, "over_limit": false, "complete": true, "warning": null},
    "social": {"alt_text": "A bright red bicycle leans against a weathered brick wall next to a blue door with a brass handle. A small sign above the door reads Open.",
               "char_count": 138, "max_chars": null, "over_limit": false, "complete": true, "warning": null}
  },
  "image": {"source_format": "JPEG", "source_width": 4032, "source_height": 3024, "width": 1024,
            "height": 768, "resized": true, "scale": 0.5079, "bytes": 51370,
            "content_type": "image/jpeg", "declared_ext": "jpg"},
  "metrics": {"done_reason": "stop", "eval_count": 34, "prompt_eval_count": 1103, "total_duration_ms": 1840, "...": "..."},
  "attempts": [
    {"target": "web", "attempt": 1, "kind": "generate", "chars": 60, "fit": true, "done_reason": "stop", "...": "..."},
    {"target": "social", "attempt": 1, "kind": "generate", "chars": 138, "fit": true, "done_reason": "stop", "...": "..."}
  ],
  "effective_options": {"target": "both", "max_chars_web": 125, "provider": "ollama", "...": "..."},
  "timings_ms": {"download": 212, "resize": 87, "model": 3650, "total": 3951}
}
```

| Field | Meaning |
|---|---|
| `success` | `true` if alt text was produced (or the dry run passed) |
| `alt_text`, `char_count`, `max_chars`, `over_limit`, `complete` | The headline description: web when web is included, otherwise social. `complete` is `false` if the model stopped at its token or context limit. |
| `warning` | Why the text may not be what you asked for (over the limit, or cut off by the model), or `null`. With `both`, each warning is prefixed `web:` or `social:`. |
| `error`, `error_code` | Why the request failed, or `null` (see the table below) |
| `source_url`, `source_type` | Where the image came from: the final URL after redirects, or the absolute file path. `null` for `data:` URLs and bytes. |
| `variants` | One entry per target: `alt_text`, `char_count`, `max_chars`, `over_limit`, `complete`, `warning` |
| `image` | The original and resized size, format and byte count |
| `metrics` | Token counts and timings from the last model call |
| `attempts` | One entry per model call: its target, kind (`generate` or `condense`), length and whether it fit |
| `effective_options` | Every setting as finally resolved (never the API key) |
| `timings_ms` | `download` (URLs) or `read` (other sources), then `resize`, `model` and `total` |

| `error_code` | Meaning |
|---|---|
| `invalid_config` | A setting can't be used: a malformed environment variable or `Settings` value, an unknown provider, a bad host, or no model for a provider without a default |
| `invalid_url` | Empty or malformed input: bad JSON, an unsupported URL scheme, a malformed `data:` URL, or a payload value of the wrong type |
| `blocked` | Refused by a security setting, or a redirect to a non-http(s) URL |
| `file_not_found` | A local path or `file://` URL points at nothing |
| `file_unreadable` | The path exists but isn't a readable, non-empty regular file |
| `unsupported_type` | The extension, media type or actual format isn't accepted (video, PDF, SVG, ...) |
| `download_failed` | An HTTP error, a connection failure or an empty response |
| `too_large` | The image exceeds `--max-mb` |
| `not_an_image` | The bytes aren't a recognisable or decodable image |
| `missing_dependency` | Pillow isn't installed |
| `model_error` | The model server failed, refused the request or couldn't be reached |
| `empty_response` | The model returned no usable text |
| `unexpected` | A bug. Please [open an issue](https://github.com/brandondasilva/alt-text-generator/issues). |

## Settings reference

Precedence: command-line flag > JSON payload > environment variable > default.
`alt-text --help` lists every flag.

| Flag | Environment | Default | |
|---|---|---|---|
| `--target` | `ALT_TARGET` | `web` | `web`, `social` or `both` |
| `--max-chars` | `ALT_MAX_CHARS` | `0` | Limit for every target; `0` = none |
| `--max-chars-web` | `ALT_MAX_CHARS_WEB` | unset | Web's own limit |
| `--max-chars-social` | `ALT_MAX_CHARS_SOCIAL` | unset | Social's own limit |
| `--context` | | | A hint about the image |
| `--allow-unicode` | `ALT_ALLOW_UNICODE` | off | Keep non-ASCII characters |
| `--attempts` | `ALT_ATTEMPTS` | `3` | Most model calls per target |
| `--provider` | `ALT_PROVIDER` | `ollama` | `ollama`, `openai` or a plugin |
| `--model` | `ALT_MODEL`, `OLLAMA_MODEL` | `qwen3.5:4b` (Ollama) | Required for `openai` |
| `--host` | `ALT_HOST`, `OLLAMA_HOST`, `OPENAI_BASE_URL` | per provider | The provider's base URL |
| | `ALT_API_KEY`, `OPENAI_API_KEY` | | API key (environment only) |
| `--keep-alive` | `OLLAMA_KEEP_ALIVE` | `30m` | How long Ollama keeps the model loaded |
| `--num-ctx` | `ALT_NUM_CTX` | `8192` | Ollama context window |
| `--num-predict` | `ALT_NUM_PREDICT` | derived | Token cap; `-1` = none. By default none, or derived from the limit. |
| `--timeout` | `ALT_TIMEOUT` | `300` | Seconds per model call |
| `--max-edge` | `ALT_MAX_EDGE` | `1024` | Longest edge in pixels sent to the model |
| `--max-mb` | `ALT_MAX_MB` | `25` | Size cap for the image, in MB |
| `--fetch-timeout` | `ALT_FETCH_TIMEOUT` | `60` | Seconds for downloading an image URL |
| | `ALT_ALLOWED_EXT` | all supported | Comma-separated formats to accept, e.g. `jpg,png` |
| `--block-private-urls` | `ALT_BLOCK_PRIVATE_URLS` | off | See [Security](#security) |
| `--block-local-files` | `ALT_BLOCK_LOCAL_FILES` | off | See [Security](#security) |
| `--dry-run` | | off | Load and resize, but skip the model |
| `--exit-zero` | `ALT_EXIT_ZERO` | off | Always exit with status 0 |

Booleans accept `1`/`0`, `true`/`false`, `yes`/`no` and `on`/`off`. When a
provider's own variable and an `ALT_*` one are both set, the `ALT_*` one wins.

## Security

By default the tool trusts its input, which suits your own scripts and files. If
the input comes from someone else (a webhook, a form, a chat bot), turn on:

- `--block-private-urls` (`ALT_BLOCK_PRIVATE_URLS=1`): refuses image URLs that
  resolve to private, loopback, link-local or other non-public addresses, such as
  `localhost`, `192.168.x.x` or the cloud metadata service at `169.254.169.254`.
  Every redirect is checked again, and the connection goes to the exact address
  that was checked, so DNS tricks can't get around it. It also stops payloads
  from changing `host` or `provider`.
- `--block-local-files` (`ALT_BLOCK_LOCAL_FILES=1`): refuses local paths and
  `file://` URLs.

These can only be turned on by a flag or an environment variable, never by a
payload. Some protections are always on:

- Redirects may only lead to http(s) URLs.
- Downloads, files and stdin are size-capped (`--max-mb`), and special files such
  as `/dev/zero` are refused.
- A payload can never supply an API key. While a key is configured, a payload
  can't change `host` or `provider`, so it can't send the key somewhere else.

Images sent to a hosted provider leave your machine, and are handled under that
provider's terms. The default Ollama setup keeps everything local.

## Limitations

- **Models make mistakes.** Alt text is only as accurate as the model: small
  models misread text, numbers and times (a clock reading "7:65", say), and any
  model can miss what matters about an image. Review alt text before publishing
  where accuracy matters.
- **Low character limits and small models.** The lower `--max-chars` is, the more
  often small local models (seen with `qwen3.5:4b`) add a character count such as
  "(125 characters exactly)" or think out loud ("Wait, let me recount..."). The
  prompt asks them not to, and the cleanup removes these notes before the length
  is checked. Models also can't count characters reliably, so a small model may
  not get under a strict limit within the default attempts, and you get the full
  text with `over_limit: true` and a warning. Raise `--attempts`, loosen the
  limit, or use a larger model. As a result, all the examples on the low-end are
  defaulted to 150 characters.
- **ASCII by default removes some text.** Accents and typographic punctuation are
  converted (`cafe`, `'`, `-`, `...`), but text in non-Latin scripts read from an
  image, such as Japanese signage, has no ASCII form and is removed. Use
  `--allow-unicode` if your platforms handle Unicode.
- **`both` takes twice as long,** because each target is generated separately.
- **Platform support.** Tested on Linux and macOS with Python 3.10 to 3.14.
  Windows isn't covered by CI yet.

## Contributing

Bug reports, fixes and new providers are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md) for how to set up, test and submit changes,
and [CHANGELOG.md](CHANGELOG.md) for what changed in each release.

## License

[MIT](LICENSE)
