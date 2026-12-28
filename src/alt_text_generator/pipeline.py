"""The end-to-end run: input -> resolve -> load -> verify -> resize -> model.

The description is always returned whole: nothing here ever slices the text or
appends "...". A character limit is a constraint handed to the model - if a pass
overshoots, the draft is fed back for a concise rewrite until it fits.
"""

from __future__ import annotations

import base64
import time

from ._version import __version__
from .config import load_env, mb_to_bytes
from .errors import ImageError, log
from .imaging import prepare_image, sniff_image
from .options import apply_options, parse_input, read_payload
from .prompts import (
    CONDENSE_TEMPLATE,
    PROMPT_TEMPLATE,
    _charset_rule,
    _length_rule,
    _limit_tokens,
    clean_text,
)
from .providers.ollama import call_ollama
from .sources import (
    check_detected_format,
    check_source_policy,
    gate_source,
    load_source,
    resolve_source,
)


def run(args) -> dict:
    """Run one alt-text request from start to finish.

    Stages: read settings from the environment, read the input (argv,
    ``--url``, or stdin), merge options, resolve the image source (web URL,
    local file, ``file://`` URL, ``data:`` URL, or raw bytes piped to stdin),
    apply the security policy and check its declared type, load the bytes,
    confirm by signature that they are an allowed image format, resize, then
    generate.

    When ``max_chars`` is set and the first description overshoots, it is fed
    back for text-only condense passes, up to ``attempts`` model calls in total.
    With no limit, a reply cut off by the context window is retried with the
    window doubled. The final text is never truncated, and is plain ASCII
    unless ``allow_unicode`` is set. Unless ``num_predict``
    is set explicitly, generation is unlimited, or capped by a token budget
    derived from ``max_chars`` when one is set.

    Args:
        args: Namespace from ``cli.parse_args``. Options still unset are resolved
            in place by ``options.apply_options``.

    Returns:
        The result dict that the CLI prints as JSON. Key fields: ``success``,
        ``alt_text``, ``char_count``, ``over_limit``, ``complete``, ``warning``,
        ``error``, ``error_code``, ``source_url`` (final URL or absolute file
        path; ``None`` for ``data:`` URLs and raw bytes), ``source_type``
        (``"url"``, ``"file"``, ``"data"`` or ``"bytes"``; ``None`` if the input
        couldn't be resolved), ``model``, ``image`` (resize details), ``ollama``
        (last call's metrics), ``attempts`` (one entry per model call),
        ``effective_options`` and ``timings_ms`` (``download`` for web URLs or
        ``read`` for other sources, then ``resize``, ``model`` and ``total``).

    This function never raises: every failure is reported through ``success``,
    ``error`` and ``error_code``.
    """
    output = {
        "success": False,
        "alt_text": "",
        "char_count": 0,
        "max_chars": None,
        "over_limit": False,
        "complete": False,
        "warning": None,
        "error": None,
        "error_code": None,
        "source_url": None,
        "source_type": None,
        "model": None,
        "version": __version__,
        "image": {},
        "ollama": {},
        "attempts": [],
        "effective_options": {},
        "timings_ms": {},
    }
    started = time.perf_counter()

    try:
        # 1. settings, input and options: environment, JSON token, bare source
        #    string, raw stdin bytes, CLI flags
        env = load_env()
        stdin_cap = mb_to_bytes(args.max_mb) if args.max_mb else env["max_bytes"]
        raw_payload = args.url_flag or args.url or read_payload(stdin_cap)
        if isinstance(raw_payload, bytes):
            source_raw, opts = raw_payload, {}
        else:
            source_raw, opts = parse_input(raw_payload)
        apply_options(args, opts, env)

        # no explicit token cap: unlimited, or derived from the character budget
        if args.num_predict is not None:
            num_predict = args.num_predict
        else:
            num_predict = _limit_tokens(args.max_chars) if args.max_chars else -1

        output["model"] = args.model
        output["max_chars"] = args.max_chars or None
        output["effective_options"] = {
            "max_chars": args.max_chars or None,
            "context": args.context or None,
            "attempts": args.attempts,
            "max_edge": args.max_edge,
            "num_ctx": args.num_ctx,
            "num_predict": num_predict,
            "timeout": args.timeout,
            "fetch_timeout": args.fetch_timeout,
            "max_mb": args.max_mb,
            "keep_alive": args.keep_alive,
            "host": args.host,
            "model": args.model,
            "block_private_urls": args.block_private_urls,
            "block_local_files": args.block_local_files,
            "allow_unicode": args.allow_unicode,
            "dry_run": bool(args.dry_run),
        }

        source = resolve_source(source_raw)
        output["source_type"] = source.source_type
        output["source_url"] = source.location
        is_url = source.source_type == "url"
        check_source_policy(source, block_local_files=args.block_local_files)
        gate_source(source, env["allowed_ext"])

        # 2. load: size-capped download, file read, or data: decode (memory only)
        t0 = time.perf_counter()
        loaded = load_source(source, args.max_bytes, args.fetch_timeout,
                             block_private_urls=args.block_private_urls)
        image_bytes, ctype = loaded.data, loaded.content_type
        output["timings_ms"]["download" if is_url else "read"] = round((time.perf_counter() - t0) * 1000)

        # 3. confirm by file signature, not just by name or media type
        sniffed = sniff_image(image_bytes[:16])
        if sniffed is None:
            what = "downloaded bytes are" if is_url else f"{source.source_type} contents are"
            raise ImageError(
                "not_an_image",
                f"{what} not a recognised image (Content-Type '{ctype or 'none'}')",
            )
        check_detected_format(sniffed, env["allowed_ext"])
        output["source_url"] = loaded.location or source.location

        # 4. downscale for the model
        t0 = time.perf_counter()
        prepared, meta = prepare_image(image_bytes, args.max_edge)
        meta["source_format"] = meta.get("source_format") or sniffed.upper()
        meta["content_type"] = ctype or None
        meta["declared_ext"] = source.declared_ext
        output["image"] = meta
        output["timings_ms"]["resize"] = round((time.perf_counter() - t0) * 1000)

        if args.dry_run:
            output["success"] = True
            output["timings_ms"]["total"] = round((time.perf_counter() - started) * 1000)
            return output

        # 5. generate, then condense if the model overshoots the requested budget
        hint = f"- Context hint: {args.context.strip()}.\n" if args.context.strip() else ""
        charset_rule = _charset_rule(args.allow_unicode)
        prompt = PROMPT_TEMPLATE.format(
            length_rule=_length_rule(args.max_chars), charset_rule=charset_rule, extra=hint
        )
        image_b64 = base64.b64encode(prepared).decode("ascii")
        num_ctx = args.num_ctx

        text, metrics = "", {}
        model_started = time.perf_counter()

        for attempt in range(1, args.attempts + 1):
            fresh = attempt == 1
            if fresh:
                raw, metrics = call_ollama(
                    prompt, image_b64=image_b64, model=args.model, host=args.host,
                    keep_alive=args.keep_alive, timeout=args.timeout,
                    num_ctx=num_ctx, num_predict=num_predict,
                )
            elif args.max_chars:
                # text-only rewrite of our own draft - no image, no vision prefill cost
                raw, metrics = call_ollama(
                    CONDENSE_TEMPLATE.format(
                        max_chars=args.max_chars, charset_rule=charset_rule, draft=text
                    ),
                    image_b64=None, model=args.model, host=args.host,
                    keep_alive=args.keep_alive, timeout=args.timeout,
                    num_ctx=max(2048, num_ctx), num_predict=num_predict, temperature=0.15,
                )
            else:
                # no limit set: the only stop can be the context window, so widen it
                num_ctx *= 2
                raw, metrics = call_ollama(
                    prompt, image_b64=image_b64, model=args.model, host=args.host,
                    keep_alive=args.keep_alive, timeout=args.timeout,
                    num_ctx=num_ctx, num_predict=num_predict,
                )

            candidate = clean_text(raw, allow_unicode=args.allow_unicode)
            fits = not args.max_chars or len(candidate) <= args.max_chars
            finished = metrics.get("done_reason") != "length"
            metrics.update({
                "attempt": attempt,
                "chars": len(candidate),
                "fit": fits,
                "kind": "generate" if fresh else "condense",
            })
            output["attempts"].append({
                k: metrics.get(k) for k in
                ("attempt", "kind", "chars", "fit", "done_reason", "eval_count", "total_duration_ms")
            })

            if candidate:
                text = candidate
            if text and fits and finished:
                break

            if (time.perf_counter() - model_started) > args.timeout * 1.5:
                log("stopping retries - time budget spent")
                break

        output["timings_ms"]["model"] = round((time.perf_counter() - model_started) * 1000)
        output["ollama"] = metrics

        # 6. return the text exactly as produced - no cap, no cut, no ellipsis
        if not text:
            raise ImageError("empty_response", "model returned no usable description")

        output["alt_text"] = text
        output["char_count"] = len(text)
        output["complete"] = metrics.get("done_reason") != "length"

        if args.max_chars and len(text) > args.max_chars:
            output["over_limit"] = True
            output["warning"] = (
                f"model did not fit the {args.max_chars}-char budget after "
                f"{len(output['attempts'])} attempt(s); returned the full {len(text)} chars "
                "untruncated - raise --attempts or loosen --max-chars"
            )
            log(output["warning"])
        elif not output["complete"]:
            output["warning"] = (
                f"generation ended at the context limit (num_ctx={metrics.get('num_ctx')}); "
                "text is complete as returned but may be shorter than intended"
            )
            log(output["warning"])

        output["success"] = True

    except ImageError as exc:
        output["error"] = str(exc)
        output["error_code"] = exc.code
        log(f"{exc.code}: {exc}")
    except Exception as exc:  # noqa: BLE001 - never raise into the caller
        output["error"] = f"{type(exc).__name__}: {exc}"
        output["error_code"] = "unexpected"
        log(output["error"])

    output["timings_ms"]["total"] = round((time.perf_counter() - started) * 1000)
    return output
