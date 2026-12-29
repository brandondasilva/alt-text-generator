"""The end-to-end run: input -> resolve -> load -> verify -> resize -> model.

The description is always returned whole: nothing here ever slices the text or
appends "...". A character limit is a constraint handed to the model - if a pass
overshoots, the draft is fed back for a concise rewrite until it fits.

``run`` serves the command line (it reads argv, stdin and JSON payloads);
``run_source`` serves the Python API. Both share every stage after the options
are settled.
"""

from __future__ import annotations

import base64
import time
from collections.abc import Callable, Mapping

from ._version import __version__
from .config import load_env, mb_to_bytes
from .errors import ImageError, log
from .imaging import prepare_image, sniff_image
from .options import apply_options, limit_for, parse_input, read_payload
from .prompts import CONDENSE_TEMPLATE, _charset_rule, _limit_tokens, build_prompt, clean_text, targets_for
from .providers import ModelReply, ModelRequest, Provider, get_provider
from .sources import (
    check_detected_format,
    check_source_policy,
    gate_source,
    load_source,
    resolve_source,
)


def run(args, *, environ: Mapping[str, str] | None = None) -> dict:
    """Run one command-line request: read the input, merge options, then generate.

    The input comes from argv, ``--url`` or stdin: a source string, a JSON
    payload, or raw image bytes. See ``_run`` for the stages that follow and the
    result returned.

    Args:
        args: Namespace from ``cli.parse_args``. Options still unset are resolved
            in place by ``options.apply_options``.
        environ: Environment to read settings from. Defaults to ``os.environ``.

    Returns:
        The result dict that the CLI prints as JSON. Never raises.
    """
    def prepare():
        env = load_env(environ)
        stdin_cap = mb_to_bytes(args.max_mb) if args.max_mb else env["max_bytes"]
        raw_payload = args.url_flag or args.url or read_payload(stdin_cap)
        if isinstance(raw_payload, bytes):
            source_raw, opts = raw_payload, {}
        else:
            source_raw, opts = parse_input(raw_payload)
        apply_options(args, opts, env)
        return source_raw, env

    return _run(args, prepare)


def run_source(source: str | bytes, args, *, environ: Mapping[str, str] | None = None,
               before: Callable[[], None] | None = None) -> dict:
    """Run one request for a source given directly, with no payload to parse.

    Used by the Python API: ``args`` plays the part of CLI flags (it outranks
    the environment), and nothing is read from stdin.

    Args:
        source: A source string (URL, path, ``file://`` or ``data:`` URL) or raw
            image bytes.
        args: Namespace with the same attributes ``cli.parse_args`` produces,
            plus ``api_key``. Resolved in place.
        environ: Environment to read settings from. Defaults to ``os.environ``;
            pass ``{}`` to ignore the environment.
        before: Called first, inside the error handling, so a failure it raises
            (such as a bad setting) is reported in the result.

    Returns:
        The result dict described in ``_run``. Never raises.
    """
    def prepare():
        if before:
            before()
        env = load_env(environ)
        apply_options(args, {}, env)
        return source, env

    return _run(args, prepare)


def make_provider(args) -> Provider:
    """Create the provider selected by a resolved namespace.

    Args:
        args: A namespace after ``options.apply_options``.

    Returns:
        A ready ``Provider`` instance.
    """
    return get_provider(args.provider)(
        host=args.host, model=args.model, api_key=args.api_key,
        timeout=args.timeout, keep_alive=args.keep_alive,
    )


def _run(args, prepare: Callable[[], tuple]) -> dict:
    """Run one alt-text request from start to finish.

    Stages: ``prepare`` reads settings and options and returns the raw source;
    then the provider is created, the image source is resolved (web URL, local
    file, ``file://`` URL, ``data:`` URL, or raw bytes), the security policy and
    declared type are checked, the bytes are loaded, their signature is checked
    against the allowed image formats, the image is resized, and the provider
    describes it once per target (see ``_describe``): ``web`` by default,
    ``social``, or both, each with its own prompt preset.

    The final text is never truncated, and is plain ASCII unless
    ``allow_unicode`` is set. Unless ``num_predict`` is set explicitly,
    generation is unlimited, or capped by a token budget derived from
    ``max_chars`` when one is set.

    Args:
        args: The namespace ``prepare`` resolves.
        prepare: Reads settings and options, resolves ``args`` in place, and
            returns ``(source, env)``: the raw source (string or bytes) and the
            settings from ``config.load_env``.

    Returns:
        The result dict that the CLI prints as JSON. Key fields: ``success``,
        ``alt_text``, ``char_count``, ``over_limit`` and ``complete`` (all for
        the first target: ``web`` when it is included), ``warning`` (from every
        target, each prefixed with its name when there are two),
        ``error``, ``error_code``, ``source_url`` (final URL or absolute file
        path; ``None`` for ``data:`` URLs and raw bytes), ``source_type``
        (``"url"``, ``"file"``, ``"data"`` or ``"bytes"``; ``None`` if the input
        couldn't be resolved), ``model``, ``variants`` (target name ->
        that target's ``alt_text``, ``char_count``, ``over_limit``,
        ``complete`` and ``warning``), ``image`` (resize details), ``metrics``
        (the last model call's token counts and timings), ``attempts`` (one
        entry per model call, naming its ``target``),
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
        "variants": {},
        "image": {},
        "metrics": {},
        "attempts": [],
        "effective_options": {},
        "timings_ms": {},
    }
    started = time.perf_counter()

    try:
        # 1. settings, input and options, then the provider they select
        source_raw, env = prepare()
        provider = make_provider(args)

        targets = targets_for(args.target)
        output["model"] = args.model
        output["max_chars"] = limit_for(args, targets[0]) or None
        output["effective_options"] = {
            "target": args.target,
            "max_chars": args.max_chars or None,
            "max_chars_web": args.max_chars_web,
            "max_chars_social": args.max_chars_social,
            "context": args.context or None,
            "attempts": args.attempts,
            "max_edge": args.max_edge,
            "num_ctx": args.num_ctx,
            "num_predict": _token_cap(args, limit_for(args, targets[0])),
            "timeout": args.timeout,
            "fetch_timeout": args.fetch_timeout,
            "max_mb": args.max_mb,
            "keep_alive": args.keep_alive,
            "provider": args.provider,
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

        # 5. generate each requested target, condensing any that overshoot the budget
        image_b64 = base64.b64encode(prepared).decode("ascii")
        model_started = time.perf_counter()
        try:
            for target in targets:
                output["variants"][target] = _describe(provider, target, args, image_b64, output)
        finally:
            output["timings_ms"]["model"] = round((time.perf_counter() - model_started) * 1000)

        # 6. the first target's text is the headline result; warnings from all are kept
        primary = next(iter(output["variants"].values()))
        for key in ("alt_text", "char_count", "over_limit", "complete"):
            output[key] = primary[key]
        warnings = [f"{t}: {v['warning']}" if len(output["variants"]) > 1 else v["warning"]
                    for t, v in output["variants"].items() if v["warning"]]
        output["warning"] = "; ".join(warnings) or None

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


def _token_cap(args, limit: int) -> int:
    """Return the generation token cap for a target with character limit ``limit``.

    Args:
        args: A resolved namespace.
        limit: The target's character limit, or ``0`` for none.

    Returns:
        ``num_predict`` if set explicitly; otherwise a cap derived from
        ``limit``, or ``-1`` (no cap) when there is no limit.
    """
    if args.num_predict is not None:
        return args.num_predict
    return _limit_tokens(limit) if limit else -1


def _describe(provider: Provider, target: str, args, image_b64: str, output: dict) -> dict:
    """Generate the description for one target, condensing it until it fits.

    The target's character limit comes from ``options.limit_for``. When it is
    set and a description overshoots, it is fed back for
    text-only condense passes, up to ``args.attempts`` model calls for this
    target. With no limit, a reply cut off by the context window is retried with
    the window doubled (providers that can't set the window simply retry). The
    text is never truncated.

    Args:
        provider: The provider to call.
        target: A key of ``prompts.TARGETS``.
        args: The resolved namespace.
        image_b64: The prepared image, base64-encoded.
        output: The result being built. Each call appends an entry to its
            ``attempts`` and replaces its ``metrics``.

    Returns:
        The variant: ``alt_text``, ``char_count``, ``max_chars`` (the limit
        used, or ``None``), ``over_limit``, ``complete`` and ``warning``.

    Raises:
        ImageError: ``empty_response`` if no call produced usable text, or
            whatever the provider raises.
    """
    limit = limit_for(args, target)
    num_predict = _token_cap(args, limit)
    prompt = build_prompt(target, max_chars=limit, allow_unicode=args.allow_unicode, context=args.context)
    charset_rule = _charset_rule(args.allow_unicode)
    num_ctx = args.num_ctx
    text, metrics = "", {}
    started = time.perf_counter()

    for attempt in range(1, args.attempts + 1):
        fresh = attempt == 1
        if fresh:
            request = ModelRequest(prompt, image_b64, num_predict, 0.2, num_ctx)
        elif limit:
            # text-only rewrite of our own draft - no image, no vision prefill cost
            condense = CONDENSE_TEMPLATE.format(max_chars=limit, charset_rule=charset_rule, draft=text)
            request = ModelRequest(condense, None, num_predict, 0.15, max(2048, num_ctx))
        else:
            # no limit set: the only stop can be the context window, so widen it
            num_ctx *= 2
            request = ModelRequest(prompt, image_b64, num_predict, 0.2, num_ctx)

        reply = provider.generate(request)
        metrics = _metrics(reply, request)
        candidate = clean_text(reply.text, allow_unicode=args.allow_unicode)
        fits = not limit or len(candidate) <= limit
        finished = metrics["done_reason"] != "length"
        metrics.update({
            "attempt": attempt,
            "chars": len(candidate),
            "fit": fits,
            "kind": "generate" if fresh else "condense",
        })
        output["metrics"] = metrics
        output["attempts"].append({"target": target, **{
            k: metrics.get(k) for k in
            ("attempt", "kind", "chars", "fit", "done_reason", "eval_count", "total_duration_ms")
        }})

        if candidate:
            text = candidate
        if text and fits and finished:
            break
        if (time.perf_counter() - started) > args.timeout * 1.5:
            log("stopping retries - time budget spent")
            break

    # the text exactly as produced - no cap, no cut, no ellipsis
    if not text:
        raise ImageError("empty_response", f"model returned no usable {target} description")

    variant = {
        "alt_text": text,
        "char_count": len(text),
        "max_chars": limit or None,
        "over_limit": bool(limit) and len(text) > limit,
        "complete": metrics["done_reason"] != "length",
        "warning": None,
    }
    if variant["over_limit"]:
        used = sum(1 for a in output["attempts"] if a["target"] == target)
        variant["warning"] = (
            f"model did not fit the {limit}-char budget after {used} attempt(s); "
            f"returned the full {len(text)} chars untruncated - raise --attempts or loosen the limit"
        )
    elif not variant["complete"]:
        variant["warning"] = (
            f"generation ended at the context or token limit (num_ctx={metrics['num_ctx']}); "
            "text is complete as returned but may be shorter than intended"
        )
    if variant["warning"]:
        log(f"{target}: {variant['warning']}")
    return variant


def _metrics(reply: ModelReply, request: ModelRequest) -> dict:
    """Describe one model call in the shape the ``metrics`` and ``attempts`` fields use.

    Args:
        reply: What the provider returned.
        request: What was sent.

    Returns:
        ``done_reason``, ``hit_token_cap``, ``eval_count``,
        ``prompt_eval_count``, ``total_duration_ms``, ``load_duration_ms`` and
        ``num_ctx``.
    """
    return {
        "done_reason": reply.done_reason,                  # "stop" = finished naturally
        "hit_token_cap": reply.done_reason == "length",
        "eval_count": reply.eval_count,
        "prompt_eval_count": reply.prompt_eval_count,
        "total_duration_ms": reply.total_duration_ms,
        "load_duration_ms": reply.load_duration_ms,
        "num_ctx": request.num_ctx,
    }
