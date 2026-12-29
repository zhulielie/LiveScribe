"""Unified command-line interface for LiveScribe."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Optional

from . import __version__
from .config import AppConfig
from .demo import build_demo_environment
from .glossary import GlossaryRegistry
from .insights import InsightEngine
from .pipeline import StreamCaptureWorker, TranscriptionPipeline, WatchFolderIngester
from .ram_buffer import RamBufferGuard
from .security import compute_file_sha256
from .server import LiveScribeApp, create_server
from .storage import LiveScribeStore
from .workers import WorkerAgent, bind_cross_process_buffer_protection

logger = logging.getLogger("livescribe")


def _configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _build_runtime(config: AppConfig) -> tuple[LiveScribeStore, RamBufferGuard, GlossaryRegistry]:
    store = LiveScribeStore(config.db_path)
    extra_packs = [config.packs_dir] if config.packs_dir else None
    glossary = GlossaryRegistry(extra_dirs=extra_packs)

    # Pin effective buffer_dir in store_meta so restarts never relocate away from pending queued tasks (fixes P1-06)
    explicit_buf = config.buffer_dir
    if explicit_buf is None:
        persisted = store.get_meta("buffer_dir")
        if persisted:
            cand = Path(persisted)
            try:
                cand.mkdir(parents=True, exist_ok=True)
                explicit_buf = cand
            except OSError:
                explicit_buf = None

    ns = hashlib.sha256(str(config.db_path).encode("utf-8")).hexdigest()[:12]
    ram_buffer = RamBufferGuard(
        buffer_dir=explicit_buf,
        max_disk_mb=config.max_disk_mb,
        auto_cleanup=config.auto_cleanup_audio,
        prefer_ram_disk=config.prefer_ram_disk,
        on_cleanup_event=store.record_cleanup_event,
        namespace=ns,
    )
    if config.buffer_dir is not None or store.get_meta("buffer_dir") is None:
        store.set_meta("buffer_dir", str(ram_buffer.buffer_dir))
    bind_cross_process_buffer_protection(store, ram_buffer)
    return store, ram_buffer, glossary


def _run_demo(args: argparse.Namespace) -> int:
    config, store, ram_buffer, glossary, sandbox = build_demo_environment(
        host=args.host,
        port=args.port,
        api_token=args.token or "",
    )
    app = LiveScribeApp(
        config=config,
        store=store,
        ram_buffer=ram_buffer,
        glossary=glossary,
        demo_sandbox=sandbox,
    )
    httpd = create_server(app)
    url = f"http://{config.host}:{httpd.server_port}"
    print(f"LiveScribe v{__version__} [--demo isolated sandbox]")
    print(f"  Workbench URL : {url}")
    print(f"  Sandbox Temp  : {sandbox.root_dir} (auto-removed on exit)")
    print("  Press Ctrl+C to stop.")
    if not args.no_open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down LiveScribe demo sandbox...")
    finally:
        httpd.server_close()
        sandbox.cleanup()
    return 0


def _run_serve(args: argparse.Namespace) -> int:
    config = AppConfig.from_env(
        host=args.host,
        port=args.port,
        data_dir=Path(args.data_dir) if args.data_dir else None,
        buffer_dir=Path(args.buffer_dir) if args.buffer_dir else None,
        watch_dir=Path(args.watch_dir) if args.watch_dir else None,
        packs_dir=Path(args.packs_dir) if args.packs_dir else None,
        max_disk_mb=args.max_disk_mb,
        overlap_seconds=args.overlap_seconds,
        api_token=args.token if args.token else None,
        asr_backend=args.asr_backend,
    )
    config.validate_network_security()
    store, ram_buffer, glossary = _build_runtime(config)
    app = LiveScribeApp(config=config, store=store, ram_buffer=ram_buffer, glossary=glossary)
    ram_buffer.start_watchdog(interval_seconds=10.0)

    ingester: Optional[WatchFolderIngester] = None
    if config.watch_dir:
        pipeline = TranscriptionPipeline(store, ram_buffer, glossary, config)
        ingester = WatchFolderIngester(
            config.watch_dir,
            pipeline,
            domain_pack=args.domain or config.default_domain,
            dispatch_to_workers=bool(args.distributed),
            delete_after_transcribe=bool(args.delete_watched),
        )
        threading.Thread(target=ingester.run_forever, name="livescribe-watcher", daemon=True).start()

    httpd = create_server(app)
    url = f"http://{config.host}:{httpd.server_port}"
    print(f"LiveScribe v{__version__} running at {url}")
    print(f"  Buffer Dir    : {ram_buffer.buffer_dir} ({ram_buffer.storage_kind}, cap={ram_buffer.max_disk_mb} MB)")
    print(f"  Data Store    : {config.db_path}")
    print(f"  Worker Auth   : Bearer token configured ({'user-supplied' if args.token else 'env/ephemeral'})")
    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping LiveScribe...")
    finally:
        if ingester:
            ingester.stop()
        ram_buffer.stop_watchdog()
        httpd.server_close()
    return 0


def _handle_duplicate_transcribe_result(
    store: LiveScribeStore,
    glossary: GlossaryRegistry,
    config: AppConfig,
    args: argparse.Namespace,
    *,
    existing_session_id: str,
    base_result: Optional[dict] = None,
) -> int:
    existing_sess = store.get_session(existing_session_id) if existing_session_id else None
    if existing_sess is None:
        print(
            json.dumps(
                {
                    "duplicate": True,
                    "existing_session_id": existing_session_id,
                    "output_skipped": bool(args.output),
                    "error": "Source generation was already transcribed, but its session is no longer present",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 2
    if args.analyze and store.get_insight(existing_session_id) is None:
        engine = InsightEngine(store, glossary, config)
        engine.analyze_session(existing_session_id)
    existing_segs = store.get_segments(existing_session_id)
    if args.output:
        fmt = "srt" if str(args.output).endswith(".srt") else ("txt" if str(args.output).endswith(".txt") else "markdown")
        content, _ = store.export_session(existing_session_id, fmt=fmt)
        if not existing_segs or not content.strip():
            print(
                json.dumps(
                    {
                        "session_id": existing_session_id,
                        **(base_result or {"mode": "local", "ingested_count": 0, "cleaned_bytes": 0}),
                        "duplicate": True,
                        "existing_session_id": existing_session_id,
                        "output_skipped": True,
                        "error": "Existing duplicate session has empty transcript; skipped writing output to preserve existing destination",
                        "segments": existing_segs,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 2
        Path(args.output).write_text(content, encoding="utf-8")
    print(
        json.dumps(
            {
                "session_id": existing_session_id,
                **(base_result or {"mode": "local", "ingested_count": 0, "cleaned_bytes": 0}),
                "duplicate": True,
                "existing_session_id": existing_session_id,
                "segments": existing_segs,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _run_transcribe(args: argparse.Namespace) -> int:
    config = AppConfig.from_env(
        data_dir=Path(args.data_dir) if args.data_dir else None,
        max_disk_mb=args.max_disk_mb,
        asr_backend=args.asr_backend,
    )
    store, ram_buffer, glossary = _build_runtime(config)
    pipeline = TranscriptionPipeline(store, ram_buffer, glossary, config)

    media_path = Path(args.file).resolve()
    st = media_path.stat()
    media_sha = compute_file_sha256(media_path)
    existing_gen = store.get_completed_generation(
        media_path,
        st.st_size,
        st.st_mtime_ns,
        sha256=media_sha,
    )
    if existing_gen is not None:
        return _handle_duplicate_transcribe_result(
            store,
            glossary,
            config,
            args,
            existing_session_id=str(existing_gen.get("session_id") or ""),
        )

    sess = store.create_session(
        title=args.title or media_path.stem,
        channel_name=args.channel or "Local Ingest",
        source_type="local_media",
        source_ref=str(media_path),
        domain_pack=args.domain,
        status="processing",
        asr_backend=pipeline.asr.name,
        asr_model=pipeline.asr.model_name,
    )
    result = pipeline.process_segment(
        sess["session_id"],
        media_path,
        cleanup_source=False,
    )
    target_session_id = sess["session_id"]
    if result.get("duplicate"):
        winner_sid = str(result.get("existing_session_id") or "")
        store.delete_empty_session(sess["session_id"])
        return _handle_duplicate_transcribe_result(
            store,
            glossary,
            config,
            args,
            existing_session_id=winner_sid,
            base_result=result,
        )

    store.update_session(target_session_id, status="completed", completed=True)
    if args.analyze:
        engine = InsightEngine(store, glossary, config)
        engine.analyze_session(target_session_id)

    if args.output:
        fmt = "srt" if str(args.output).endswith(".srt") else ("txt" if str(args.output).endswith(".txt") else "markdown")
        content, _ = store.export_session(target_session_id, fmt=fmt)
        Path(args.output).write_text(content, encoding="utf-8")

    print(json.dumps({"session_id": target_session_id, **result}, ensure_ascii=False, indent=2))
    return 0


def _run_watch(args: argparse.Namespace) -> int:
    config = AppConfig.from_env(
        data_dir=Path(args.data_dir) if args.data_dir else None,
        max_disk_mb=args.max_disk_mb,
        overlap_seconds=args.overlap_seconds,
        asr_backend=args.asr_backend,
    )
    store, ram_buffer, glossary = _build_runtime(config)
    pipeline = TranscriptionPipeline(store, ram_buffer, glossary, config)
    ingester = WatchFolderIngester(
        Path(args.dir),
        pipeline,
        domain_pack=args.domain,
        dispatch_to_workers=bool(args.distributed),
        delete_after_transcribe=bool(args.delete_after),
    )
    if args.once:
        try:
            res = ingester.scan_once(wait_for_stability=True)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        finally:
            ingester.flush_deferred_cleanup()
    ram_buffer.start_watchdog(interval_seconds=10.0)
    try:
        ingester.run_forever()
    except KeyboardInterrupt:
        ingester.stop()
    finally:
        ram_buffer.stop_watchdog()
    return 0


def _run_record(args: argparse.Namespace) -> int:
    config = AppConfig.from_env(
        data_dir=Path(args.data_dir) if args.data_dir else None,
        max_disk_mb=args.max_disk_mb,
        segment_seconds=args.segment_seconds,
        overlap_seconds=args.overlap_seconds,
        asr_backend=args.asr_backend,
    )
    store, ram_buffer, glossary = _build_runtime(config)
    pipeline = TranscriptionPipeline(store, ram_buffer, glossary, config)
    sess = store.create_session(
        title=args.title or args.channel,
        channel_name=args.channel,
        source_type="hls_live",
        source_ref=args.url,
        domain_pack=args.domain,
        status="live",
        asr_backend=pipeline.asr.name,
        asr_model=pipeline.asr.model_name,
    )
    recorder = StreamCaptureWorker(
        stream_url=args.url,
        channel_name=args.channel,
        session_id=sess["session_id"],
        ram_buffer=ram_buffer,
        config=config,
        store=store,
    )
    ingester = WatchFolderIngester(
        recorder.output_dir,
        pipeline,
        domain_pack=args.domain,
        dispatch_to_workers=bool(args.distributed),
        delete_after_transcribe=True,
        fixed_session_id=sess["session_id"],
        segment_list_path=recorder.segment_list_path,
        recording_lease_provider=lambda: recorder.recording_lease_id,
        can_ingest_unlisted=lambda: recorder.process_exited,
    )
    ram_buffer.start_watchdog(interval_seconds=10.0)
    exit_code = 0
    capture_finalized = False
    try:
        recorder.start()
        ingester.run_forever(stop_when=lambda: recorder.process_exited or recorder.termination_failed)
        capture_failed = (
            recorder.lease_lost
            or recorder.termination_failed
            or not recorder.process_exited
            or (recorder.returncode not in (None, 0))
        )
        if capture_failed:
            if recorder.lease_lost:
                logger.error("Capture halted after recording lease loss: %s", recorder.lease_error)
            elif recorder.termination_failed or not recorder.process_exited:
                logger.error("FFmpeg termination could not be confirmed; skipped final unlisted ingestion")
            else:
                logger.error("FFmpeg recorder exited with code %s: %s", recorder.returncode, recorder.recent_stderr[-300:])
            exit_code = 1
        store.mark_capture_ended(sess["session_id"], capture_failed=capture_failed)
        capture_finalized = True
    except KeyboardInterrupt:
        ingester.stop()
        # Require confirmed FFmpeg exit BEFORE authorized final unlisted handoff (fixes R10-P0-01!)
        exited = recorder.stop(release_lease=False)
        if exited:
            ingester.scan_once(wait_for_stability=True, include_unlisted=True)
            store.mark_capture_ended(sess["session_id"], capture_failed=False)
        else:
            logger.error("FFmpeg did not exit cleanly on interrupt; skipped final unlisted ingestion")
            store.mark_capture_ended(sess["session_id"], capture_failed=True)
            exit_code = 1
        capture_finalized = True
    except Exception:
        exit_code = 1
        raise
    finally:
        try:
            stopped_ok = recorder.stop(release_lease=True)
            if not stopped_ok:
                logger.error("FFmpeg stop could not be confirmed during teardown; unresolved recording lease preserved")
                exit_code = 1
                store.mark_capture_ended(sess["session_id"], capture_failed=True)
                capture_finalized = True
        except Exception as exc:
            logger.warning("Recorder stop warning: %s", exc)
            exit_code = 1
        try:
            ingester.flush_deferred_cleanup()
        except Exception as exc:
            logger.warning("Tail cleanup warning: %s", exc)
        if not capture_finalized:
            store.mark_capture_ended(sess["session_id"], capture_failed=True)
        ram_buffer.stop_watchdog()
    return exit_code


def _run_worker(args: argparse.Namespace) -> int:
    config = AppConfig.from_env(asr_backend=args.asr_backend)
    token = args.token or config.api_token
    if not token:
        print("Error: --token or LIVESCRIBE_API_TOKEN is required to join a LiveScribe cluster.", file=sys.stderr)
        return 2
    agent = WorkerAgent(
        server_url=args.server,
        cluster_token=token,
        worker_id=args.worker_id,
        display_name=args.name,
        gpu_class=args.gpu_class,
        gpu_score=args.gpu_score,
        max_concurrency=args.concurrency,
        config=config,
        poll_interval=args.poll_interval,
    )
    if args.once:
        agent.register()
        outcome = agent.run_once()
        print(json.dumps({"worker_id": agent.worker_id, "outcome": outcome}, ensure_ascii=False))
        return 1 if outcome == "failed" else 0
    try:
        agent.run_forever()
    except KeyboardInterrupt:
        agent.stop()
    return 0


def _run_analyze(args: argparse.Namespace) -> int:
    config = AppConfig.from_env(
        data_dir=Path(args.data_dir) if args.data_dir else None,
        llm_cross_session_context=True if args.cross_session_context else None,
    )
    store, _, glossary = _build_runtime(config)
    engine = InsightEngine(store, glossary, config)
    insight = engine.analyze_session(args.session_id)
    print(insight["markdown"])
    return 0


def _run_search(args: argparse.Namespace) -> int:
    config = AppConfig.from_env(data_dir=Path(args.data_dir) if args.data_dir else None)
    store = LiveScribeStore(config.db_path)
    res = store.search(args.query, limit=args.limit)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _run_cleanup(args: argparse.Namespace) -> int:
    config = AppConfig.from_env(
        data_dir=Path(args.data_dir) if args.data_dir else None,
        buffer_dir=Path(args.buffer_dir) if args.buffer_dir else None,
        max_disk_mb=args.max_disk_mb,
    )
    store, ram_buffer, _ = _build_runtime(config)
    report = ram_buffer.enforce_budget(dry_run=bool(args.dry_run))
    print(json.dumps({"report": report.to_dict(), "status": ram_buffer.status()}, ensure_ascii=False, indent=2))
    _ = store
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="livescribe",
        description="LiveScribe — Zero-Disk-Bloat Live Stream Transcriber & AI Insight Workbench",
    )
    parser.add_argument("--version", action="version", version=f"LiveScribe {__version__}")
    parser.add_argument("--demo", action="store_true", help="Launch isolated demo workbench with synthetic streams")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for --demo (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port for --demo (default: 8765)")
    parser.add_argument("--token", default="", help="API token (required when binding non-loopback host)")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser in --demo mode")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")

    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Run the LiveScribe web workbench and distributed worker server")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--data-dir", default=None)
    p_serve.add_argument("--buffer-dir", default=None)
    p_serve.add_argument("--watch-dir", default=None, help="Optional folder (e.g. DouyinLiveRecorder downloads) to ingest")
    p_serve.add_argument("--packs-dir", default=None, help="Directory with custom JSON/YAML domain packs")
    p_serve.add_argument("--domain", default=None, help="Default domain pack for watch-dir ingest")
    p_serve.add_argument("--max-disk-mb", type=int, default=None, help="RAM/temp buffer cap in MB (default: 512)")
    p_serve.add_argument("--overlap-seconds", type=float, default=None, help="Tail-overlap seconds between segments (default: 8.0)")
    p_serve.add_argument("--token", default="")
    p_serve.add_argument("--asr-backend", default=None)
    p_serve.add_argument("--distributed", action="store_true", help="Dispatch watched segments to LAN GPU workers")
    p_serve.add_argument("--delete-watched", action="store_true", help="Delete watched segments after transcription")
    p_serve.add_argument("--open", action="store_true", help="Open the workbench in your default browser")
    p_serve.set_defaults(func=_run_serve)

    p_tr = sub.add_parser("transcribe", help="Transcribe a local audio/video file")
    p_tr.add_argument("file", help="Path to local media file")
    p_tr.add_argument("--domain", default="tech")
    p_tr.add_argument("--title", default="")
    p_tr.add_argument("--channel", default="Local Media")
    p_tr.add_argument("--data-dir", default=None)
    p_tr.add_argument("--max-disk-mb", type=int, default=None)
    p_tr.add_argument("--asr-backend", default=None)
    p_tr.add_argument("--analyze", action="store_true", help="Also generate structured AI insights")
    p_tr.add_argument("--output", "-o", default="", help="Optional output file (.md, .srt, or .txt)")
    p_tr.set_defaults(func=_run_transcribe)

    p_watch = sub.add_parser("watch", help="Watch a local/external recorder folder for sealed audio/video segments")
    p_watch.add_argument("dir", help="Directory to watch")
    p_watch.add_argument("--domain", default="tech")
    p_watch.add_argument("--data-dir", default=None)
    p_watch.add_argument("--max-disk-mb", type=int, default=None)
    p_watch.add_argument("--overlap-seconds", type=float, default=None)
    p_watch.add_argument("--asr-backend", default=None)
    p_watch.add_argument("--distributed", action="store_true")
    p_watch.add_argument("--delete-after", action="store_true")
    p_watch.add_argument("--once", action="store_true")
    p_watch.set_defaults(func=_run_watch)

    p_rec = sub.add_parser("record", help="Capture audio-only rolling segments from an HLS/RTMP/FLV URL into RAM buffer")
    p_rec.add_argument("url", help="Stream URL (http/https/rtmp/rtsp)")
    p_rec.add_argument("--channel", default="Live Stream")
    p_rec.add_argument("--title", default="")
    p_rec.add_argument("--domain", default="tech")
    p_rec.add_argument("--segment-seconds", type=int, default=180)
    p_rec.add_argument("--overlap-seconds", type=float, default=None)
    p_rec.add_argument("--max-disk-mb", type=int, default=512)
    p_rec.add_argument("--data-dir", default=None)
    p_rec.add_argument("--asr-backend", default=None)
    p_rec.add_argument("--distributed", action="store_true")
    p_rec.set_defaults(func=_run_record)

    p_worker = sub.add_parser("worker", help="Start a distributed LAN GPU Whisper worker")
    p_worker.add_argument("--server", required=True, help="LiveScribe server base URL (e.g. http://127.0.0.1:8765)")
    p_worker.add_argument("--token", default="", help="Shared cluster Bearer token")
    p_worker.add_argument("--worker-id", default=None)
    p_worker.add_argument("--name", default=None)
    p_worker.add_argument("--gpu-class", default="Local GPU")
    p_worker.add_argument("--gpu-score", type=int, default=120)
    p_worker.add_argument("--concurrency", type=int, default=1)
    p_worker.add_argument("--asr-backend", default=None)
    p_worker.add_argument("--poll-interval", type=float, default=3.0)
    p_worker.add_argument("--once", action="store_true")
    p_worker.set_defaults(func=_run_worker)

    p_an = sub.add_parser("analyze", help="Generate structured AI insights for a session")
    p_an.add_argument("session_id")
    p_an.add_argument("--data-dir", default=None)
    p_an.add_argument(
        "--cross-session-context",
        action="store_true",
        help="Opt in to retrieving related snippets from other sessions for LLM analysis",
    )
    p_an.set_defaults(func=_run_analyze)

    p_sr = sub.add_parser("search", help="Full-text search transcripts and insights via SQLite FTS5")
    p_sr.add_argument("query")
    p_sr.add_argument("--limit", type=int, default=20)
    p_sr.add_argument("--data-dir", default=None)
    p_sr.set_defaults(func=_run_search)

    p_cl = sub.add_parser("cleanup", help="Inspect or enforce RAM/disk buffer cap")
    p_cl.add_argument("--dry-run", action="store_true")
    p_cl.add_argument("--max-disk-mb", type=int, default=None)
    p_cl.add_argument("--data-dir", default=None)
    p_cl.add_argument("--buffer-dir", default=None)
    p_cl.set_defaults(func=_run_cleanup)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(verbose=bool(getattr(args, "verbose", False)))

    if args.demo:
        return _run_demo(args)
    if hasattr(args, "func"):
        return int(args.func(args))
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
