"""Isolated --demo sandbox seeder with 100% synthetic conference, lecture, and briefing data."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

from .config import AppConfig
from .glossary import GlossaryRegistry
from .insights import render_insight_markdown
from .ram_buffer import RamBufferGuard
from .security import generate_token
from .storage import LiveScribeStore
from .workers import hash_token


_LIVE_TICK_SCRIPT: list[tuple[str, str]] = [
    (
        "Speaker A (Infra Lead)",
        "在多路并发转写时，如果直接把原始视频写进 NAS 机械盘，一天就能吃掉上百 GB；改用 tempfs 内存盘配合转完即删后，磁盘峰值被死死锁在 512 MB 以内。",
    ),
    (
        "Speaker A (Infra Lead)",
        "刚才我们把长视频切片切成了 3 分钟一段，并加上 8 秒尾部重叠拼接，就算一句话刚好卡在切片边界，Whisper CPP 也能完整识别出来。",
    ),
    (
        "Speaker B (ML Systems)",
        "在局域网里，低功耗 NAS 只负责抓流和入队，闲置的游戏本显卡通过 livescribe worker 拉取租约任务，跑完 VLLM 和 KV开雪 相关专题的转写只要几秒钟。",
    ),
    (
        "Speaker B (ML Systems)",
        "所有带时间戳的字幕都会实时写入 SQLite FTS 5 索引，会后无论搜中英文关键词，都能毫秒级跳回原话位置并导出 Markdown 纪要。",
    ),
    (
        "Speaker A (Infra Lead)",
        "再加上 Open Telemetry 指标和自动租约续期，即使某个局域网显卡节点突然休眠离线，未完成的切片也会在超时后自动重排给其他在线节点。",
    ),
]


class DemoSandbox:
    """Manages an isolated temporary directory and synthetic live ticks for `--demo` mode."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.data_dir = self.root_dir / "data"
        self.buffer_dir = self.root_dir / "ram_buffer"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.buffer_dir.mkdir(parents=True, exist_ok=True)
        self._tick_index = 0
        self.live_session_id = "demo_tech_keynote"

    def cleanup(self) -> None:
        shutil.rmtree(self.root_dir, ignore_errors=True)

    def next_live_utterance(
        self,
        store: LiveScribeStore,
        glossary: GlossaryRegistry,
        ram_buffer: RamBufferGuard,
    ) -> dict[str, Any]:
        """Simulate one incoming rolling audio segment: write temp buffer -> correct -> ingest -> auto-clean."""
        session = store.get_session(self.live_session_id)
        if session is None:
            raise KeyError("Demo live session not found")

        speaker, raw_text = _LIVE_TICK_SCRIPT[self._tick_index % len(_LIVE_TICK_SCRIPT)]
        self._tick_index += 1

        # Create a small synthetic buffered audio chunk (~180 KB) and immediately clean it after ASR
        seg_file = ram_buffer.buffer_dir / f"live_chunk_{self._tick_index:03d}.wav"
        seg_file.write_bytes(b"RIFF" + b"\x00" * (180 * 1024))
        ram_buffer.mark_active(seg_file)
        try:
            start_sec = float(session["total_duration_sec"]) + 2.0
            end_sec = start_sec + 16.5
            corrected, spans = glossary.correct_text(raw_text, session["domain_pack"])
            segment = store.add_segment(
                self.live_session_id,
                text=corrected,
                raw_text=raw_text,
                start_sec=start_sec,
                end_sec=end_sec,
                chunk_index=self._tick_index + 3,
                corrections=[s.to_dict() for s in spans],
                speaker=speaker,
                confidence=0.97,
            )
        finally:
            ram_buffer.unmark_active(seg_file)

        report = ram_buffer.cleanup_after_transcription(seg_file, channel_name=session["channel_name"])
        if report.freed_bytes > 0:
            store.update_session(self.live_session_id, cleaned_bytes_delta=report.freed_bytes)

        return {
            "segment": segment,
            "cleanup": report.to_dict(),
        }


def build_demo_environment(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    api_token: str = "",
) -> tuple[AppConfig, LiveScribeStore, RamBufferGuard, GlossaryRegistry, DemoSandbox]:
    """Create a 100% isolated demo environment pre-populated with rich synthetic streams."""
    sandbox_root = Path(tempfile.mkdtemp(prefix="livescribe_demo_"))
    sandbox = DemoSandbox(sandbox_root)

    config = AppConfig(
        host=host,
        port=port,
        data_dir=sandbox.data_dir,
        buffer_dir=sandbox.buffer_dir,
        default_domain="tech",
        max_disk_mb=512,
        auto_cleanup_audio=True,
        prefer_ram_disk=False,
        asr_backend="mock",
        api_token=api_token,
        demo_mode=True,
    )
    # Fail closed BEFORE minting any ephemeral local worker token!
    try:
        config.validate_network_security()
    except Exception:
        sandbox.cleanup()
        raise
    config.effective_worker_token()

    store = LiveScribeStore(config.db_path)
    glossary = GlossaryRegistry()
    ram_buffer = RamBufferGuard(
        buffer_dir=sandbox.buffer_dir,
        max_disk_mb=config.max_disk_mb,
        auto_cleanup=True,
        prefer_ram_disk=False,
        on_cleanup_event=store.record_cleanup_event,
    )
    seed_demo_data(store, glossary, ram_buffer, sandbox)
    return config, store, ram_buffer, glossary, sandbox


def seed_demo_data(
    store: LiveScribeStore,
    glossary: GlossaryRegistry,
    ram_buffer: RamBufferGuard,
    sandbox: DemoSandbox,
) -> None:
    """Populate 3 realistic synthetic sessions, glossary diffs, AI insights, workers, and RAM metrics."""
    # Place 2 small active in-flight buffer chunks (~3.6 MB total) so the RAM guard gauge shows realistic live buffering
    inflight_dir = ram_buffer.buffer_dir / "inflight"
    inflight_dir.mkdir(parents=True, exist_ok=True)
    chunk_a = inflight_dir / "openinfra_stage_a_004.wav"
    chunk_b = inflight_dir / "openinfra_stage_a_005.wav"
    chunk_a.write_bytes(b"RIFF" + b"\x00" * (2_100_000))
    chunk_b.write_bytes(b"RIFF" + b"\x00" * (1_550_000))
    ram_buffer.mark_active(chunk_a)

    # Record historical auto-cleanup savings so users immediately see the zero-disk-bloat value
    store.record_cleanup_event(
        {
            "reason": "post_transcription",
            "deleted_count": 84,
            "freed_bytes": 9_650_000_000,
            "remaining_bytes": 3_650_000,
        }
    )
    store.record_cleanup_event(
        {
            "reason": "budget_guard",
            "deleted_count": 42,
            "freed_bytes": 5_180_000_000,
            "remaining_bytes": 3_650_000,
        }
    )

    # ------------------------------------------------------------------
    # Session 1: LIVE Tech Conference Keynote
    # ------------------------------------------------------------------
    s1 = store.create_session(
        session_id=sandbox.live_session_id,
        title="CloudNative & LLM Inference Keynote 2026",
        channel_name="OpenInfra Summit · Stage A",
        source_type="hls_live",
        source_ref="https://stream.example.org/openinfra/stage-a.m3u8",
        domain_pack="tech",
        status="live",
        asr_backend="whisper_cpp",
        asr_model="ggml-large-v3-turbo",
        created_at="2026-10-18T09:00:00Z",
    )
    s1_raw_lines = [
        (0.0, 14.2, "Speaker A (Infra Lead)", "欢迎回到主会场，今天我们分享如何用 VLLM 与 PageAttention 在单卡 24GB 显存上把长上下文吞吐提升三倍。"),
        (14.5, 31.0, "Speaker A (Infra Lead)", "线上最常见的瓶颈其实是 KV开雪 碎片化，以及 酷伯奈提斯 节点扩缩容时冷启动拉取大镜像带来的尾延迟。"),
        (31.4, 49.8, "Speaker B (ML Systems)", "在实时音视频转写场景里，我们放弃了把全天录像落盘的做法，改为 FF mpeg 音频流直进 tempfs 内存盘，每 3 分钟切片并保留 8 秒重叠。"),
        (50.2, 68.5, "Speaker B (ML Systems)", "后端通过局域网分布式队列把音频切片派发给闲置 GPU 跑 Whisper CPP 和 RockM 加速，转完立即自动删除原始音频，24 小时跑下来硬盘零膨胀。"),
        (69.0, 86.4, "Speaker A (Infra Lead)", "最后所有字幕和领域术语纠偏记录都会写入 SQLite FTS 5，再配合 Open Telemetry 监控租约心跳，单台低功耗 NAS 就能稳跑全天直播。"),
    ]
    for idx, (st, ed, spk, raw) in enumerate(s1_raw_lines):
        corr, spans = glossary.correct_text(raw, "tech")
        store.add_segment(
            s1["session_id"],
            text=corr,
            raw_text=raw,
            start_sec=st,
            end_sec=ed,
            chunk_index=idx // 2,
            corrections=[sp.to_dict() for sp in spans],
            speaker=spk,
            confidence=0.97,
        )
    store.update_session(s1["session_id"], cleaned_bytes_delta=6_420_000_000)

    s1_insight = {
        "domain_pack": "tech",
        "provider": "openai-compatible",
        "model": "demo-structured-analyst",
        "summary": "主会场主题演讲系统拆解了单卡 24GB 推理吞吐优化与 24/7 零爆盘直播转写架构：推理侧以 vLLM + PagedAttention 消除 KV Cache 碎片；采集侧以 FFmpeg 音频流直写 tmpfs 内存缓冲盘、8 秒尾部重叠防断句，并借助局域网 GPU Worker 池与转完即删策略彻底杜绝 NAS 爆盘。",
        "key_takeaways": [
            "vLLM + PagedAttention 显著降低长上下文场景的 KV Cache 碎片率，单卡 24GB 吞吐提升约 3x。",
            "音频流仅落盘于 tmpfs / 临时缓冲盘并执行转完即删 + 硬配额兜底，从根源避免 24/7 直播录制吃爆百 GB 存储。",
            "每 3 分钟切片叠加 8 秒尾部重叠拼接，兼顾实时延迟与跨段边界不断词。",
            "局域网闲置 GPU 通过拉取租约模式承担 whisper.cpp 推理，字幕统一沉淀到 SQLite FTS5 支持毫秒检索。",
        ],
        "chapters": [
            {"start_sec": 0.0, "timestamp": "00:00", "title": "LLM 推理瓶颈与 KV Cache 优化", "summary": "分析单卡长上下文显存碎片与 Kubernetes 冷启动尾延迟。"},
            {"start_sec": 31.4, "timestamp": "00:31", "title": "零爆盘 tmpfs 滚动切片架构", "summary": "FFmpeg 纯音频捕获 + 8 秒尾部重叠 + 转完自动清理。"},
            {"start_sec": 50.2, "timestamp": "00:50", "title": "局域网分布式 GPU 池与全文检索", "summary": "whisper.cpp / ROCm Worker 协同调度与 SQLite FTS5 索引。"},
        ],
        "timestamped_quotes": [
            {"start_sec": 31.4, "timestamp": "00:31", "quote": "我们放弃了把全天录像落盘的做法，改为 FFmpeg 音频流直进 tmpfs 内存盘，每 3 分钟切片并保留 8 秒重叠。", "context": "Zero-Disk-Bloat 设计核心"},
            {"start_sec": 50.2, "timestamp": "00:50", "quote": "转完立即自动删除原始音频，24 小时跑下来硬盘零膨胀。", "context": "NAS 持久化运维经验"},
        ],
        "action_items": [
            "在 Docker Compose 中挂载 tmpfs 并将 --max-disk-mb 设为 512 MB 作为硬上限。",
            "为团队领域术语建立自定义 JSON/YAML Domain Pack 并开启热词提示注入。",
            "在局域网闲置 GPU 工作站运行 livescribe worker 接入分布式转写队列。",
        ],
        "topics": ["vLLM", "PagedAttention", "KV Cache", "tmpfs", "whisper.cpp", "SQLite FTS5"],
    }
    s1_insight["markdown"] = render_insight_markdown(s1["title"], s1_insight)
    store.save_insight(s1["session_id"], s1_insight)

    # ------------------------------------------------------------------
    # Session 2: COMPLETED University Lecture
    # ------------------------------------------------------------------
    s2 = store.create_session(
        session_id="demo_cs_lecture",
        title="CS 245 · Distributed Consensus & Storage Engines",
        channel_name="OpenCourse Systems Lab",
        source_type="watch_folder",
        source_ref="watch://lectures/cs245",
        domain_pack="lecture",
        status="completed",
        asr_backend="faster_whisper",
        asr_model="large-v3-turbo",
        created_at="2026-10-17T14:00:00Z",
    )
    s2_raw_lines = [
        (0.0, 18.5, "Instructor (Systems Lab)", "这节课我们对比 拉夫特 和 帕克索斯 两种共识算法，核心目标是让状态机副本在网络分区下依然满足 线性一致性Linearizability。"),
        (19.0, 38.2, "Instructor (Systems Lab)", "落到单机存储引擎层面，写密集业务常用 LSM树 配合 预写日志WAL 保证崩溃恢复，而读路径则靠 布隆过滤 过滤不存在的键。"),
        (39.0, 58.6, "Instructor (Systems Lab)", "事务隔离方面，M V C C 通过维护多版本时间戳让读写互不阻塞，但一定要注意垃圾回收和 多数派Quorum 读的边界条件。"),
    ]
    for idx, (st, ed, spk, raw) in enumerate(s2_raw_lines):
        corr, spans = glossary.correct_text(raw, "lecture")
        store.add_segment(
            s2["session_id"],
            text=corr,
            raw_text=raw,
            start_sec=st,
            end_sec=ed,
            chunk_index=idx,
            corrections=[sp.to_dict() for sp in spans],
            speaker=spk,
            confidence=0.96,
        )
    store.update_session(s2["session_id"], status="completed", completed=True, cleaned_bytes_delta=4_910_000_000)

    s2_insight = {
        "domain_pack": "lecture",
        "provider": "openai-compatible",
        "model": "demo-structured-analyst",
        "summary": "CS 245 第七讲系统串联了分布式共识（Raft / Paxos 与 Linearizability）与单机存储引擎（LSM-Tree、Write-Ahead Log、Bloom Filter、MVCC），清晰给出写放大、读放大与多数派读一致性之间的工程权衡。",
        "key_takeaways": [
            "Raft 以强 Leader 日志复制降低工程实现复杂度，与 Paxos 一样以 Quorum 交集保障 Linearizability。",
            "LSM-Tree 将随机写转为顺序写并依赖 Write-Ahead Log 做崩溃恢复，配合 Bloom Filter 显著削减点查磁盘 I/O。",
            "MVCC 消除读写锁竞争，但需配合 Compaction 与版本回收防止长事务拖垮存储空间。",
        ],
        "chapters": [
            {"start_sec": 0.0, "timestamp": "00:00", "title": "Raft vs Paxos 与线性一致性", "summary": "对比 Leader 选举、日志提交与分区容错不变量。"},
            {"start_sec": 19.0, "timestamp": "00:19", "title": "LSM-Tree、WAL 与 Bloom Filter", "summary": "拆解写路径持久化与读路径布隆过滤器剪枝。"},
            {"start_sec": 39.0, "timestamp": "00:39", "title": "MVCC 多版本并发与 Quorum 边界", "summary": "梳理快照读与版本 GC 触发条件。"},
        ],
        "timestamped_quotes": [
            {"start_sec": 19.0, "timestamp": "00:19", "quote": "写密集业务常用 LSM-Tree 配合 Write-Ahead Log 保证崩溃恢复，而读路径则靠 Bloom Filter 过滤不存在的键。", "context": "存储引擎读写路径权衡"},
        ],
        "action_items": [
            "完成 Lab 3：实现 Raft 日志快照截断并跑通分区恢复测试。",
            "复读论文第 5 节，推导 Bloom Filter 误判率与位数组长度的关系。",
        ],
        "topics": ["Raft", "Paxos", "LSM-Tree", "Write-Ahead Log", "MVCC", "Bloom Filter"],
    }
    s2_insight["markdown"] = render_insight_markdown(s2["title"], s2_insight)
    store.save_insight(s2["session_id"], s2_insight)

    # ------------------------------------------------------------------
    # Session 3: COMPLETED Public Macro & Earnings Briefing
    # ------------------------------------------------------------------
    s3 = store.create_session(
        session_id="demo_earnings_briefing",
        title="Q3 Global Cloud Infrastructure Earnings Briefing",
        channel_name="Public Macro & Earnings Desk",
        source_type="local_media",
        source_ref="media://briefings/q3-cloud-call.m4a",
        domain_pack="finance",
        status="completed",
        asr_backend="openai_api",
        asr_model="whisper-1",
        created_at="2026-10-16T21:00:00Z",
    )
    s3_raw_lines = [
        (0.0, 17.0, "CFO Briefing", "本季度云基础设施板块营收同比增长 28%，调整后 伊比达 利润率提升 140 个 基点bps，主要受益于机柜利用率改善。"),
        (17.5, 36.0, "CFO Briefing", "在 资本开支Capex 保持审慎节奏的前提下，本季 自由现金流FCF 创下历史新高，同时 毛利率GrossMargin 连续四个季度回升。"),
        (36.8, 54.0, "Macro Q&A", "管理层重申全年指引不变，强调未来新增数据中心投放将严格盯住 投入资本回报率ROIC 与长期电力合约成本。"),
    ]
    for idx, (st, ed, spk, raw) in enumerate(s3_raw_lines):
        corr, spans = glossary.correct_text(raw, "finance")
        store.add_segment(
            s3["session_id"],
            text=corr,
            raw_text=raw,
            start_sec=st,
            end_sec=ed,
            chunk_index=idx,
            corrections=[sp.to_dict() for sp in spans],
            speaker=spk,
            confidence=0.98,
        )
    store.update_session(s3["session_id"], status="completed", completed=True, cleaned_bytes_delta=3_500_000_000)

    s3_insight = {
        "domain_pack": "finance",
        "provider": "openai-compatible",
        "model": "demo-structured-analyst",
        "summary": "Q3 全球云基础设施公开财报电话会显示，营收同比增长 28%，调整后 EBITDA 利润率扩张 140 Basis Points；在审慎 CapEx 节奏下 Free Cash Flow 创新高，Gross Margin 连续四个季度改善，管理层维持全年指引并强调 ROIC 纪律。",
        "key_takeaways": [
            "云基础设施营收 YoY +28%，调整后 EBITDA 利润率提升 140 Basis Points。",
            "CapEx 投放审慎，Free Cash Flow 创历史新高，Gross Margin 连续 4 季度上行。",
            "全年业绩指引维持不变，新数据中心扩产以 ROIC 与长期电力合约为核心约束。",
        ],
        "chapters": [
            {"start_sec": 0.0, "timestamp": "00:00", "title": "季度营收与 EBITDA 表现", "summary": "机柜利用率抬升驱动利润率同比扩张。"},
            {"start_sec": 17.5, "timestamp": "00:17", "title": "CapEx 节奏与自由现金流", "summary": "现金流创高与毛利率持续修复。"},
            {"start_sec": 36.8, "timestamp": "00:36", "title": "全年指引与 ROIC 资本纪律", "summary": "数据中心扩建与电力合约管控原则。"},
        ],
        "timestamped_quotes": [
            {"start_sec": 36.8, "timestamp": "00:36", "quote": "未来新增数据中心投放将严格盯住 ROIC 与长期电力合约成本。", "context": "管理层资本配置口径"},
        ],
        "action_items": [
            "对比同行季度云业务 Gross Margin 与 CapEx 占营收比变化。",
            "跟踪下一季度电力扩容交付进度对机柜上线节奏的影响。",
        ],
        "topics": ["EBITDA", "CapEx", "Free Cash Flow", "Gross Margin", "ROIC", "Basis Points"],
    }
    s3_insight["markdown"] = render_insight_markdown(s3["title"], s3_insight)
    store.save_insight(s3["session_id"], s3_insight)

    # ------------------------------------------------------------------
    # Synthetic LAN GPU Worker Cluster
    # ------------------------------------------------------------------
    store.upsert_worker(
        worker_id="gpu-workstation-01",
        display_name="Studio RTX Workstation",
        gpu_class="RTX 4090 24GB (CUDA)",
        gpu_score=240,
        max_concurrency=2,
        asr_backend="whisper_cpp",
        platform="linux",
        token_hash=hash_token(generate_token("lsw")),
        ip_address="198.51.100.11",
        status="busy",
        metrics={"gpu_util_pct": 64, "vram_used_gb": 5.8, "rtf": 0.032},
        completed_tasks=92,
        failed_tasks=1,
    )
    store.update_worker_heartbeat("gpu-workstation-01", current_load=0, status="online", metrics={"gpu_util_pct": 64, "vram_used_gb": 5.8, "rtf": 0.032})

    store.upsert_worker(
        worker_id="apple-metal-02",
        display_name="Desk Apple Silicon Node",
        gpu_class="Apple M-Series (Metal)",
        gpu_score=140,
        max_concurrency=1,
        asr_backend="whisper_cpp",
        platform="darwin",
        token_hash=hash_token(generate_token("lsw")),
        ip_address="198.51.100.24",
        status="online",
        metrics={"gpu_util_pct": 8, "vram_used_gb": 2.4, "rtf": 0.075},
        completed_tasks=38,
        failed_tasks=0,
    )

    store.upsert_worker(
        worker_id="nas-local-cpu",
        display_name="Home NAS Fallback",
        gpu_class="x86_64 CPU (Fallback)",
        gpu_score=40,
        max_concurrency=1,
        asr_backend="faster_whisper",
        platform="linux",
        token_hash=hash_token(generate_token("lsw")),
        ip_address="127.0.0.1",
        status="online",
        metrics={"cpu_util_pct": 14, "rtf": 0.42},
        completed_tasks=11,
        failed_tasks=0,
    )

    # Seed realistic worker task queue history
    t1 = store.enqueue_worker_task(
        session_id=sandbox.live_session_id,
        chunk_index=3,
        segment_rel_path="inflight/openinfra_stage_a_004.wav",
        duration_sec=180.0,
        domain_pack="tech",
        priority=120,
        task_id="tsk_demo_active_004",
    )
    leased = store.lease_next_task("gpu-workstation-01", lease_seconds=300)
    if leased:
        store.update_worker_task(
            t1["task_id"],
            worker_id="gpu-workstation-01",
            status="processing",
            progress=68,
            lease_token=leased["lease_token"],
        )

    t2 = store.enqueue_worker_task(
        session_id=sandbox.live_session_id,
        chunk_index=4,
        segment_rel_path="inflight/openinfra_stage_a_005.wav",
        duration_sec=180.0,
        domain_pack="tech",
        priority=100,
        task_id="tsk_demo_queued_005",
    )
    _ = t2
