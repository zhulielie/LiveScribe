<h1 align="center">LiveScribe</h1>

<p align="center">
  <strong>零爆盘直播实时转写、局域网分布式 Whisper 与 AI 观点纪要工作台</strong><br>
  <em>Zero-Disk-Bloat Live Stream Transcriber, LAN Distributed Whisper Pool &amp; AI Insight Workbench</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/%E6%A0%B8%E5%BF%83%E8%BF%90%E8%A1%8C%E4%BE%9D%E8%B5%96-0%20(%E7%BA%AF%E6%A0%87%E5%87%86%E5%BA%93)-0F766E" alt="Zero Core Dependencies">
  <img src="https://img.shields.io/badge/RAM%20Buffer-Zero%20Disk%20Bloat-15803D" alt="Zero Disk Bloat">
  <img src="https://img.shields.io/badge/Search-SQLite%20FTS5-B45309" alt="SQLite FTS5">
  <img src="https://img.shields.io/badge/License-MIT-475569" alt="MIT License">
</p>

<p align="center">
  <a href="README.en.md">English Documentation</a> ·
  <a href="https://gitee.com/zhulielie_admin/LiveScribe">Gitee 国内高速镜像</a> ·
  <a href="docs/ARCHITECTURE.md">架构与协议文档</a>
</p>

---

## 为什么做 LiveScribe？

长期用 NAS 或家用服务器做 7×24 小时直播/网课/会议转写，最容易踩到 3 个坑：

1. **不知不觉吃爆硬盘**：一路高清视频录 24 小时轻松破百 GB，既占满存储又狂磨 NAS 机械盘。
2. **弱算力设备跑不动大模型**：低功耗 NAS 适合常驻抓流，但跑不动 `large-v3-turbo`；家里闲置的游戏本 / GPU 工作站又没接进流水线。
3. **切片断句 + 专业术语频错**：每隔几分钟切一段容易把一句话拦腰截断，专业缩写（`vLLM`、`PagedAttention`、`KV Cache`、`LSM-Tree`、`EBITDA` 等）常被转成同音错字，事后很难检索复盘。

**LiveScribe** 用极简、零臃肿的 **Python 3.11+ 标准库核心** 解决整条链路：

- **零爆盘 RAM 缓冲守卫（Zero-Disk-Bloat）**：优先把滚动音频切片写入 `/dev/shm`（Linux `tmpfs` 内存盘，Windows/macOS 自动回退临时目录），字幕原子提交后自动清理缓冲音频；由独立后台巡检线程配合 `--max-disk-mb` 预算上限与跨进程 SQLite 队列保护协同管理，防止 24/7 录制耗尽存储。
- **8 秒尾部重叠拼接与显式封片**：直播抓流通过 FFmpeg `-segment_list` 显式发布已封口切片，并独立缓存约 256 KB 的 8 秒尾部音频用于下一段拼接（本地与分布式均可用），识别后自动裁掉重复时间窗，降低跨段断词率。
- **可插拔 ASR + 局域网分布式 GPU 池**：同时支持本地 `whisper.cpp`（CUDA / ROCm / Metal / CPU）、`faster-whisper` 与 OpenAI 兼容 `/v1/audio/transcriptions` 接口；内置 Pull-Lease 分布式调度协议（Bearer Token 鉴权 + 租约超时自动重排 + 跨进程 GPU 串行锁降低并发显存 OOM 风险），低功耗 NAS 抓流、闲置显卡节点拉单转写。
- **领域可插拔术语纠偏（Domain Packs）**：内置 `tech` / `lecture` / `finance` / `general` 四套 JSON 词包（同时支持自定义 JSON/YAML 扩展），同时注入 Whisper `--prompt` 热词并做转后精确/模糊纠偏，在界面上直接高亮 `原词 → 纠偏` Diff。
- **AI 结构化观点纪要 + SQLite FTS5 全文检索**：兼容任意 OpenAI 接口（OpenAI / DeepSeek / Ollama / vLLM），自动输出核心摘要、关键观点、可点击跳转的章节时间轴、时间戳金句与行动项（未配 API Key 时自带本地离线提炼兜底），全库字幕与纪要支持毫秒级中英文全文检索及 Markdown / SRT / TXT 导出。

---

## 界面实拍预览（均由 `--demo` 纯虚构沙盒数据实机渲染）

<p align="center">
  <img src="docs/screenshots/desktop-workbench.png" alt="LiveScribe 暖白纸实时字幕与术语纠偏 Diff 高亮" width="100%">
  <br><em>暖白纸主题 · 实时滚动字幕、内联领域术语自动纠偏 Diff 高亮与顶部 RAM 守卫实时水位</em>
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/desktop-insights-dark.png" alt="LiveScribe 夜间模式 AI 结构化观点纪要" width="100%">
      <p align="center"><em>夜间工作台 · AI 结构化观点纪要、可跳转章节时间轴与时间戳金句</em></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/desktop-cluster.png" alt="LiveScribe 局域网分布式 GPU 节点池与租约队列" width="100%">
      <p align="center"><em>局域网 GPU 集群 · 多节点算力评分、租约进度与一键接入命令</em></p>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/screenshots/mobile-workbench.png" alt="LiveScribe 移动端响应式工作台" width="36%">
  <br><em>移动端自适应视图（390px 零横向溢出，手机随时查看直播字幕与纪要）</em>
</p>

---

## 3 秒零配置体验（`--demo` 隔离演示沙盒）

只需 **Python 3.11+**，**无需 `pip install`、无需 FFmpeg、无需任何 API Key**：

```bash
# 克隆仓库（GitHub 或 Gitee 国内高速镜像任选）
git clone https://github.com/zhulielie/LiveScribe.git
# 国内镜像：git clone https://gitee.com/zhulielie_admin/LiveScribe.git
cd LiveScribe

# 一键启动完全隔离的临时演示沙盒（退出自动清理，不污染当前目录）
python -m livescribe --demo
```

打开浏览器即可体验：
- 3 路纯虚构示范会话（技术峰会主题演讲、高校分布式系统课堂、公开财报电话会）；
- 点击顶部 **「⚡ 模拟实时切片」**，实时观察字幕写入、术语 Diff 高亮与原始音频自动清理省盘；
- 按 `/` 测试 SQLite FTS5 中英文全文秒搜并跳回原话时间戳。

---

## 系统架构

```mermaid
flowchart LR
    A[HLS / RTMP / FLV 或外部录制目录] -->|纯音频 16kHz 滚动切片| B[RAM 缓冲守卫\n/dev/shm 或 tmpfs\n--max-disk-mb 硬上限]
    B -->|8s 尾部重叠防断句| C{转写调度}
    C -->|本地直跑| D[whisper.cpp / faster-whisper / OpenAI API]
    C -->|局域网卸载| E[Pull-Lease 分布式队列\nBearer Token + 租约续期]
    E -->|Range 断点下载| F[闲置 GPU Worker 节点\nCUDA / ROCm / Metal]
    D --> G[Domain Pack 词包\n热词注入 + 术语 Diff 纠偏]
    F --> G
    G --> H[(SQLite + FTS5\n字幕 / 纪要 / 队列)]
    G -->|转完即删| B
    H --> I[OpenAI 兼容 LLM\n摘要 / 章节 / 金句 / 行动项]
    H --> J[响应式 Web 工作台\n暖白纸 & 夜间双主题]
```

更多协议与内部实现细节请见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 常用工作流

### 1. 安装 CLI（可选）

```bash
pip install --no-deps .
# 可选增强：按需安装 faster-whisper 或 PyYAML
# pip install ".[faster-whisper,yaml]"
```

### 2. 配置 ASR 后端并启动本机工作台（默认仅绑定 `127.0.0.1:8765`）

> **ASR 后端前置要求**：本机默认后端为 `whisper_cpp`（需已安装 `whisper-cli` 并在 `.env` 设置 `LIVESCRIBE_WHISPER_CPP_MODEL` 指向 `ggml-*.bin` 模型）；若希望免编译本地推理，可改用 `--asr-backend faster_whisper`（配合 `pip install ".[faster-whisper]"`）或 `--asr-backend openai_api`（兼容任意 `/v1/audio/transcriptions` 接口）。原生 Python 运行会自动读取当前目录下的 `.env` 文件。

```bash
cp .env.example .env
python -m livescribe serve --max-disk-mb 512 --open
```

### 3. 直接抓流实时转写（纯音频直进内存盘，零视频落盘）

```bash
python -m livescribe record "https://stream.example.org/live/stage.m3u8" \
  --channel "OpenInfra Stage" \
  --domain tech \
  --segment-seconds 180 \
  --max-disk-mb 512
```

### 4. 监听外部录制目录（兼容 DouyinLiveRecorder 等外部工具）

如果你使用外部直播录制器（如 [`ihmily/DouyinLiveRecorder`](https://github.com/ihmily/DouyinLiveRecorder)）把分段文件写入 `tmpfs` 或指定目录，LiveScribe 可以直接作为下游实时转写与 AI 纪要引擎接入：

```bash
python -m livescribe watch /dev/shm/recordings --domain tech --delete-after
# 或随 Web 工作台一并开启监听并派发给局域网 GPU Worker（对外监听须同时指定 --host 与 --token，完整组网见第 5 节）：
python -m livescribe serve \
  --host 0.0.0.0 \
  --token "YOUR_STRONG_CLUSTER_TOKEN" \
  --watch-dir /dev/shm/recordings \
  --domain tech \
  --distributed
```

### 5. NAS + 局域网闲置 GPU 分布式组网

```bash
# ① 在 NAS / 中心节点启动服务端（绑定非环回网卡时必须提供 --token）
python -m livescribe serve \
  --host 0.0.0.0 \
  --port 8765 \
  --token "YOUR_STRONG_CLUSTER_TOKEN" \
  --max-disk-mb 512

# ② 在局域网任意装有 CUDA / ROCm / Metal 显卡的电脑上启动 Worker
python -m livescribe worker \
  --server http://<NAS_LAN_IP>:8765 \
  --token "YOUR_STRONG_CLUSTER_TOKEN" \
  --gpu-class "RTX 4090 24GB" \
  --gpu-score 240
```

### 6. 本地单文件转写、AI 提炼与全文检索

```bash
# 转写单个音视频并生成结构化 Markdown 纪要
python -m livescribe transcribe ./talk.mp4 --domain lecture --analyze -o ./talk-notes.md

# SQLite FTS5 全文搜索历史字幕与纪要
python -m livescribe search "PagedAttention"

# 模拟检查或强制执行缓冲盘配额清理
python -m livescribe cleanup --dry-run --max-disk-mb 512
```

### 7. Docker Compose 一键部署（内置 `tmpfs` 内存缓冲挂载）

> 注：默认镜像包含精简版 Python 3.12 + `ffmpeg`，默认 `worker` profile 使用 `openai_api` 兼容转写接口；如需在宿主机利用本地 CUDA / ROCm / Metal 显卡跑 `whisper.cpp`，建议直接在显卡宿主机运行 `livescribe worker`。

```bash
export LIVESCRIBE_API_TOKEN="replace-with-a-strong-random-token"
docker compose up -d
# 如需同时起一个容器内 API Worker：
docker compose --profile worker up -d
```

---

## 自定义领域词包（Domain Packs）

在 `--packs-dir` 目录放入任意 `.json` 或 `.yaml` 文件即可自动加载：

```yaml
id: robotics
name: Robotics & Embodied AI
description: ROS2, SLAM, and manipulation seminars
prompt_prefix: "Robotics engineering seminar terms:"
hotwords:
  - ROS2
  - LiDAR
  - Isaac Gym
rules:
  - canonical: LiDAR
    aliases: ["激光雷达Lidar", "Lidaar"]
    category: sensor
```

---

## 安全与隐私底线

- **默认严格仅监听 `127.0.0.1`**：未设置 `--token` / `LIVESCRIBE_API_TOKEN` 时拒绝绑定 `0.0.0.0` 或局域网网卡（Fail-Closed）。
- **严格鉴权与防重放基础防线**：所有分布式 Worker 注册、心跳、拉取、音频下载与回调接口均强制常量时间校验 Bearer Token；浏览器写接口校验 `Origin` / `Host` / `Sec-Fetch-Site` 防御 CSRF。
- **零任意命令执行、零路径穿越**：全部 `ffmpeg` / `whisper-cli` 调用均采用列表参数（`shell=False`），严格校验流协议白名单并禁止 `-` 参数注入；所有文件清理与下载均经 `Path.resolve().is_relative_to(...)` 沙箱约束。
- **日志自动脱敏**：错误输出与会话元数据自动剥离 Bearer Token、`sk-*` 密钥及 URL 内嵌密码。

---

## 运行测试

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 致谢与许可

- 本项目采用 [MIT License](LICENSE) 开源。
- 外部直播录制目录监听工作流设计受到优秀开源项目 [ihmily/DouyinLiveRecorder](https://github.com/ihmily/DouyinLiveRecorder) 启发，LiveScribe 保持完全独立，不包含任何平台抓流或第三方私有代码，可按需通过 `--watch-dir` 松耦合集成。
- 语音识别后端生态致谢 [ggerganov/whisper.cpp](https://github.com/ggml-org/whisper.cpp) 与 [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper)。
