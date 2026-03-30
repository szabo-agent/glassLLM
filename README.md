# GlassLLM

A single pane of glass for managing local LLMs via [Ollama](https://ollama.com). GlassLLM is a PyQt6 desktop application that gives you model management, chat, and real-time system monitoring all in one window.

Built for KDE Plasma with Breeze Dark theming, but runs on any Linux desktop.

---

## Screenshots

**Dashboard** — live CPU, RAM, GPU utilization, and GTT/VRAM memory with sparklines and time-series graphs. Shows currently loaded models at a glance.

![Dashboard](assets/screenshots/dashboard.png)

**Models** — installed model table with sizes and quant info alongside a discovery panel for pulling new models.

![Models](assets/screenshots/models.png)

**Chat** — streaming markdown chat with persistent session history, model selector, and export.

![Chat](assets/screenshots/chat.png)

**Monitor** — tokens/sec graph and system resources tab for deep performance insight.

![Monitor](assets/screenshots/monitor.png)

---

## Features

- **Dashboard** — Live CPU, RAM, GPU, and VRAM/GTT stats with sparklines and time-series graphs. See which models are currently loaded at a glance.
- **Models** — Browse installed models, pull new ones from a curated discovery panel, delete, load/unload, and inspect model details. Pulls show real-time progress with speed and cancel support.
- **Chat** — Streaming chat with markdown rendering. Multiple sessions with history, rename, delete, and export to markdown. Auto-titles from your first message.
- **Monitor** — Per-core CPU utilization, memory breakdown, GPU stats, and a model performance tab tracking tokens/sec across conversations.
- **Settings** — Configurable Ollama host, polling intervals, start page, system tray behavior, and auto-start.

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) installed and available on your system
- NVIDIA GPU (optional, for GPU monitoring via `pynvml`)
- AMD GPU (optional, for GPU monitoring via sysfs — includes GTT/unified memory)

## Install

```bash
git clone https://github.com/szabo-agent/glassLLM.git
cd glassLLM
python3 -m venv .venv
source .venv/bin/activate
pip install PyQt6 pyqtgraph numpy ollama psutil pynvml
```

## Run

```bash
source .venv/bin/activate
python3 glassllm.py
```

If Ollama isn't running, GlassLLM will offer to start it for you.

## Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl+1` | Dashboard |
| `Ctrl+2` | Models |
| `Ctrl+3` | Chat |
| `Ctrl+4` | Monitor |
| `Ctrl+N` | New chat |
| `Ctrl+,` | Settings |
| `Ctrl+Q` | Quit |

## Architecture

GlassLLM is a single-file application (`glassllm.py`) organized into:

- **Data classes** — `ChatMessage`, `ChatSession`, `SystemStats`, `ModelInfo`
- **Worker threads** — 8 QThread subclasses for non-blocking Ollama API calls and system polling
- **Custom widgets** — StatusLED, StatCard with sparklines, ChatBubble, PullProgressWidget, animated page stack, and more
- **Pages** — Dashboard, Models, Chat, Monitor
- **Main window** — Toolbar, sidebar navigation, status bar, system tray integration

All data flows from worker threads to the UI via `pyqtSignal`. Chat sessions are persisted as JSON in `~/.config/glassllm/chats/`. Settings use `QSettings` at `~/.config/glassllm/glassllm.conf`.

## GPU Support

GlassLLM auto-detects your GPU at startup:

- **NVIDIA** — uses `pynvml` for utilization, VRAM used/total, temperature, and power draw.
- **AMD** — reads from `/sys/class/drm/cardN/device/` sysfs. Reports GPU busy %, GTT memory (the unified system memory used by AMD APUs for model weights), temperature, and power via hwmon. No extra libraries needed.

The dashboard and status bar label memory as **VRAM** for NVIDIA/dedicated GPUs and **GTT** for AMD APUs with unified memory.

## License

MIT
