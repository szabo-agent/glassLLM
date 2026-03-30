#!/usr/bin/env python3
"""
GlassLLM — A single pane of glass for local LLM management via Ollama.

Requirements:
    pip install PyQt6 pyqtgraph ollama psutil pynvml

Usage:
    python3 glassllm.py
"""

# === Imports ===
import sys
import os
import json
import uuid
import time
import subprocess
from collections import deque
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import (
    Qt, QThread, pyqtSignal, QPropertyAnimation, QEasingCurve,
    QTimer, QSize, QPoint, QSettings, QAbstractAnimation,
)
from PyQt6.QtGui import (
    QIcon, QPainter, QColor, QAction, QFont, QKeySequence,
    QTextCursor, QPen, QBrush, QShortcut, QLinearGradient,
)
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QStackedWidget, QPushButton, QLabel, QFrame, QSplitter,
    QTableWidget, QTableWidgetItem, QHeaderView, QTextEdit,
    QTextBrowser, QComboBox, QLineEdit, QListWidget, QListWidgetItem,
    QProgressBar, QDialog, QDialogButtonBox, QTabWidget, QGridLayout,
    QSpinBox, QCheckBox, QGroupBox, QFormLayout, QMenu, QMessageBox,
    QSystemTrayIcon, QToolBar, QStatusBar, QSizePolicy, QScrollArea,
    QAbstractItemView, QSpacerItem, QInputDialog, QFileDialog,
)

import ollama
import psutil

import pyqtgraph as pg
import numpy as np

# === GPU Detection ===
# Try NVIDIA first (pynvml), then fall back to AMD (sysfs)
GPU_TYPE = None  # "nvidia", "amd", or None
_nvidia_handle = None
_amd_card_path = None

try:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        import pynvml
    pynvml.nvmlInit()
    _nvidia_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    GPU_TYPE = "nvidia"
except Exception:
    pass

if GPU_TYPE is None:
    # Scan for AMD GPU via sysfs
    _drm = Path("/sys/class/drm")
    if _drm.exists():
        for _card in sorted(_drm.iterdir()):
            if not _card.name.startswith("card") or "-" in _card.name:
                continue
            _dev = _card / "device"
            _vendor_path = _dev / "vendor"
            if _vendor_path.exists():
                try:
                    _vid = _vendor_path.read_text().strip()
                    if _vid == "0x1002":  # AMD
                        # Verify we can actually read GPU stats
                        if (_dev / "gpu_busy_percent").exists():
                            _amd_card_path = _dev
                            GPU_TYPE = "amd"
                            break
                except Exception:
                    pass

HAS_GPU = GPU_TYPE is not None


def _read_sysfs_int(path: Path) -> Optional[int]:
    """Read an integer from a sysfs file, or None on failure."""
    try:
        return int(path.read_text().strip())
    except Exception:
        return None

# === Constants ===
APP_NAME = "GlassLLM"
APP_VERSION = "0.1.0"
ORG_NAME = "glassllm"

CONFIG_DIR = Path.home() / ".config" / "glassllm"
CHATS_DIR = CONFIG_DIR / "chats"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
CHATS_DIR.mkdir(parents=True, exist_ok=True)

# Accent colors
ACCENT = "#6366F1"
ACCENT_HOVER = "#818cf8"
ACCENT_PRESSED = "#4f46e5"

# Theme colors
BASE = "#1e1e2e"
SURFACE = "#2a2a3c"
BORDER = "#3a3a4c"
TEXT = "#cdd6f4"
TEXT_SUBTLE = "#a6adc8"
GREEN = "#a6e3a1"
YELLOW = "#f9e2af"
RED = "#f38ba8"
BLUE = "#89b4fa"
PINK = "#f5c2e7"

# Pyqtgraph configuration
pg.setConfigOptions(
    background=BASE,
    foreground=TEXT,
    antialias=True,
)

# Popular models for discovery
POPULAR_MODELS = [
    {"name": "llama3.2", "description": "Meta's latest Llama model, great all-rounder", "sizes": ["1b", "3b"]},
    {"name": "llama3.1", "description": "Meta's powerful Llama 3.1 model", "sizes": ["8b", "70b", "405b"]},
    {"name": "gemma2", "description": "Google's efficient Gemma 2 model", "sizes": ["2b", "9b", "27b"]},
    {"name": "gemma3", "description": "Google's latest Gemma 3 model", "sizes": ["1b", "4b", "12b", "27b"]},
    {"name": "qwen2.5", "description": "Alibaba's strong multilingual model", "sizes": ["0.5b", "1.5b", "3b", "7b", "14b", "32b", "72b"]},
    {"name": "phi4", "description": "Microsoft's compact, capable model", "sizes": ["14b"]},
    {"name": "mistral", "description": "Mistral AI's efficient 7B model", "sizes": ["7b"]},
    {"name": "mixtral", "description": "Mistral's mixture-of-experts model", "sizes": ["8x7b", "8x22b"]},
    {"name": "deepseek-r1", "description": "DeepSeek's reasoning model", "sizes": ["1.5b", "7b", "8b", "14b", "32b", "70b", "671b"]},
    {"name": "codellama", "description": "Meta's code-specialized Llama model", "sizes": ["7b", "13b", "34b", "70b"]},
    {"name": "nomic-embed-text", "description": "High-performance text embedding model", "sizes": ["v1.5"]},
    {"name": "starcoder2", "description": "BigCode's code generation model", "sizes": ["3b", "7b", "15b"]},
]


# === Helpers ===
def _attr(obj, key, default=None):
    """Access attribute or dict key — handles both Pydantic models and dicts."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _fmt_size(b: int) -> str:
    if b <= 0:
        return "--"
    gb = b / (1024 ** 3)
    if gb >= 1:
        return f"{gb:.1f} GB"
    mb = b / (1024 ** 2)
    if mb >= 1:
        return f"{mb:.0f} MB"
    return f"{b / 1024:.0f} KB"


# === QSS Stylesheet ===
STYLESHEET = f"""
QMainWindow {{
    background-color: {BASE};
}}
QWidget {{
    color: {TEXT};
    font-family: "Noto Sans", "Segoe UI", sans-serif;
    font-size: 13px;
}}
QToolBar {{
    background-color: {SURFACE};
    border-bottom: 1px solid {BORDER};
    padding: 4px 8px;
    spacing: 8px;
}}
QStatusBar {{
    background-color: {SURFACE};
    border-top: 1px solid {BORDER};
    color: {TEXT_SUBTLE};
    font-size: 12px;
}}
QStatusBar::item {{
    border: none;
}}

/* Sidebar */
QFrame#sidebar {{
    background-color: {SURFACE};
    border-right: 1px solid {BORDER};
}}
QPushButton.sidebar-btn {{
    background-color: transparent;
    border: none;
    border-radius: 8px;
    color: {TEXT_SUBTLE};
    text-align: left;
    padding: 10px 16px;
    font-size: 13px;
}}
QPushButton.sidebar-btn:hover {{
    background-color: {BORDER};
    color: {TEXT};
}}
QPushButton.sidebar-btn:checked {{
    background-color: {ACCENT};
    color: white;
}}

/* Generic Frame/Card */
QFrame.card {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}

/* Tables */
QTableWidget {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 8px;
    gridline-color: {BORDER};
    selection-background-color: {ACCENT};
    selection-color: white;
}}
QTableWidget::item {{
    padding: 6px 10px;
}}
QHeaderView::section {{
    background-color: {BASE};
    color: {TEXT_SUBTLE};
    border: none;
    border-bottom: 1px solid {BORDER};
    padding: 8px 10px;
    font-weight: bold;
    font-size: 12px;
}}

/* Buttons */
QPushButton {{
    background-color: {ACCENT};
    color: white;
    border: none;
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: bold;
}}
QPushButton:hover {{
    background-color: {ACCENT_HOVER};
}}
QPushButton:pressed {{
    background-color: {ACCENT_PRESSED};
}}
QPushButton:disabled {{
    background-color: {BORDER};
    color: {TEXT_SUBTLE};
}}
QPushButton.flat {{
    background-color: transparent;
    color: {TEXT};
    font-weight: normal;
}}
QPushButton.flat:hover {{
    background-color: {BORDER};
}}
QPushButton.danger {{
    background-color: {RED};
    color: {BASE};
}}
QPushButton.danger:hover {{
    background-color: #f5a0b8;
}}

/* Inputs */
QLineEdit, QTextEdit, QSpinBox {{
    background-color: {BASE};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 8px;
    color: {TEXT};
    selection-background-color: {ACCENT};
}}
QLineEdit:focus, QTextEdit:focus, QSpinBox:focus {{
    border-color: {ACCENT};
}}

/* ComboBox */
QComboBox {{
    background-color: {BASE};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 6px 12px;
    color: {TEXT};
    min-width: 120px;
}}
QComboBox:hover {{
    border-color: {ACCENT};
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
}}
QComboBox QAbstractItemView {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    selection-background-color: {ACCENT};
    selection-color: white;
}}

/* ScrollBar */
QScrollBar:vertical {{
    background-color: transparent;
    width: 8px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background-color: {BORDER};
    border-radius: 4px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{
    background-color: {TEXT_SUBTLE};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QScrollBar:horizontal {{
    background-color: transparent;
    height: 8px;
    margin: 0;
}}
QScrollBar::handle:horizontal {{
    background-color: {BORDER};
    border-radius: 4px;
    min-width: 30px;
}}
QScrollBar::handle:horizontal:hover {{
    background-color: {TEXT_SUBTLE};
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}

/* ProgressBar */
QProgressBar {{
    background-color: {BASE};
    border: 1px solid {BORDER};
    border-radius: 4px;
    text-align: center;
    color: {TEXT};
    height: 20px;
}}
QProgressBar::chunk {{
    background-color: {ACCENT};
    border-radius: 3px;
}}

/* TabWidget */
QTabWidget::pane {{
    border: 1px solid {BORDER};
    border-radius: 8px;
    background-color: {SURFACE};
}}
QTabBar::tab {{
    background-color: {BASE};
    color: {TEXT_SUBTLE};
    border: 1px solid {BORDER};
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 8px 16px;
    margin-right: 2px;
}}
QTabBar::tab:selected {{
    background-color: {SURFACE};
    color: {TEXT};
    border-bottom: 2px solid {ACCENT};
}}
QTabBar::tab:hover:!selected {{
    background-color: {BORDER};
}}

/* ListWidget */
QListWidget {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 8px;
    outline: none;
}}
QListWidget::item {{
    padding: 8px 12px;
    border-radius: 4px;
}}
QListWidget::item:selected {{
    background-color: {ACCENT};
    color: white;
}}
QListWidget::item:hover:!selected {{
    background-color: {BORDER};
}}

/* Menu */
QMenu {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 4px;
}}
QMenu::item {{
    padding: 8px 24px;
    border-radius: 4px;
}}
QMenu::item:selected {{
    background-color: {ACCENT};
    color: white;
}}
QMenu::separator {{
    height: 1px;
    background-color: {BORDER};
    margin: 4px 8px;
}}

/* Dialog */
QDialog {{
    background-color: {BASE};
}}
QGroupBox {{
    border: 1px solid {BORDER};
    border-radius: 8px;
    margin-top: 16px;
    padding-top: 16px;
    font-weight: bold;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: {ACCENT};
}}
QCheckBox::indicator {{
    width: 18px;
    height: 18px;
    border: 2px solid {BORDER};
    border-radius: 4px;
    background-color: {BASE};
}}
QCheckBox::indicator:checked {{
    background-color: {ACCENT};
    border-color: {ACCENT};
}}

/* TextBrowser (for chat/markdown) */
QTextBrowser {{
    background-color: transparent;
    border: none;
    color: {TEXT};
}}

/* Splitter */
QSplitter::handle {{
    background-color: {BORDER};
}}
QSplitter::handle:horizontal {{
    width: 1px;
}}
QSplitter::handle:vertical {{
    height: 1px;
}}

/* ToolTip */
QToolTip {{
    background-color: {SURFACE};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 4px 8px;
}}
"""


# === Data Classes ===
@dataclass
class ChatMessage:
    role: str  # "user", "assistant", "system"
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class ChatSession:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    title: str = "New Chat"
    model: str = ""
    messages: list = field(default_factory=list)
    created: str = field(default_factory=lambda: datetime.now().isoformat())
    updated: str = field(default_factory=lambda: datetime.now().isoformat())

    def save(self):
        path = CHATS_DIR / f"{self.id}.json"
        self.updated = datetime.now().isoformat()
        data = {
            "id": self.id,
            "title": self.title,
            "model": self.model,
            "messages": [asdict(m) if isinstance(m, ChatMessage) else m for m in self.messages],
            "created": self.created,
            "updated": self.updated,
        }
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        tmp.rename(path)

    @classmethod
    def load(cls, path: Path) -> "ChatSession":
        with open(path) as f:
            data = json.load(f)
        session = cls(
            id=data["id"],
            title=data.get("title", "Untitled"),
            model=data.get("model", ""),
            created=data.get("created", ""),
            updated=data.get("updated", ""),
        )
        session.messages = [
            ChatMessage(**m) for m in data.get("messages", [])
        ]
        return session


@dataclass
class SystemStats:
    cpu_percent: float = 0.0
    cpu_per_core: list = field(default_factory=list)
    ram_used: float = 0.0
    ram_total: float = 0.0
    gpu_util: Optional[float] = None
    gpu_vram_used: Optional[float] = None
    gpu_vram_total: Optional[float] = None
    gpu_name: str = ""
    gpu_mem_label: str = "VRAM"  # "VRAM" for nvidia/dedicated, "GTT" for AMD unified
    gpu_temp: Optional[float] = None  # degrees C
    gpu_power: Optional[float] = None  # watts


@dataclass
class ModelInfo:
    name: str = ""
    size: int = 0
    quant: str = ""
    parameter_size: str = ""
    family: str = ""
    modified: str = ""
    loaded: bool = False
    vram: int = 0
    expires: str = ""


# === Worker Threads ===
class OllamaConnectionWorker(QThread):
    connected = pyqtSignal(bool)

    def __init__(self, host: str = "http://localhost:11434"):
        super().__init__()
        self._host = host
        self._running = True

    def request_stop(self):
        self._running = False

    def run(self):
        while self._running:
            try:
                client = ollama.Client(host=self._host)
                client.list()
                self.connected.emit(True)
            except Exception:
                self.connected.emit(False)
            self.msleep(5000)


class SystemStatsWorker(QThread):
    stats_updated = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self._running = True

    def request_stop(self):
        self._running = False

    def run(self):
        while self._running:
            stats = SystemStats()
            stats.cpu_percent = psutil.cpu_percent(interval=0.1)
            stats.cpu_per_core = psutil.cpu_percent(percpu=True)
            mem = psutil.virtual_memory()
            stats.ram_used = mem.used / (1024 ** 3)
            stats.ram_total = mem.total / (1024 ** 3)

            if GPU_TYPE == "nvidia":
                try:
                    util = pynvml.nvmlDeviceGetUtilizationRates(_nvidia_handle)
                    mem_info = pynvml.nvmlDeviceGetMemoryInfo(_nvidia_handle)
                    name = pynvml.nvmlDeviceGetName(_nvidia_handle)
                    if isinstance(name, bytes):
                        name = name.decode()
                    stats.gpu_util = util.gpu
                    stats.gpu_vram_used = mem_info.used / (1024 ** 3)
                    stats.gpu_vram_total = mem_info.total / (1024 ** 3)
                    stats.gpu_name = name
                    stats.gpu_mem_label = "VRAM"
                except Exception:
                    pass

            elif GPU_TYPE == "amd" and _amd_card_path is not None:
                try:
                    busy = _read_sysfs_int(_amd_card_path / "gpu_busy_percent")
                    if busy is not None:
                        stats.gpu_util = float(busy)

                    # Use GTT (unified/shared system memory) as primary —
                    # this is where Ollama loads models on AMD APUs/iGPUs.
                    # Fall back to dedicated VRAM if GTT isn't available.
                    gtt_used = _read_sysfs_int(_amd_card_path / "mem_info_gtt_used")
                    gtt_total = _read_sysfs_int(_amd_card_path / "mem_info_gtt_total")
                    vram_used = _read_sysfs_int(_amd_card_path / "mem_info_vram_used")
                    vram_total = _read_sysfs_int(_amd_card_path / "mem_info_vram_total")

                    if gtt_total and gtt_total > 0:
                        stats.gpu_vram_used = gtt_used / (1024 ** 3)
                        stats.gpu_vram_total = gtt_total / (1024 ** 3)
                        stats.gpu_mem_label = "GTT"
                    elif vram_total and vram_total > 0:
                        stats.gpu_vram_used = vram_used / (1024 ** 3)
                        stats.gpu_vram_total = vram_total / (1024 ** 3)
                        stats.gpu_mem_label = "VRAM"

                    # GPU name from marketing_name or DRM
                    name_path = _amd_card_path.parent / "product_name"
                    if not name_path.exists():
                        name_path = _amd_card_path.parent / "pp_dpm_sclk"
                    if name_path.exists():
                        stats.gpu_name = "AMD GPU"
                    else:
                        stats.gpu_name = "AMD GPU"

                    # Temperature from hwmon
                    hwmon_dir = _amd_card_path / "hwmon"
                    if hwmon_dir.exists():
                        for hw in hwmon_dir.iterdir():
                            temp_path = hw / "temp1_input"
                            if temp_path.exists():
                                t = _read_sysfs_int(temp_path)
                                if t is not None:
                                    stats.gpu_temp = t / 1000.0
                            power_path = hw / "power1_average"
                            if not power_path.exists():
                                power_path = hw / "power1_input"
                            if power_path.exists():
                                p = _read_sysfs_int(power_path)
                                if p is not None:
                                    stats.gpu_power = p / 1_000_000.0
                            break  # only first hwmon
                except Exception:
                    pass

            self.stats_updated.emit(stats)
            self.msleep(1000)


class ModelListWorker(QThread):
    models_updated = pyqtSignal(list, list)  # installed, running

    def __init__(self, host: str = "http://localhost:11434"):
        super().__init__()
        self._host = host
        self._running = True

    def request_stop(self):
        self._running = False

    def run(self):
        while self._running:
            try:
                client = ollama.Client(host=self._host)
                installed_resp = client.list()
                running_resp = client.ps()

                # Handle both Pydantic (ollama>=0.4) and dict responses
                installed_models = _attr(installed_resp, "models", []) or []
                running_models = _attr(running_resp, "models", []) or []

                running_names = set()
                running_info = {}
                for m in running_models:
                    name = _attr(m, "name", "") or _attr(m, "model", "")
                    running_names.add(name)
                    running_info[name] = m

                models = []
                for m in installed_models:
                    name = _attr(m, "name", "") or _attr(m, "model", "")
                    details = _attr(m, "details", {}) or {}
                    r = running_info.get(name, {})
                    info = ModelInfo(
                        name=name,
                        size=_attr(m, "size", 0) or 0,
                        quant=_attr(details, "quantization_level", "") or "",
                        parameter_size=_attr(details, "parameter_size", "") or "",
                        family=_attr(details, "family", "") or "",
                        modified=str(_attr(m, "modified_at", "") or ""),
                        loaded=name in running_names,
                        vram=_attr(r, "size_vram", 0) or 0,
                        expires=str(_attr(r, "expires_at", "") or ""),
                    )
                    models.append(info)

                loaded = [m for m in models if m.loaded]
                self.models_updated.emit(models, loaded)
            except Exception:
                self.models_updated.emit([], [])
            self.msleep(5000)


class ModelPullWorker(QThread):
    progress = pyqtSignal(str, int, int)  # status, completed, total
    finished = pyqtSignal(bool, str)  # success, message

    def __init__(self, model_name: str, host: str = "http://localhost:11434"):
        super().__init__()
        self._model_name = model_name
        self._host = host
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            client = ollama.Client(host=self._host)
            for chunk in client.pull(self._model_name, stream=True):
                if self._cancelled:
                    self.finished.emit(False, "Cancelled")
                    return
                status = _attr(chunk, "status", "") or ""
                completed = _attr(chunk, "completed", 0) or 0
                total = _attr(chunk, "total", 0) or 0
                self.progress.emit(status, completed, total)
            self.finished.emit(True, f"Successfully pulled {self._model_name}")
        except Exception as e:
            self.finished.emit(False, str(e))


class ModelDeleteWorker(QThread):
    finished = pyqtSignal(bool, str)

    def __init__(self, model_name: str, host: str = "http://localhost:11434"):
        super().__init__()
        self._model_name = model_name
        self._host = host

    def run(self):
        try:
            client = ollama.Client(host=self._host)
            client.delete(self._model_name)
            self.finished.emit(True, f"Deleted {self._model_name}")
        except Exception as e:
            self.finished.emit(False, str(e))


class ChatWorker(QThread):
    token_received = pyqtSignal(str)
    response_complete = pyqtSignal(str)
    stats_received = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, model: str, messages: list, host: str = "http://localhost:11434"):
        super().__init__()
        self._model = model
        self._messages = messages
        self._host = host
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            client = ollama.Client(host=self._host)
            full_response = ""
            for chunk in client.chat(
                model=self._model,
                messages=self._messages,
                stream=True,
            ):
                if self._cancelled:
                    return
                msg = _attr(chunk, "message", None)
                token = ""
                if msg is not None:
                    token = _attr(msg, "content", "") or ""
                if token:
                    full_response += token
                    self.token_received.emit(token)
                if _attr(chunk, "done", False):
                    stats = {
                        "total_duration": _attr(chunk, "total_duration", 0) or 0,
                        "eval_count": _attr(chunk, "eval_count", 0) or 0,
                        "eval_duration": _attr(chunk, "eval_duration", 0) or 0,
                        "prompt_eval_count": _attr(chunk, "prompt_eval_count", 0) or 0,
                    }
                    self.stats_received.emit(stats)
            self.response_complete.emit(full_response)
        except Exception as e:
            self.error.emit(str(e))


class ModelActionWorker(QThread):
    finished = pyqtSignal(bool, str)

    def __init__(self, model_name: str, action: str, host: str = "http://localhost:11434"):
        super().__init__()
        self._model_name = model_name
        self._action = action  # "load" or "unload"
        self._host = host

    def run(self):
        try:
            client = ollama.Client(host=self._host)
            if self._action == "load":
                # Use generate with empty prompt to preload model
                client.generate(model=self._model_name, prompt=" ", keep_alive=-1)
                self.finished.emit(True, f"Loaded {self._model_name}")
            else:
                client.generate(model=self._model_name, prompt=" ", keep_alive=0)
                self.finished.emit(True, f"Unloaded {self._model_name}")
        except Exception as e:
            self.finished.emit(False, str(e))


class ModelShowWorker(QThread):
    info_ready = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, model_name: str, host: str = "http://localhost:11434"):
        super().__init__()
        self._model_name = model_name
        self._host = host

    def run(self):
        try:
            client = ollama.Client(host=self._host)
            info = client.show(self._model_name)
            # Convert Pydantic model to dict
            if hasattr(info, "model_dump"):
                info = info.model_dump()
            elif not isinstance(info, dict):
                info = {k: getattr(info, k, None) for k in dir(info)
                        if not k.startswith("_") and not callable(getattr(info, k, None))}
            self.info_ready.emit(info)
        except Exception as e:
            self.error.emit(str(e))


# === Custom Widgets ===
class StatusLED(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(16, 16)
        self._color = QColor(RED)

    def set_connected(self, connected: bool):
        self._color = QColor(GREEN) if connected else QColor(RED)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        # Glow effect
        glow = QColor(self._color)
        glow.setAlpha(60)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(glow))
        painter.drawEllipse(0, 0, 16, 16)
        # Core dot
        painter.setBrush(QBrush(self._color))
        painter.drawEllipse(3, 3, 10, 10)
        painter.end()


class SidebarButton(QPushButton):
    def __init__(self, text: str, icon_name: str = "", parent=None):
        super().__init__(parent)
        self.setText(text)
        self.setCheckable(True)
        self.setProperty("class", "sidebar-btn")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(42)
        icon = QIcon.fromTheme(icon_name)
        if not icon.isNull():
            self.setIcon(icon)
            self.setIconSize(QSize(20, 20))


class Sidebar(QFrame):
    page_changed = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("sidebar")
        self.setFixedWidth(180)
        self._buttons: list[SidebarButton] = []

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(8, 12, 8, 12)
        self._layout.setSpacing(4)

        title = QLabel(APP_NAME)
        title.setStyleSheet(f"font-size: 18px; font-weight: bold; color: {ACCENT}; padding: 8px 16px;")
        self._layout.addWidget(title)
        self._layout.addSpacing(12)

    def add_button(self, text: str, icon_name: str = "") -> SidebarButton:
        btn = SidebarButton(text, icon_name)
        idx = len(self._buttons)
        btn.clicked.connect(lambda checked, i=idx: self._on_click(i))
        self._layout.addWidget(btn)
        self._buttons.append(btn)
        if idx == 0:
            btn.setChecked(True)
        return btn

    def finish(self):
        self._layout.addStretch()

    def _on_click(self, index: int):
        for i, btn in enumerate(self._buttons):
            btn.setChecked(i == index)
        self.page_changed.emit(index)

    def set_page(self, index: int):
        for i, btn in enumerate(self._buttons):
            btn.setChecked(i == index)
        self.page_changed.emit(index)


class AnimatedStackedWidget(QStackedWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._animating = False
        self._next_index = 0

    def slide_to(self, index: int):
        if index == self.currentIndex() or index < 0 or index >= self.count():
            return
        if self._animating:
            # Finish immediately — jump to target
            self.setCurrentIndex(self._next_index)
            self._animating = False

        current = self.currentWidget()
        target = self.widget(index)
        self._next_index = index
        self._animating = True

        width = self.width()
        direction = 1 if index > self.currentIndex() else -1

        target.setGeometry(direction * width, 0, width, self.height())
        target.show()

        self._anim_current = QPropertyAnimation(current, b"pos")
        self._anim_current.setDuration(200)
        self._anim_current.setStartValue(QPoint(0, 0))
        self._anim_current.setEndValue(QPoint(-direction * width, 0))
        self._anim_current.setEasingCurve(QEasingCurve.Type.OutCubic)

        self._anim_target = QPropertyAnimation(target, b"pos")
        self._anim_target.setDuration(200)
        self._anim_target.setStartValue(QPoint(direction * width, 0))
        self._anim_target.setEndValue(QPoint(0, 0))
        self._anim_target.setEasingCurve(QEasingCurve.Type.OutCubic)

        self._anim_target.finished.connect(self._on_animation_done)
        self._anim_current.start(QAbstractAnimation.DeletionPolicy.DeleteWhenStopped)
        self._anim_target.start(QAbstractAnimation.DeletionPolicy.DeleteWhenStopped)

    def _on_animation_done(self):
        self.setCurrentIndex(self._next_index)
        self._animating = False


class FloatingActionButton(QPushButton):
    def __init__(self, icon_name: str = "list-add", parent=None):
        super().__init__(parent)
        self.setFixedSize(56, 56)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(f"""
            QPushButton {{
                background-color: {ACCENT};
                border-radius: 28px;
                border: none;
            }}
            QPushButton:hover {{
                background-color: {ACCENT_HOVER};
            }}
        """)
        icon = QIcon.fromTheme(icon_name)
        if not icon.isNull():
            self.setIcon(icon)
            self.setIconSize(QSize(24, 24))

    def reposition(self):
        if self.parent():
            p = self.parent()
            self.move(p.width() - 76, p.height() - 76)


def _make_gradient_brush(color_hex: str) -> pg.LinearGradientBrush:
    """Create a vertical gradient fill from color at top to transparent at bottom."""
    color = QColor(color_hex)
    grad = QLinearGradient(0, 0, 0, 1)
    grad.setCoordinateMode(QLinearGradient.CoordinateMode.ObjectMode)
    c_top = QColor(color)
    c_top.setAlpha(80)
    c_bot = QColor(color)
    c_bot.setAlpha(0)
    grad.setColorAt(0, c_top)
    grad.setColorAt(1, c_bot)
    return QBrush(grad)


class StatCard(QFrame):
    def __init__(self, title: str, unit: str = "", color: str = ACCENT, parent=None):
        super().__init__(parent)
        self.setProperty("class", "card")
        self.setMinimumWidth(160)
        self.setMinimumHeight(110)
        self._color = color

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(4)

        self._title_label = QLabel(title)
        self._title_label.setStyleSheet(
            f"color: {TEXT_SUBTLE}; font-size: 11px; font-weight: bold;"
            " text-transform: uppercase; letter-spacing: 1px;"
        )
        layout.addWidget(self._title_label)

        row = QHBoxLayout()
        self._value_label = QLabel("--")
        self._value_label.setStyleSheet(f"font-size: 28px; font-weight: bold; color: {TEXT};")
        row.addWidget(self._value_label)

        self._unit_label = QLabel(unit)
        self._unit_label.setStyleSheet(f"color: {TEXT_SUBTLE}; font-size: 12px; padding-top: 10px;")
        row.addWidget(self._unit_label)
        row.addStretch()
        layout.addLayout(row)

        # Mini sparkline with gradient fill
        self._sparkline = pg.PlotWidget()
        self._sparkline.setFixedHeight(36)
        self._sparkline.setMouseEnabled(x=False, y=False)
        self._sparkline.hideAxis("bottom")
        self._sparkline.hideAxis("left")
        self._sparkline.setMenuEnabled(False)
        self._sparkline.getViewBox().setDefaultPadding(0)
        self._spark_fill = self._sparkline.plot(
            pen=pg.mkPen(None),
            fillLevel=0,
            fillBrush=_make_gradient_brush(color),
        )
        self._spark_curve = self._sparkline.plot(pen=pg.mkPen(color, width=2))
        self._data = deque(maxlen=60)
        layout.addWidget(self._sparkline)

    def set_value(self, value: float, fmt: str = "{:.1f}"):
        self._value_label.setText(fmt.format(value))
        self._data.append(value)
        data_list = list(self._data)
        self._spark_curve.setData(data_list)
        self._spark_fill.setData(data_list)

    def set_na(self):
        self._value_label.setText("N/A")
        self._value_label.setStyleSheet(f"font-size: 28px; font-weight: bold; color: {TEXT_SUBTLE};")


class SearchBar(QLineEdit):
    def __init__(self, placeholder: str = "Search...", parent=None):
        super().__init__(parent)
        self.setPlaceholderText(placeholder)
        self.setClearButtonEnabled(True)
        self.setMinimumHeight(36)


class ChatInput(QFrame):
    send_requested = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("class", "card")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 8, 8)
        layout.setSpacing(8)

        self._text_edit = QTextEdit()
        self._text_edit.setPlaceholderText("Type a message... (Enter to send, Shift+Enter for newline)")
        self._text_edit.setMaximumHeight(120)
        self._text_edit.setMinimumHeight(40)
        self._text_edit.setAcceptRichText(False)
        self._text_edit.installEventFilter(self)
        layout.addWidget(self._text_edit)

        self._send_btn = QPushButton()
        icon = QIcon.fromTheme("document-send")
        if not icon.isNull():
            self._send_btn.setIcon(icon)
        else:
            self._send_btn.setText("Send")
        self._send_btn.setFixedSize(40, 40)
        self._send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._send_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {ACCENT};
                border-radius: 20px;
                padding: 0;
            }}
            QPushButton:hover {{ background-color: {ACCENT_HOVER}; }}
        """)
        self._send_btn.clicked.connect(self._on_send)
        layout.addWidget(self._send_btn)

    def eventFilter(self, obj, event):
        if obj == self._text_edit and event.type() == event.Type.KeyPress:
            if event.key() == Qt.Key.Key_Return and not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                self._on_send()
                return True
        return super().eventFilter(obj, event)

    def _on_send(self):
        text = self._text_edit.toPlainText().strip()
        if text:
            self.send_requested.emit(text)
            self._text_edit.clear()

    def set_enabled(self, enabled: bool):
        self._text_edit.setEnabled(enabled)
        self._send_btn.setEnabled(enabled)

    def set_focus(self):
        self._text_edit.setFocus()


class ChatBubble(QFrame):
    def __init__(self, message: ChatMessage, parent=None):
        super().__init__(parent)
        is_user = message.role == "user"
        self._is_user = is_user
        self._content_text = message.content  # mutable reference for copy
        self.setProperty("class", "card")

        if is_user:
            self.setStyleSheet(f"""
                QFrame {{
                    background-color: {ACCENT};
                    border: none;
                    border-radius: 12px;
                    margin-left: 60px;
                    margin-right: 4px;
                }}
            """)
        else:
            self.setStyleSheet(f"""
                QFrame {{
                    background-color: {SURFACE};
                    border: 1px solid {BORDER};
                    border-radius: 12px;
                    margin-right: 60px;
                    margin-left: 4px;
                }}
            """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 8)
        layout.setSpacing(4)

        role_label = QLabel("You" if is_user else "Assistant")
        role_label.setStyleSheet(f"font-size: 11px; font-weight: bold; color: {'white' if is_user else ACCENT};")
        layout.addWidget(role_label)

        self._browser = QTextBrowser()
        self._browser.setOpenExternalLinks(True)
        self._browser.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._browser.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._browser.setFrameShape(QFrame.Shape.NoFrame)
        self._browser.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        if is_user:
            self._browser.setStyleSheet("color: white; background: transparent; font-size: 13px;")
        else:
            self._browser.setStyleSheet(f"color: {TEXT}; background: transparent; font-size: 13px;")
        self.set_content(message.content)
        layout.addWidget(self._browser)

        bottom = QHBoxLayout()
        ts = QLabel(self._format_time(message.timestamp))
        ts.setStyleSheet(f"font-size: 10px; color: {'rgba(255,255,255,0.6)' if is_user else TEXT_SUBTLE};")
        bottom.addWidget(ts)
        bottom.addStretch()

        copy_btn = QPushButton("Copy")
        copy_btn.setProperty("class", "flat")
        copy_btn.setFixedHeight(24)
        copy_btn.setStyleSheet(f"font-size: 10px; padding: 2px 8px; color: {'white' if is_user else TEXT_SUBTLE};")
        copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        copy_btn.clicked.connect(self._copy_content)
        bottom.addWidget(copy_btn)
        layout.addLayout(bottom)

    def _copy_content(self):
        QApplication.clipboard().setText(self._content_text)

    def set_content(self, text: str):
        self._content_text = text  # keep copy target in sync
        self._browser.setMarkdown(text)
        self._recalc_height()

    def _recalc_height(self):
        doc = self._browser.document()
        vw = self._browser.viewport().width()
        w = vw if vw > 50 else self._browser.width() - 8
        if w < 50:
            w = 400  # safe fallback before first layout
        doc.setTextWidth(w)
        h = int(doc.size().height()) + 10
        self._browser.setMinimumHeight(max(h, 24))
        self._browser.setMaximumHeight(max(h, 24))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, '_browser'):
            self._recalc_height()

    def _format_time(self, ts: str) -> str:
        try:
            dt = datetime.fromisoformat(ts)
            return dt.strftime("%H:%M")
        except Exception:
            return ""


class PullProgressWidget(QFrame):
    cancel_requested = pyqtSignal()

    def __init__(self, model_name: str, parent=None):
        super().__init__(parent)
        self.setProperty("class", "card")
        self._model_name = model_name

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)

        top = QHBoxLayout()
        self._label = QLabel(f"Pulling {model_name}...")
        self._label.setStyleSheet("font-weight: bold;")
        top.addWidget(self._label)
        top.addStretch()

        self._speed_label = QLabel("")
        self._speed_label.setStyleSheet(f"color: {TEXT_SUBTLE}; font-size: 11px;")
        top.addWidget(self._speed_label)

        cancel_btn = QPushButton("Cancel")
        cancel_btn.setProperty("class", "danger")
        cancel_btn.setFixedHeight(28)
        cancel_btn.clicked.connect(self.cancel_requested.emit)
        top.addWidget(cancel_btn)
        layout.addLayout(top)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        layout.addWidget(self._progress)

        self._status_label = QLabel("")
        self._status_label.setStyleSheet(f"color: {TEXT_SUBTLE}; font-size: 11px;")
        layout.addWidget(self._status_label)

        self._last_completed = 0
        self._last_time = time.time()

    def update_progress(self, status: str, completed: int, total: int):
        self._status_label.setText(status)
        if total > 0:
            pct = int(completed / total * 100)
            self._progress.setValue(pct)

            now = time.time()
            dt = now - self._last_time
            if dt > 0.5:
                speed = (completed - self._last_completed) / dt
                self._last_completed = completed
                self._last_time = now
                if speed > 0:
                    if speed > 1024 * 1024 * 1024:
                        self._speed_label.setText(f"{speed / (1024**3):.1f} GB/s")
                    elif speed > 1024 * 1024:
                        self._speed_label.setText(f"{speed / (1024**2):.1f} MB/s")
                    elif speed > 1024:
                        self._speed_label.setText(f"{speed / 1024:.1f} KB/s")
        else:
            self._progress.setRange(0, 0)  # Indeterminate

    def set_finished(self, success: bool, message: str):
        self._status_label.setText(message)
        self._progress.setRange(0, 100)
        self._progress.setValue(100 if success else 0)


class ModelCardWidget(QFrame):
    pull_requested = pyqtSignal(str)

    def __init__(self, model_data: dict, parent=None):
        super().__init__(parent)
        self.setProperty("class", "card")
        self.setFixedHeight(140)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(6)

        name = QLabel(model_data["name"])
        name.setStyleSheet(f"font-size: 15px; font-weight: bold; color: {TEXT};")
        layout.addWidget(name)

        desc = QLabel(model_data["description"])
        desc.setStyleSheet(f"color: {TEXT_SUBTLE}; font-size: 12px;")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        layout.addStretch()

        bottom = QHBoxLayout()
        sizes = ", ".join(model_data.get("sizes", []))
        sizes_label = QLabel(f"Sizes: {sizes}")
        sizes_label.setStyleSheet(f"color: {TEXT_SUBTLE}; font-size: 11px;")
        bottom.addWidget(sizes_label)
        bottom.addStretch()

        pull_btn = QPushButton("Pull")
        pull_btn.setFixedHeight(28)
        pull_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        icon = QIcon.fromTheme("cloud-download")
        if not icon.isNull():
            pull_btn.setIcon(icon)
        bottom.addWidget(pull_btn)
        layout.addLayout(bottom)

        if len(model_data.get("sizes", [])) > 1:
            menu = QMenu(self)
            for s in model_data["sizes"]:
                tag = f"{model_data['name']}:{s}"
                action = menu.addAction(s)
                action.triggered.connect(lambda checked, t=tag: self.pull_requested.emit(t))
            pull_btn.setMenu(menu)
        else:
            tag = model_data["name"]
            if model_data.get("sizes"):
                tag = f"{model_data['name']}:{model_data['sizes'][0]}"
            pull_btn.clicked.connect(lambda: self.pull_requested.emit(tag))


class EmptyState(QWidget):
    """Placeholder shown when a list/table has no content."""
    def __init__(self, icon_name: str, message: str, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        icon_label = QLabel()
        icon = QIcon.fromTheme(icon_name)
        if not icon.isNull():
            icon_label.setPixmap(icon.pixmap(48, 48))
        icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(icon_label)

        text = QLabel(message)
        text.setStyleSheet(f"color: {TEXT_SUBTLE}; font-size: 14px;")
        text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        text.setWordWrap(True)
        layout.addWidget(text)


# === Page Widgets ===
def _make_plot(title: str, y_range: tuple = None, color: str = ACCENT) -> pg.PlotWidget:
    """Create a styled pyqtgraph plot with optional y-axis range and gradient fill."""
    plot = pg.PlotWidget(title=title)
    plot.setMouseEnabled(x=False, y=False)
    plot.setMenuEnabled(False)
    plot.showGrid(x=False, y=True, alpha=0.1)
    plot.setMinimumHeight(130)
    plot.getPlotItem().getAxis("left").setWidth(45)
    plot.getPlotItem().getAxis("left").setStyle(tickFont=QFont("Noto Sans", 9))
    plot.getPlotItem().getAxis("bottom").setStyle(showValues=False)
    plot.getPlotItem().titleLabel.item.setFont(QFont("Noto Sans", 10, QFont.Weight.Bold))
    if y_range:
        plot.setYRange(y_range[0], y_range[1], padding=0.05)
    return plot


def _add_plot_curve(plot: pg.PlotWidget, color: str, fill: bool = True):
    """Add a line + gradient fill to a plot. Returns (curve, fill_item)."""
    fill_item = None
    if fill:
        fill_item = plot.plot(
            pen=pg.mkPen(None),
            fillLevel=0,
            fillBrush=_make_gradient_brush(color),
        )
    curve = plot.plot(pen=pg.mkPen(color, width=2.5))
    return curve, fill_item


class DashboardPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        header = QLabel("Dashboard")
        header.setStyleSheet(f"font-size: 22px; font-weight: bold; color: {TEXT};")
        layout.addWidget(header)

        # Stat cards row — color-coded
        cards_layout = QHBoxLayout()
        cards_layout.setSpacing(12)

        self.cpu_card = StatCard("CPU", "%", color=ACCENT)
        self.ram_card = StatCard("RAM", "GB", color=GREEN)
        self.gpu_card = StatCard("GPU", "%", color=YELLOW)
        self.vram_card = StatCard("VRAM", "GB", color=RED)
        self._gpu_label_set = False

        cards_layout.addWidget(self.cpu_card)
        cards_layout.addWidget(self.ram_card)
        cards_layout.addWidget(self.gpu_card)
        cards_layout.addWidget(self.vram_card)
        layout.addLayout(cards_layout)

        if not HAS_GPU:
            self.gpu_card.set_na()
            self.vram_card.set_na()

        # Time-series plots with gradient fills and fixed y-ranges
        plots_layout = QGridLayout()
        plots_layout.setSpacing(12)

        self._cpu_history = deque(maxlen=120)
        self._ram_history = deque(maxlen=120)
        self._gpu_history = deque(maxlen=120)
        self._vram_history = deque(maxlen=120)

        self.cpu_plot = _make_plot("CPU %", y_range=(0, 100), color=ACCENT)
        self.cpu_curve, self.cpu_fill = _add_plot_curve(self.cpu_plot, ACCENT)
        plots_layout.addWidget(self.cpu_plot, 0, 0)

        self.ram_plot = _make_plot("RAM (GB)", color=GREEN)
        self.ram_curve, self.ram_fill = _add_plot_curve(self.ram_plot, GREEN)
        plots_layout.addWidget(self.ram_plot, 0, 1)

        self.gpu_plot = _make_plot("GPU %", y_range=(0, 100), color=YELLOW)
        self.gpu_curve, self.gpu_fill = _add_plot_curve(self.gpu_plot, YELLOW)
        plots_layout.addWidget(self.gpu_plot, 1, 0)

        self.vram_plot = _make_plot("VRAM (GB)", color=RED)
        self.vram_curve, self.vram_fill = _add_plot_curve(self.vram_plot, RED)
        plots_layout.addWidget(self.vram_plot, 1, 1)

        layout.addLayout(plots_layout, stretch=1)

        # Loaded models table
        loaded_label = QLabel("Loaded Models")
        loaded_label.setStyleSheet(f"font-size: 14px; font-weight: bold; color: {TEXT};")
        layout.addWidget(loaded_label)

        self.loaded_table = QTableWidget(0, 4)
        self.loaded_table.setHorizontalHeaderLabels(["Model", "Size", "VRAM", "Expires"])
        self.loaded_table.horizontalHeader().setStretchLastSection(True)
        self.loaded_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.loaded_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.loaded_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.loaded_table.setMaximumHeight(160)
        layout.addWidget(self.loaded_table)

        # FAB
        self._fab = FloatingActionButton("list-add", self)
        self._fab.clicked.connect(self._on_fab)

    def update_stats(self, stats: SystemStats):
        self.cpu_card.set_value(stats.cpu_percent)
        self.ram_card.set_value(stats.ram_used)

        self._cpu_history.append(stats.cpu_percent)
        self._ram_history.append(stats.ram_used)
        cpu_list = list(self._cpu_history)
        ram_list = list(self._ram_history)
        self.cpu_curve.setData(cpu_list)
        self.cpu_fill.setData(cpu_list)
        self.ram_curve.setData(ram_list)
        self.ram_fill.setData(ram_list)

        if stats.gpu_util is not None:
            # Update VRAM card title to match actual memory type (GTT/VRAM)
            if not self._gpu_label_set:
                self.vram_card._title_label.setText(stats.gpu_mem_label)
                self.vram_plot.setTitle(f"{stats.gpu_mem_label} (GB)")
                self._gpu_label_set = True
            self.gpu_card.set_value(stats.gpu_util)
            self._gpu_history.append(stats.gpu_util)
            gpu_list = list(self._gpu_history)
            self.gpu_curve.setData(gpu_list)
            self.gpu_fill.setData(gpu_list)
        if stats.gpu_vram_used is not None:
            self.vram_card.set_value(stats.gpu_vram_used)
            self._vram_history.append(stats.gpu_vram_used)
            vram_list = list(self._vram_history)
            self.vram_curve.setData(vram_list)
            self.vram_fill.setData(vram_list)

    def update_loaded_models(self, loaded: list):
        self.loaded_table.setRowCount(len(loaded))
        for i, m in enumerate(loaded):
            self.loaded_table.setItem(i, 0, QTableWidgetItem(m.name))
            self.loaded_table.setItem(i, 1, QTableWidgetItem(_fmt_size(m.size)))
            self.loaded_table.setItem(i, 2, QTableWidgetItem(_fmt_size(m.vram)))
            self.loaded_table.setItem(i, 3, QTableWidgetItem(m.expires[:19] if m.expires else ""))

    def _on_fab(self):
        menu = QMenu(self)
        menu.addAction("New Chat", lambda: self.window()._switch_to_chat_new())
        menu.addAction("Pull Model", lambda: self.window()._switch_to_models())
        menu.exec(self._fab.mapToGlobal(QPoint(0, -menu.sizeHint().height())))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fab.reposition()


class ModelsPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        header = QLabel("Models")
        header.setStyleSheet(f"font-size: 22px; font-weight: bold; color: {TEXT};")
        layout.addWidget(header)

        # Pull progress area
        self._pull_area = QVBoxLayout()
        self._pull_area.setSpacing(8)
        layout.addLayout(self._pull_area)
        self._pull_widgets: dict[str, PullProgressWidget] = {}
        self._pull_workers: dict[str, ModelPullWorker] = {}

        # Keep references to one-shot workers so they aren't GC'd mid-flight
        self._active_workers: list[QThread] = []

        # Splitter: installed table | discovery
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: installed models
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)

        left_header = QHBoxLayout()
        left_label = QLabel("Installed")
        left_label.setStyleSheet("font-size: 14px; font-weight: bold;")
        left_header.addWidget(left_label)
        left_header.addStretch()
        self._search_installed = SearchBar("Filter installed...")
        self._search_installed.setMaximumWidth(200)
        self._search_installed.textChanged.connect(self._filter_installed)
        left_header.addWidget(self._search_installed)
        left_layout.addLayout(left_header)

        self.installed_table = QTableWidget(0, 5)
        self.installed_table.setHorizontalHeaderLabels(["Name", "Size", "Quant", "Family", "Status"])
        self.installed_table.horizontalHeader().setStretchLastSection(True)
        self.installed_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.installed_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.installed_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.installed_table.setSortingEnabled(True)
        self.installed_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.installed_table.customContextMenuRequested.connect(self._on_context_menu)
        left_layout.addWidget(self.installed_table)
        splitter.addWidget(left)

        # Right: discovery
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        right_header = QHBoxLayout()
        right_label = QLabel("Discover Models")
        right_label.setStyleSheet("font-size: 14px; font-weight: bold;")
        right_header.addWidget(right_label)
        right_header.addStretch()

        self._search_discover = SearchBar("Search models...")
        self._search_discover.setMaximumWidth(200)
        self._search_discover.textChanged.connect(self._filter_discover)
        right_header.addWidget(self._search_discover)

        self._manual_pull = QLineEdit()
        self._manual_pull.setPlaceholderText("model:tag")
        self._manual_pull.setMaximumWidth(150)
        self._manual_pull.returnPressed.connect(self._on_manual_pull)
        right_header.addWidget(self._manual_pull)
        pull_btn = QPushButton("Pull")
        pull_btn.setFixedHeight(32)
        pull_btn.clicked.connect(self._on_manual_pull)
        right_header.addWidget(pull_btn)

        right_layout.addLayout(right_header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        self._discover_container = QWidget()
        self._discover_layout = QGridLayout(self._discover_container)
        self._discover_layout.setSpacing(10)
        scroll.setWidget(self._discover_container)
        right_layout.addWidget(scroll)

        splitter.addWidget(right)
        splitter.setSizes([500, 400])
        layout.addWidget(splitter, stretch=1)

        self._all_models: list[ModelInfo] = []
        self._model_cards: list[ModelCardWidget] = []
        self._populate_discover()

    def _populate_discover(self, filter_text: str = ""):
        while self._discover_layout.count():
            item = self._discover_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._model_cards.clear()

        col = 0
        row = 0
        for m in POPULAR_MODELS:
            if filter_text and filter_text.lower() not in m["name"].lower() and filter_text.lower() not in m["description"].lower():
                continue
            card = ModelCardWidget(m)
            card.pull_requested.connect(self._start_pull)
            self._discover_layout.addWidget(card, row, col)
            self._model_cards.append(card)
            col += 1
            if col >= 2:
                col = 0
                row += 1
        self._discover_layout.setRowStretch(row + 1, 1)

    def _filter_discover(self, text: str):
        self._populate_discover(text)

    def _filter_installed(self, text: str):
        for row in range(self.installed_table.rowCount()):
            item = self.installed_table.item(row, 0)
            if item:
                match = text.lower() in item.text().lower()
                self.installed_table.setRowHidden(row, not match)

    def update_models(self, models: list):
        self._all_models = models
        self.installed_table.setSortingEnabled(False)
        self.installed_table.setRowCount(len(models))
        for i, m in enumerate(models):
            self.installed_table.setItem(i, 0, QTableWidgetItem(m.name))
            self.installed_table.setItem(i, 1, QTableWidgetItem(_fmt_size(m.size)))
            self.installed_table.setItem(i, 2, QTableWidgetItem(m.quant))
            self.installed_table.setItem(i, 3, QTableWidgetItem(m.family))
            status = "Loaded" if m.loaded else "Ready"
            item = QTableWidgetItem(status)
            if m.loaded:
                item.setForeground(QColor(GREEN))
            self.installed_table.setItem(i, 4, item)
        self.installed_table.setSortingEnabled(True)

    def _on_context_menu(self, pos):
        row = self.installed_table.rowAt(pos.y())
        if row < 0:
            return
        name_item = self.installed_table.item(row, 0)
        if not name_item:
            return
        model_name = name_item.text()
        model = next((m for m in self._all_models if m.name == model_name), None)

        menu = QMenu(self)
        if model and model.loaded:
            menu.addAction(QIcon.fromTheme("media-playback-stop"), "Unload", lambda: self._model_action(model_name, "unload"))
        else:
            menu.addAction(QIcon.fromTheme("media-playback-start"), "Load", lambda: self._model_action(model_name, "load"))
        menu.addAction(QIcon.fromTheme("dialog-information"), "Details", lambda: self._show_details(model_name))
        menu.addSeparator()
        menu.addAction(QIcon.fromTheme("edit-delete"), "Delete", lambda: self._confirm_delete(model_name))
        menu.exec(self.installed_table.viewport().mapToGlobal(pos))

    def _track_worker(self, worker: QThread):
        """Store a reference and auto-cleanup when finished."""
        self._active_workers.append(worker)
        worker.finished.connect(lambda: self._cleanup_worker(worker))

    def _cleanup_worker(self, worker: QThread):
        try:
            self._active_workers.remove(worker)
        except ValueError:
            pass
        worker.deleteLater()

    def _model_action(self, name: str, action: str):
        worker = ModelActionWorker(name, action, self._get_host())
        worker.finished.connect(lambda ok, msg: self._on_action_done(ok, msg))
        self._track_worker(worker)
        worker.start()

    def _on_action_done(self, success: bool, message: str):
        if not success:
            QMessageBox.warning(self, "Error", message)

    def _show_details(self, name: str):
        worker = ModelShowWorker(name, self._get_host())
        worker.info_ready.connect(lambda info: self._display_details(name, info))
        worker.error.connect(lambda e: QMessageBox.warning(self, "Error", e))
        self._track_worker(worker)
        worker.start()

    def _display_details(self, name: str, info: dict):
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Model Details: {name}")
        dlg.setMinimumSize(500, 400)
        layout = QVBoxLayout(dlg)
        text = QTextBrowser()
        text.setStyleSheet(f"background-color: {BASE}; color: {TEXT}; font-family: monospace; padding: 12px;")

        lines = []
        for key, val in info.items():
            if key in ("modelfile", "model_info"):
                continue
            if val is None:
                continue
            if isinstance(val, dict):
                lines.append(f"**{key}:**")
                for k2, v2 in val.items():
                    lines.append(f"  {k2}: {v2}")
            else:
                s = str(val)
                if len(s) > 500:
                    s = s[:500] + "..."
                lines.append(f"**{key}:** {s}")
        text.setMarkdown("\n\n".join(lines))
        layout.addWidget(text)

        btn_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btn_box.rejected.connect(dlg.close)
        layout.addWidget(btn_box)
        dlg.exec()

    def _confirm_delete(self, name: str):
        reply = QMessageBox.question(
            self, "Confirm Delete",
            f"Are you sure you want to delete {name}?\n\nThis cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            worker = ModelDeleteWorker(name, self._get_host())
            worker.finished.connect(lambda ok, msg: (
                None if ok else QMessageBox.warning(self, "Error", msg)
            ))
            self._track_worker(worker)
            worker.start()

    def _start_pull(self, model_tag: str):
        if model_tag in self._pull_workers:
            return
        widget = PullProgressWidget(model_tag)
        worker = ModelPullWorker(model_tag, self._get_host())
        widget.cancel_requested.connect(worker.cancel)
        worker.progress.connect(widget.update_progress)
        worker.finished.connect(lambda ok, msg: self._on_pull_done(model_tag, ok, msg))

        self._pull_widgets[model_tag] = widget
        self._pull_workers[model_tag] = worker
        self._pull_area.addWidget(widget)
        worker.start()

    def _on_manual_pull(self):
        tag = self._manual_pull.text().strip()
        if tag:
            self._start_pull(tag)
            self._manual_pull.clear()

    def _on_pull_done(self, tag: str, success: bool, message: str):
        widget = self._pull_widgets.pop(tag, None)
        worker = self._pull_workers.pop(tag, None)
        if widget:
            widget.set_finished(success, message)
            QTimer.singleShot(3000, widget.deleteLater)
        if worker:
            worker.deleteLater()

    def _get_host(self) -> str:
        win = self.window()
        if hasattr(win, "_ollama_host"):
            return win._ollama_host
        return "http://localhost:11434"


class ChatPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Left: chat history sidebar
        left = QFrame()
        left.setFixedWidth(240)
        left.setStyleSheet(f"background-color: {SURFACE}; border-right: 1px solid {BORDER};")
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(8, 12, 8, 8)
        left_layout.setSpacing(8)

        sidebar_header = QHBoxLayout()
        sidebar_label = QLabel("Chats")
        sidebar_label.setStyleSheet("font-size: 14px; font-weight: bold;")
        sidebar_header.addWidget(sidebar_label)
        sidebar_header.addStretch()

        new_btn = QPushButton()
        icon = QIcon.fromTheme("document-new")
        if not icon.isNull():
            new_btn.setIcon(icon)
        else:
            new_btn.setText("+")
        new_btn.setFixedSize(32, 32)
        new_btn.setStyleSheet("border-radius: 16px; padding: 0;")
        new_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        new_btn.clicked.connect(self._new_chat)
        sidebar_header.addWidget(new_btn)
        left_layout.addLayout(sidebar_header)

        self._chat_list = QListWidget()
        self._chat_list.currentRowChanged.connect(self._on_chat_selected)
        self._chat_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._chat_list.customContextMenuRequested.connect(self._on_chat_context)
        left_layout.addWidget(self._chat_list)
        layout.addWidget(left)

        # Right: chat area
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(20, 12, 20, 12)
        right_layout.setSpacing(8)

        # Top bar: model selector + stats
        top_bar = QHBoxLayout()
        model_label = QLabel("Model:")
        model_label.setStyleSheet(f"color: {TEXT_SUBTLE};")
        top_bar.addWidget(model_label)

        self._model_combo = QComboBox()
        self._model_combo.setMinimumWidth(200)
        self._model_combo.currentTextChanged.connect(self._on_model_changed)
        top_bar.addWidget(self._model_combo)
        top_bar.addStretch()

        self._stats_label = QLabel("")
        self._stats_label.setStyleSheet(f"color: {TEXT_SUBTLE}; font-size: 11px;")
        top_bar.addWidget(self._stats_label)

        export_btn = QPushButton("Export")
        export_btn.setProperty("class", "flat")
        export_btn.setFixedHeight(28)
        export_btn.clicked.connect(self._export_chat)
        top_bar.addWidget(export_btn)
        right_layout.addLayout(top_bar)

        # Chat messages scroll area
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        self._messages_container = QWidget()
        self._messages_layout = QVBoxLayout(self._messages_container)
        self._messages_layout.setContentsMargins(0, 0, 0, 0)
        self._messages_layout.setSpacing(8)
        self._messages_layout.addStretch()
        self._scroll.setWidget(self._messages_container)
        right_layout.addWidget(self._scroll, stretch=1)

        # Empty state overlay
        self._empty_state = EmptyState("dialog-messages", "Select a chat or start a new one")
        right_layout.addWidget(self._empty_state)

        # Chat input
        self._chat_input = ChatInput()
        self._chat_input.send_requested.connect(self._on_send)
        right_layout.addWidget(self._chat_input)

        layout.addWidget(right, stretch=1)

        # State
        self._sessions: list[ChatSession] = []
        self._current_session: Optional[ChatSession] = None
        self._chat_worker: Optional[ChatWorker] = None
        self._streaming_bubble: Optional[ChatBubble] = None
        self._accumulated_response = ""

        self._load_sessions()
        self._update_empty_state()

    def _update_empty_state(self):
        has_session = self._current_session is not None and len(self._current_session.messages) > 0
        self._empty_state.setVisible(not has_session and self._messages_layout.count() <= 1)
        self._scroll.setVisible(has_session or self._messages_layout.count() > 1)

    def _load_sessions(self):
        self._sessions.clear()
        self._chat_list.clear()
        for path in sorted(CHATS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                session = ChatSession.load(path)
                self._sessions.append(session)
                self._chat_list.addItem(session.title)
            except Exception:
                pass

    def _new_chat(self):
        session = ChatSession()
        model = self._model_combo.currentText()
        if model:
            session.model = model
        self._sessions.insert(0, session)
        self._chat_list.insertItem(0, session.title)
        self._chat_list.setCurrentRow(0)

    def _on_chat_selected(self, row: int):
        if 0 <= row < len(self._sessions):
            self._current_session = self._sessions[row]
            if self._current_session.model and self._model_combo.findText(self._current_session.model) >= 0:
                self._model_combo.blockSignals(True)
                self._model_combo.setCurrentText(self._current_session.model)
                self._model_combo.blockSignals(False)
            self._render_messages()
            self._update_empty_state()

    def _on_chat_context(self, pos):
        row = self._chat_list.currentRow()
        if row < 0 or row >= len(self._sessions):
            return
        menu = QMenu(self)
        menu.addAction("Rename", lambda: self._rename_chat(row))
        menu.addAction(QIcon.fromTheme("edit-delete"), "Delete", lambda: self._delete_chat(row))
        menu.exec(self._chat_list.mapToGlobal(pos))

    def _rename_chat(self, row: int):
        session = self._sessions[row]
        item = self._chat_list.item(row)
        if item:
            name, ok = QInputDialog.getText(self, "Rename Chat", "Title:", text=session.title)
            if ok and name.strip():
                session.title = name.strip()
                item.setText(session.title)
                session.save()

    def _delete_chat(self, row: int):
        session = self._sessions[row]
        reply = QMessageBox.question(
            self, "Delete Chat",
            f'Delete "{session.title}"?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            path = CHATS_DIR / f"{session.id}.json"
            if path.exists():
                path.unlink()
            self._sessions.pop(row)
            self._chat_list.takeItem(row)
            if self._current_session == session:
                self._current_session = None
                self._clear_messages()
                self._update_empty_state()

    def _on_model_changed(self, model: str):
        if self._current_session:
            self._current_session.model = model

    def _render_messages(self):
        self._clear_messages()
        if not self._current_session:
            return
        for msg in self._current_session.messages:
            bubble = ChatBubble(msg)
            self._messages_layout.insertWidget(self._messages_layout.count() - 1, bubble)
        QTimer.singleShot(50, self._scroll_to_bottom)

    def _clear_messages(self):
        while self._messages_layout.count() > 1:
            item = self._messages_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _scroll_to_bottom(self):
        sb = self._scroll.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _on_send(self, text: str):
        if not self._current_session:
            self._new_chat()

        if not self._model_combo.currentText():
            QMessageBox.warning(self, "No Model", "Please select a model first.")
            return

        self._current_session.model = self._model_combo.currentText()
        self._empty_state.setVisible(False)
        self._scroll.setVisible(True)

        # Add user message
        user_msg = ChatMessage(role="user", content=text)
        self._current_session.messages.append(user_msg)
        bubble = ChatBubble(user_msg)
        self._messages_layout.insertWidget(self._messages_layout.count() - 1, bubble)

        # Auto-title from first message
        if len(self._current_session.messages) == 1:
            title = text[:50] + ("..." if len(text) > 50 else "")
            self._current_session.title = title
            row = self._sessions.index(self._current_session)
            item = self._chat_list.item(row)
            if item:
                item.setText(title)

        # Create assistant placeholder
        assistant_msg = ChatMessage(role="assistant", content="")
        self._streaming_bubble = ChatBubble(assistant_msg)
        self._messages_layout.insertWidget(self._messages_layout.count() - 1, self._streaming_bubble)
        self._accumulated_response = ""

        self._chat_input.set_enabled(False)

        messages = [{"role": m.role, "content": m.content} for m in self._current_session.messages]

        host = "http://localhost:11434"
        win = self.window()
        if hasattr(win, "_ollama_host"):
            host = win._ollama_host

        self._chat_worker = ChatWorker(self._current_session.model, messages, host)
        self._chat_worker.token_received.connect(self._on_token)
        self._chat_worker.response_complete.connect(self._on_response_complete)
        self._chat_worker.stats_received.connect(self._on_chat_stats)
        self._chat_worker.error.connect(self._on_chat_error)
        self._chat_worker.start()

        self._scroll_to_bottom()

    def _on_token(self, token: str):
        self._accumulated_response += token
        if self._streaming_bubble:
            self._streaming_bubble.set_content(self._accumulated_response)
        self._scroll_to_bottom()

    def _on_response_complete(self, full_response: str):
        assistant_msg = ChatMessage(role="assistant", content=full_response)
        self._current_session.messages.append(assistant_msg)
        self._current_session.save()

        self._chat_input.set_enabled(True)
        self._chat_input.set_focus()
        self._chat_worker = None
        self._streaming_bubble = None

    def _on_chat_stats(self, stats: dict):
        eval_count = stats.get("eval_count", 0)
        eval_dur = stats.get("eval_duration", 0)
        if eval_dur > 0:
            tps = eval_count / (eval_dur / 1e9)
            self._stats_label.setText(f"{tps:.1f} tokens/s | {eval_count} tokens")
        win = self.window()
        if hasattr(win, "_monitor_page"):
            win._monitor_page.record_chat_stats(stats, self._model_combo.currentText())

    def _on_chat_error(self, error: str):
        self._chat_input.set_enabled(True)
        if self._streaming_bubble:
            self._streaming_bubble.set_content(f"**Error:** {error}")
        self._chat_worker = None
        self._streaming_bubble = None

    def update_models(self, models: list):
        current = self._model_combo.currentText()
        self._model_combo.blockSignals(True)
        self._model_combo.clear()
        for m in models:
            self._model_combo.addItem(m.name)
        if current and self._model_combo.findText(current) >= 0:
            self._model_combo.setCurrentText(current)
        self._model_combo.blockSignals(False)

    def _export_chat(self):
        if not self._current_session or not self._current_session.messages:
            return
        md_lines = [f"# {self._current_session.title}\n"]
        for msg in self._current_session.messages:
            role = "**You:**" if msg.role == "user" else "**Assistant:**"
            md_lines.append(f"{role}\n\n{msg.content}\n\n---\n")
        text = "\n".join(md_lines)
        path, _ = QFileDialog.getSaveFileName(self, "Export Chat", f"{self._current_session.title}.md", "Markdown (*.md)")
        if path:
            with open(path, "w") as f:
                f.write(text)

    def start_new_chat(self):
        self._new_chat()
        self._chat_input.set_focus()


class MonitorPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        header_layout = QHBoxLayout()
        header = QLabel("System Monitor")
        header.setStyleSheet(f"font-size: 22px; font-weight: bold; color: {TEXT};")
        header_layout.addWidget(header)
        header_layout.addStretch()

        self._paused = False
        self._pause_btn = QPushButton("Pause")
        self._pause_btn.setProperty("class", "flat")
        self._pause_btn.setFixedHeight(32)
        icon = QIcon.fromTheme("media-playback-pause")
        if not icon.isNull():
            self._pause_btn.setIcon(icon)
        self._pause_btn.clicked.connect(self._toggle_pause)
        header_layout.addWidget(self._pause_btn)
        layout.addLayout(header_layout)

        tabs = QTabWidget()

        # Tab 1: Model Performance
        perf_tab = QWidget()
        perf_layout = QVBoxLayout(perf_tab)
        perf_layout.setSpacing(12)

        self._tps_history: dict[str, deque] = {}
        self.tps_plot = _make_plot("Tokens/Second", color=ACCENT)
        self.tps_plot.addLegend(offset=(10, 10))
        self._tps_curves: dict[str, object] = {}
        perf_layout.addWidget(self.tps_plot)

        self._perf_table = QTableWidget(0, 4)
        self._perf_table.setHorizontalHeaderLabels(["Model", "Last TPS", "Avg TPS", "Total Tokens"])
        self._perf_table.horizontalHeader().setStretchLastSection(True)
        self._perf_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self._perf_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        perf_layout.addWidget(self._perf_table)

        self._model_stats: dict[str, dict] = {}
        tabs.addTab(perf_tab, "Model Performance")

        # Tab 2: System Resources
        sys_tab = QWidget()
        sys_layout = QVBoxLayout(sys_tab)
        sys_layout.setSpacing(12)

        cpu_group = QGroupBox("CPU Cores")
        self._core_layout = QGridLayout(cpu_group)
        self._core_layout.setSpacing(6)
        self._core_bars: list[QProgressBar] = []
        sys_layout.addWidget(cpu_group)

        mem_row = QHBoxLayout()
        mem_group = QGroupBox("Memory")
        mem_inner = QVBoxLayout(mem_group)
        self._ram_bar = QProgressBar()
        self._ram_bar.setRange(0, 100)
        self._ram_bar.setTextVisible(True)
        mem_inner.addWidget(self._ram_bar)
        self._ram_label = QLabel("")
        self._ram_label.setStyleSheet(f"color: {TEXT_SUBTLE}; font-size: 12px;")
        mem_inner.addWidget(self._ram_label)
        mem_row.addWidget(mem_group)

        gpu_group = QGroupBox("GPU")
        gpu_inner = QVBoxLayout(gpu_group)
        self._gpu_bar = QProgressBar()
        self._gpu_bar.setRange(0, 100)
        self._gpu_bar.setTextVisible(True)
        gpu_inner.addWidget(self._gpu_bar)
        self._gpu_label = QLabel("No GPU detected" if not HAS_GPU else "")
        self._gpu_label.setStyleSheet(f"color: {TEXT_SUBTLE}; font-size: 12px;")
        gpu_inner.addWidget(self._gpu_label)
        self._vram_mem_title = QLabel("VRAM")
        gpu_inner.addWidget(self._vram_mem_title)
        self._vram_bar = QProgressBar()
        self._vram_bar.setRange(0, 100)
        self._vram_bar.setTextVisible(True)
        gpu_inner.addWidget(self._vram_bar)
        self._vram_label = QLabel("")
        self._vram_label.setStyleSheet(f"color: {TEXT_SUBTLE}; font-size: 12px;")
        gpu_inner.addWidget(self._vram_label)
        self._gpu_temp_label = QLabel("")
        self._gpu_temp_label.setStyleSheet(f"color: {TEXT_SUBTLE}; font-size: 12px;")
        gpu_inner.addWidget(self._gpu_temp_label)
        self._monitor_gpu_label_set = False
        mem_row.addWidget(gpu_group)

        sys_layout.addLayout(mem_row)

        self.sys_cpu_plot = _make_plot("CPU History", y_range=(0, 100), color=ACCENT)
        self._sys_cpu_history = deque(maxlen=120)
        self._sys_cpu_curve, self._sys_cpu_fill = _add_plot_curve(self.sys_cpu_plot, ACCENT)
        sys_layout.addWidget(self.sys_cpu_plot)

        tabs.addTab(sys_tab, "System Resources")
        layout.addWidget(tabs, stretch=1)

        self._cores_initialized = False

    def _toggle_pause(self):
        self._paused = not self._paused
        if self._paused:
            self._pause_btn.setText("Resume")
            icon = QIcon.fromTheme("media-playback-start")
        else:
            self._pause_btn.setText("Pause")
            icon = QIcon.fromTheme("media-playback-pause")
        if not icon.isNull():
            self._pause_btn.setIcon(icon)

    def update_stats(self, stats: SystemStats):
        if self._paused:
            return

        if not self._cores_initialized and stats.cpu_per_core:
            for i in range(len(stats.cpu_per_core)):
                bar = QProgressBar()
                bar.setRange(0, 100)
                bar.setTextVisible(True)
                bar.setFixedHeight(20)
                bar.setFormat(f"Core {i}: %p%")
                cols = 4
                self._core_layout.addWidget(bar, i // cols, i % cols)
                self._core_bars.append(bar)
            self._cores_initialized = True

        for i, pct in enumerate(stats.cpu_per_core):
            if i < len(self._core_bars):
                self._core_bars[i].setValue(int(pct))

        if stats.ram_total > 0:
            pct = int(stats.ram_used / stats.ram_total * 100)
            self._ram_bar.setValue(pct)
            self._ram_label.setText(f"{stats.ram_used:.1f} / {stats.ram_total:.1f} GB")

        if stats.gpu_util is not None:
            if not self._monitor_gpu_label_set:
                self._vram_mem_title.setText(stats.gpu_mem_label)
                self._monitor_gpu_label_set = True
            self._gpu_bar.setValue(int(stats.gpu_util))
            self._gpu_label.setText(stats.gpu_name or "")
            if stats.gpu_vram_total and stats.gpu_vram_total > 0:
                vram_pct = int(stats.gpu_vram_used / stats.gpu_vram_total * 100)
                self._vram_bar.setValue(vram_pct)
                self._vram_label.setText(f"{stats.gpu_vram_used:.1f} / {stats.gpu_vram_total:.1f} GB")
            # Temp + power info
            parts = []
            if stats.gpu_temp is not None:
                parts.append(f"{stats.gpu_temp:.0f}\u00b0C")
            if stats.gpu_power is not None:
                parts.append(f"{stats.gpu_power:.1f} W")
            self._gpu_temp_label.setText("  ".join(parts))

        self._sys_cpu_history.append(stats.cpu_percent)
        cpu_list = list(self._sys_cpu_history)
        self._sys_cpu_curve.setData(cpu_list)
        self._sys_cpu_fill.setData(cpu_list)

    def record_chat_stats(self, stats: dict, model: str):
        if not model:
            return
        eval_count = stats.get("eval_count", 0)
        eval_dur = stats.get("eval_duration", 0)
        if eval_dur <= 0:
            return
        tps = eval_count / (eval_dur / 1e9)

        if model not in self._model_stats:
            self._model_stats[model] = {"tps_list": [], "total_tokens": 0}
        self._model_stats[model]["tps_list"].append(tps)
        self._model_stats[model]["total_tokens"] += eval_count

        colors = [ACCENT, GREEN, YELLOW, RED, PINK, BLUE]
        if model not in self._tps_history:
            self._tps_history[model] = deque(maxlen=30)
            color = colors[len(self._tps_curves) % len(colors)]
            self._tps_curves[model] = self.tps_plot.plot(
                pen=pg.mkPen(color, width=2.5), name=model
            )
        self._tps_history[model].append(tps)
        self._tps_curves[model].setData(list(self._tps_history[model]))

        models = list(self._model_stats.keys())
        self._perf_table.setRowCount(len(models))
        for i, m in enumerate(models):
            ms = self._model_stats[m]
            self._perf_table.setItem(i, 0, QTableWidgetItem(m))
            self._perf_table.setItem(i, 1, QTableWidgetItem(f"{ms['tps_list'][-1]:.1f}"))
            avg = sum(ms['tps_list']) / len(ms['tps_list'])
            self._perf_table.setItem(i, 2, QTableWidgetItem(f"{avg:.1f}"))
            self._perf_table.setItem(i, 3, QTableWidgetItem(str(ms['total_tokens'])))


# === Settings Dialog ===
class SettingsDialog(QDialog):
    def __init__(self, settings: QSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumSize(500, 450)
        self._settings = settings

        layout = QVBoxLayout(self)

        tabs = QTabWidget()

        # General tab
        general = QWidget()
        g_layout = QFormLayout(general)
        g_layout.setSpacing(12)
        g_layout.setContentsMargins(16, 16, 16, 16)

        self._minimize_tray = QCheckBox("Minimize to system tray")
        self._minimize_tray.setChecked(settings.value("general/minimize_to_tray", True, bool))
        g_layout.addRow(self._minimize_tray)

        self._start_page = QComboBox()
        self._start_page.addItems(["Dashboard", "Models", "Chat", "Monitor"])
        self._start_page.setCurrentIndex(settings.value("general/start_page", 0, int))
        g_layout.addRow("Start page:", self._start_page)

        tabs.addTab(general, "General")

        # Ollama tab
        ollama_tab = QWidget()
        o_layout = QFormLayout(ollama_tab)
        o_layout.setSpacing(12)
        o_layout.setContentsMargins(16, 16, 16, 16)

        self._ollama_host = QLineEdit()
        self._ollama_host.setText(settings.value("ollama/host", "http://localhost:11434"))
        o_layout.addRow("Ollama Host:", self._ollama_host)

        self._auto_start = QCheckBox("Auto-start Ollama if not running")
        self._auto_start.setChecked(settings.value("ollama/auto_start", True, bool))
        o_layout.addRow(self._auto_start)

        tabs.addTab(ollama_tab, "Ollama")

        # Chat tab
        chat_tab = QWidget()
        c_layout = QFormLayout(chat_tab)
        c_layout.setSpacing(12)
        c_layout.setContentsMargins(16, 16, 16, 16)

        self._stream_chat = QCheckBox("Stream responses")
        self._stream_chat.setChecked(settings.value("chat/stream", True, bool))
        c_layout.addRow(self._stream_chat)

        tabs.addTab(chat_tab, "Chat")

        # Monitoring tab
        monitor_tab = QWidget()
        m_layout = QFormLayout(monitor_tab)
        m_layout.setSpacing(12)
        m_layout.setContentsMargins(16, 16, 16, 16)

        self._stats_interval = QSpinBox()
        self._stats_interval.setRange(500, 10000)
        self._stats_interval.setSuffix(" ms")
        self._stats_interval.setSingleStep(500)
        self._stats_interval.setValue(settings.value("monitor/stats_interval", 1000, int))
        m_layout.addRow("Stats polling interval:", self._stats_interval)

        self._model_interval = QSpinBox()
        self._model_interval.setRange(1000, 60000)
        self._model_interval.setSuffix(" ms")
        self._model_interval.setSingleStep(1000)
        self._model_interval.setValue(settings.value("monitor/model_interval", 5000, int))
        m_layout.addRow("Model list interval:", self._model_interval)

        tabs.addTab(monitor_tab, "Monitoring")

        # About tab
        about_tab = QWidget()
        a_layout = QVBoxLayout(about_tab)
        a_layout.setContentsMargins(16, 16, 16, 16)
        about_text = QLabel(
            f"<h2>{APP_NAME}</h2>"
            f"<p>Version {APP_VERSION}</p>"
            f"<p>A single pane of glass for local LLM management via Ollama.</p>"
            f"<p>Built with PyQt6, pyqtgraph, and the Ollama Python client.</p>"
        )
        about_text.setWordWrap(True)
        a_layout.addWidget(about_text)
        a_layout.addStretch()
        tabs.addTab(about_tab, "About")

        layout.addWidget(tabs)

        btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btn_box.accepted.connect(self._save_and_accept)
        btn_box.rejected.connect(self.reject)
        layout.addWidget(btn_box)

    def _save_and_accept(self):
        self._settings.setValue("general/minimize_to_tray", self._minimize_tray.isChecked())
        self._settings.setValue("general/start_page", self._start_page.currentIndex())
        self._settings.setValue("ollama/host", self._ollama_host.text())
        self._settings.setValue("ollama/auto_start", self._auto_start.isChecked())
        self._settings.setValue("chat/stream", self._stream_chat.isChecked())
        self._settings.setValue("monitor/stats_interval", self._stats_interval.value())
        self._settings.setValue("monitor/model_interval", self._model_interval.value())
        self.accept()


# === Ollama Start Dialog ===
class OllamaStartDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Ollama Not Running")
        self.setMinimumWidth(350)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        icon_label = QLabel()
        icon = QIcon.fromTheme("dialog-warning")
        if not icon.isNull():
            icon_label.setPixmap(icon.pixmap(48, 48))
        icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(icon_label)

        msg = QLabel("Ollama does not appear to be running.\nWould you like to start it?")
        msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
        msg.setStyleSheet("font-size: 14px;")
        layout.addWidget(msg)

        btn_box = QDialogButtonBox()
        btn_box.addButton("Start Ollama", QDialogButtonBox.ButtonRole.AcceptRole)
        btn_box.addButton("Continue Anyway", QDialogButtonBox.ButtonRole.RejectRole)
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addWidget(btn_box)


# === Main Window ===
class GlassLLMWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setMinimumSize(1100, 700)

        self._settings = QSettings(ORG_NAME, ORG_NAME)
        self._ollama_host = self._settings.value("ollama/host", "http://localhost:11434")

        geo = self._settings.value("window/geometry")
        if geo:
            self.restoreGeometry(geo)
        else:
            self.resize(1280, 800)

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self._sidebar = Sidebar()
        self._sidebar.add_button("Dashboard", "dashboard-show")
        self._sidebar.add_button("Models", "system-run")
        self._sidebar.add_button("Chat", "dialog-messages")
        self._sidebar.add_button("Monitor", "utilities-system-monitor")
        self._sidebar.finish()
        self._sidebar.page_changed.connect(self._on_page_changed)
        main_layout.addWidget(self._sidebar)

        self._stack = AnimatedStackedWidget()
        self._dashboard_page = DashboardPage()
        self._models_page = ModelsPage()
        self._chat_page = ChatPage()
        self._monitor_page = MonitorPage()

        self._stack.addWidget(self._dashboard_page)
        self._stack.addWidget(self._models_page)
        self._stack.addWidget(self._chat_page)
        self._stack.addWidget(self._monitor_page)
        main_layout.addWidget(self._stack, stretch=1)

        self._setup_toolbar()
        self._setup_statusbar()
        self._setup_tray()
        self._setup_workers()
        self._setup_shortcuts()

        start_page = self._settings.value("general/start_page", 0, int)
        if 0 <= start_page < self._stack.count():
            self._sidebar.set_page(start_page)

    def _setup_toolbar(self):
        toolbar = QToolBar()
        toolbar.setMovable(False)
        toolbar.setIconSize(QSize(20, 20))
        self.addToolBar(toolbar)

        title = QLabel(f"  {APP_NAME}  ")
        title.setStyleSheet(f"font-size: 16px; font-weight: bold; color: {ACCENT};")
        toolbar.addWidget(title)

        self._led = StatusLED()
        toolbar.addWidget(self._led)

        self._conn_label = QLabel("  Connecting...")
        self._conn_label.setStyleSheet(f"color: {TEXT_SUBTLE}; font-size: 12px;")
        toolbar.addWidget(self._conn_label)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)

        settings_action = QAction(QIcon.fromTheme("configure"), "Settings", self)
        settings_action.triggered.connect(self._open_settings)
        toolbar.addAction(settings_action)

    def _setup_statusbar(self):
        sb = QStatusBar()
        self.setStatusBar(sb)

        self._status_cpu = QLabel("CPU: --")
        self._status_ram = QLabel("RAM: --")
        self._status_gpu = QLabel("GPU: --")

        sb.addWidget(self._status_cpu)
        sb.addWidget(QLabel(" | "))
        sb.addWidget(self._status_ram)
        sb.addWidget(QLabel(" | "))
        sb.addWidget(self._status_gpu)

        sb.addPermanentWidget(QLabel(f"v{APP_VERSION}"))

    def _setup_tray(self):
        self._tray = QSystemTrayIcon(self)
        icon = QIcon.fromTheme("dialog-messages")
        if icon.isNull():
            icon = self.style().standardIcon(self.style().StandardPixmap.SP_ComputerIcon)
        self._tray.setIcon(icon)
        self._tray.setToolTip(APP_NAME)

        tray_menu = QMenu()
        tray_menu.addAction("Show", self._show_from_tray)
        tray_menu.addSeparator()
        tray_menu.addAction("Quit", self._quit)
        self._tray.setContextMenu(tray_menu)
        self._tray.activated.connect(self._on_tray_activated)
        self._tray.show()

    def _setup_workers(self):
        self._conn_worker = OllamaConnectionWorker(self._ollama_host)
        self._conn_worker.connected.connect(self._on_connection_status)
        self._conn_worker.start()

        self._stats_worker = SystemStatsWorker()
        self._stats_worker.stats_updated.connect(self._on_stats)
        self._stats_worker.start()

        self._model_worker = ModelListWorker(self._ollama_host)
        self._model_worker.models_updated.connect(self._on_models_updated)
        self._model_worker.start()

        self._ollama_connected = False
        self._first_connection_check = True

    def _setup_shortcuts(self):
        QShortcut(QKeySequence("Ctrl+1"), self, lambda: self._sidebar.set_page(0))
        QShortcut(QKeySequence("Ctrl+2"), self, lambda: self._sidebar.set_page(1))
        QShortcut(QKeySequence("Ctrl+3"), self, lambda: self._sidebar.set_page(2))
        QShortcut(QKeySequence("Ctrl+4"), self, lambda: self._sidebar.set_page(3))
        QShortcut(QKeySequence("Ctrl+N"), self, self._switch_to_chat_new)
        QShortcut(QKeySequence("Ctrl+,"), self, self._open_settings)
        QShortcut(QKeySequence("Ctrl+Q"), self, self._quit)

    def _on_page_changed(self, index: int):
        self._stack.slide_to(index)

    def _on_connection_status(self, connected: bool):
        self._led.set_connected(connected)
        self._conn_label.setText("  Connected" if connected else "  Disconnected")
        self._ollama_connected = connected

        if self._first_connection_check and not connected:
            self._first_connection_check = False
            auto_start = self._settings.value("ollama/auto_start", True, bool)
            if auto_start:
                self._try_start_ollama()
        else:
            self._first_connection_check = False

    def _try_start_ollama(self):
        dlg = OllamaStartDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                subprocess.Popen(
                    ["ollama", "serve"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except FileNotFoundError:
                QMessageBox.warning(self, "Error", "Could not find 'ollama' command. Is Ollama installed?")

    def _on_stats(self, stats: SystemStats):
        self._status_cpu.setText(f"CPU: {stats.cpu_percent:.0f}%")
        self._status_ram.setText(f"RAM: {stats.ram_used:.1f}/{stats.ram_total:.1f} GB")
        if stats.gpu_util is not None:
            self._status_gpu.setText(f"GPU: {stats.gpu_util:.0f}%")
        else:
            self._status_gpu.setText("GPU: N/A")

        self._dashboard_page.update_stats(stats)
        self._monitor_page.update_stats(stats)

    def _on_models_updated(self, models: list, loaded: list):
        self._models_page.update_models(models)
        self._chat_page.update_models(models)
        self._dashboard_page.update_loaded_models(loaded)

    def _open_settings(self):
        dlg = SettingsDialog(self._settings, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._apply_settings()

    def _apply_settings(self):
        new_host = self._settings.value("ollama/host", "http://localhost:11434")
        if new_host != self._ollama_host:
            self._ollama_host = new_host
            self._conn_worker.request_stop()
            self._conn_worker.wait()
            self._conn_worker = OllamaConnectionWorker(self._ollama_host)
            self._conn_worker.connected.connect(self._on_connection_status)
            self._conn_worker.start()

            self._model_worker.request_stop()
            self._model_worker.wait()
            self._model_worker = ModelListWorker(self._ollama_host)
            self._model_worker.models_updated.connect(self._on_models_updated)
            self._model_worker.start()

    def _switch_to_chat_new(self):
        self._sidebar.set_page(2)
        self._chat_page.start_new_chat()

    def _switch_to_models(self):
        self._sidebar.set_page(1)

    def _show_from_tray(self):
        self.showNormal()
        self.activateWindow()

    def _on_tray_activated(self, reason):
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            if self.isVisible():
                self.hide()
            else:
                self._show_from_tray()

    def _quit(self):
        self._save_state()
        self._stop_workers()
        QApplication.quit()

    def _save_state(self):
        self._settings.setValue("window/geometry", self.saveGeometry())

    def _stop_workers(self):
        self._conn_worker.request_stop()
        self._stats_worker.request_stop()
        self._model_worker.request_stop()
        self._conn_worker.wait(2000)
        self._stats_worker.wait(2000)
        self._model_worker.wait(2000)

    def closeEvent(self, event):
        minimize = self._settings.value("general/minimize_to_tray", True, bool)
        if minimize and self._tray.isVisible():
            self.hide()
            event.ignore()
        else:
            self._save_state()
            self._stop_workers()
            event.accept()


# === Entry Point ===
def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(ORG_NAME)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLESHEET)

    window = GlassLLMWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
