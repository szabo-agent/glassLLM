#!/usr/bin/env python3
"""End-to-end tests for GlassLLM — exercises all widgets and workers."""

import sys
import json
import time
from pathlib import Path
from unittest.mock import patch, MagicMock

# Must create QApplication before importing any widgets
from PyQt6.QtWidgets import QApplication
app = QApplication(sys.argv)

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtTest import QTest

import glassllm as g

PASS = 0
FAIL = 0


def check(name, condition):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}")


def test_helpers():
    print("\n=== Helpers ===")

    # _attr with dict
    d = {"name": "test", "size": 42}
    check("_attr dict hit", g._attr(d, "name") == "test")
    check("_attr dict miss", g._attr(d, "missing", "default") == "default")

    # _attr with object
    class Obj:
        name = "obj_test"
    check("_attr object hit", g._attr(Obj(), "name") == "obj_test")
    check("_attr object miss", g._attr(Obj(), "missing", "fallback") == "fallback")

    # _fmt_size
    check("_fmt_size zero", g._fmt_size(0) == "--")
    check("_fmt_size GB", "GB" in g._fmt_size(2 * 1024**3))
    check("_fmt_size MB", "MB" in g._fmt_size(500 * 1024**2))
    check("_fmt_size KB", "KB" in g._fmt_size(500 * 1024))


def test_data_classes():
    print("\n=== Data Classes ===")

    msg = g.ChatMessage(role="user", content="hello")
    check("ChatMessage fields", msg.role == "user" and msg.content == "hello")
    check("ChatMessage timestamp", len(msg.timestamp) > 0)

    session = g.ChatSession()
    check("ChatSession default title", session.title == "New Chat")
    check("ChatSession uuid", len(session.id) == 36)

    # Save and load
    session.messages.append(msg)
    session.save()
    path = g.CHATS_DIR / f"{session.id}.json"
    check("ChatSession save creates file", path.exists())

    loaded = g.ChatSession.load(path)
    check("ChatSession load preserves title", loaded.title == session.title)
    check("ChatSession load preserves messages", len(loaded.messages) == 1)
    check("ChatSession load preserves content", loaded.messages[0].content == "hello")

    # Cleanup
    path.unlink(missing_ok=True)

    stats = g.SystemStats(cpu_percent=50.0, ram_used=8.0, ram_total=32.0)
    check("SystemStats fields", stats.cpu_percent == 50.0)

    model = g.ModelInfo(name="test:latest", size=1024**3, loaded=True)
    check("ModelInfo fields", model.name == "test:latest" and model.loaded)


def test_widgets():
    print("\n=== Custom Widgets ===")

    # StatusLED
    led = g.StatusLED()
    led.set_connected(True)
    check("StatusLED green", led._color.name() == g.QColor(g.GREEN).name())
    led.set_connected(False)
    check("StatusLED red", led._color.name() == g.QColor(g.RED).name())

    # SidebarButton
    btn = g.SidebarButton("Test", "dialog-messages")
    check("SidebarButton checkable", btn.isCheckable())
    check("SidebarButton text", btn.text() == "Test")

    # Sidebar
    sidebar = g.Sidebar()
    sidebar.add_button("Page1", "")
    sidebar.add_button("Page2", "")
    sidebar.finish()
    check("Sidebar 2 buttons", len(sidebar._buttons) == 2)
    check("Sidebar first checked", sidebar._buttons[0].isChecked())

    # Emit test
    received = []
    sidebar.page_changed.connect(lambda i: received.append(i))
    sidebar.set_page(1)
    check("Sidebar set_page emits signal", received == [1])
    check("Sidebar set_page updates checked", sidebar._buttons[1].isChecked())
    check("Sidebar set_page unchecks others", not sidebar._buttons[0].isChecked())

    # AnimatedStackedWidget
    stack = g.AnimatedStackedWidget()
    w1 = g.QWidget()
    w2 = g.QWidget()
    stack.addWidget(w1)
    stack.addWidget(w2)
    stack.resize(400, 300)
    check("AnimatedStack initial index", stack.currentIndex() == 0)
    check("AnimatedStack no-op same index", (stack.slide_to(0), stack.currentIndex() == 0)[1])

    # StatCard
    card = g.StatCard("CPU", "%", color=g.ACCENT)
    card.set_value(75.5)
    check("StatCard value label", "75.5" in card._value_label.text())
    check("StatCard data appended", len(card._data) == 1)

    card_na = g.StatCard("GPU", "%")
    card_na.set_na()
    check("StatCard N/A", card_na._value_label.text() == "N/A")

    # ChatInput
    ci = g.ChatInput()
    received_msgs = []
    ci.send_requested.connect(lambda t: received_msgs.append(t))
    ci._text_edit.setPlainText("test message")
    ci._on_send()
    check("ChatInput send signal", received_msgs == ["test message"])
    check("ChatInput clears after send", ci._text_edit.toPlainText() == "")

    ci._text_edit.setPlainText("")
    ci._on_send()
    check("ChatInput no send on empty", len(received_msgs) == 1)

    ci.set_enabled(False)
    check("ChatInput disable", not ci._text_edit.isEnabled())
    ci.set_enabled(True)
    check("ChatInput re-enable", ci._text_edit.isEnabled())

    # ChatBubble
    msg = g.ChatMessage(role="user", content="Hello world")
    bubble = g.ChatBubble(msg)
    check("ChatBubble user role", bubble._is_user)
    check("ChatBubble copy content synced", bubble._content_text == "Hello world")

    # Test set_content updates copy target
    bubble.set_content("Updated content")
    check("ChatBubble set_content updates copy text", bubble._content_text == "Updated content")

    msg2 = g.ChatMessage(role="assistant", content="Hi there")
    bubble2 = g.ChatBubble(msg2)
    check("ChatBubble assistant role", not bubble2._is_user)

    # PullProgressWidget
    pw = g.PullProgressWidget("test:latest")
    pw.update_progress("downloading", 50, 100)
    check("PullProgress bar value", pw._progress.value() == 50)
    pw.set_finished(True, "Done")
    check("PullProgress finished 100", pw._progress.value() == 100)

    # ModelCardWidget
    mc = g.ModelCardWidget({"name": "llama", "description": "Test", "sizes": ["7b", "13b"]})
    pulled = []
    mc.pull_requested.connect(lambda t: pulled.append(t))
    check("ModelCard created", mc is not None)

    # SearchBar
    sb = g.SearchBar("Filter...")
    check("SearchBar placeholder", sb.placeholderText() == "Filter...")

    # EmptyState
    es = g.EmptyState("dialog-messages", "No items")
    check("EmptyState created", es is not None)


def test_pages():
    print("\n=== Pages ===")

    # DashboardPage
    dash = g.DashboardPage()
    stats = g.SystemStats(cpu_percent=65.0, ram_used=12.5, ram_total=32.0)
    dash.update_stats(stats)
    check("Dashboard CPU card updated", "65.0" in dash.cpu_card._value_label.text())
    check("Dashboard RAM card updated", "12.5" in dash.ram_card._value_label.text())
    check("Dashboard CPU history", len(dash._cpu_history) == 1)

    # With GPU stats
    stats2 = g.SystemStats(cpu_percent=70, ram_used=13, ram_total=32,
                           gpu_util=85, gpu_vram_used=6.5, gpu_vram_total=24.0)
    dash.update_stats(stats2)
    check("Dashboard GPU card updated", "85.0" in dash.gpu_card._value_label.text())
    check("Dashboard VRAM card updated", "6.5" in dash.vram_card._value_label.text())

    # Loaded models table
    loaded = [g.ModelInfo(name="test:7b", size=4*1024**3, loaded=True, vram=3*1024**3)]
    dash.update_loaded_models(loaded)
    check("Dashboard loaded table rows", dash.loaded_table.rowCount() == 1)
    check("Dashboard loaded table name", dash.loaded_table.item(0, 0).text() == "test:7b")

    # ModelsPage
    models = g.ModelsPage()
    model_list = [
        g.ModelInfo(name="model-a:7b", size=4*1024**3, quant="Q4_0", family="llama", loaded=True),
        g.ModelInfo(name="model-b:13b", size=8*1024**3, quant="Q5_K_M", family="mistral", loaded=False),
    ]
    models.update_models(model_list)
    check("Models table rows", models.installed_table.rowCount() == 2)
    # Sorting is enabled, so find by content not by row index
    names_in_table = {models.installed_table.item(r, 0).text() for r in range(2)}
    check("Models table name", "model-a:7b" in names_in_table and "model-b:13b" in names_in_table)

    # Filter installed — find the row that has model-a
    models._filter_installed("model-a")
    match_visible = any(
        not models.installed_table.isRowHidden(r)
        for r in range(2)
        if models.installed_table.item(r, 0) and "model-a" in models.installed_table.item(r, 0).text()
    )
    nomatch_hidden = all(
        models.installed_table.isRowHidden(r)
        for r in range(2)
        if models.installed_table.item(r, 0) and "model-b" in models.installed_table.item(r, 0).text()
    )
    check("Models filter shows match", match_visible)
    check("Models filter hides non-match", nomatch_hidden)
    models._filter_installed("")

    # Worker tracking
    check("Models active workers empty", len(models._active_workers) == 0)

    # ChatPage
    chat = g.ChatPage()
    check("ChatPage initial state", chat._current_session is None)
    # isVisible() requires parent to be shown; use isHidden() for widget's own state
    check("ChatPage empty state visible", not chat._empty_state.isHidden())

    # Add models to combo
    chat.update_models(model_list)
    check("Chat combo populated", chat._model_combo.count() == 2)

    # Verify blockSignals prevents spurious updates
    chat._current_session = g.ChatSession(model="model-a:7b")
    original_model = chat._current_session.model
    chat.update_models(model_list)
    check("Chat combo refresh no side effect", chat._current_session.model == original_model)

    # MonitorPage
    monitor = g.MonitorPage()
    stats = g.SystemStats(cpu_percent=50, cpu_per_core=[40, 60, 30, 70], ram_used=10, ram_total=32)
    monitor.update_stats(stats)
    check("Monitor core bars initialized", len(monitor._core_bars) == 4)
    check("Monitor core bar value", monitor._core_bars[0].value() == 40)
    check("Monitor RAM bar", monitor._ram_bar.value() == 31)  # 10/32*100 = 31.25

    # Pause
    monitor._toggle_pause()
    check("Monitor paused", monitor._paused)
    prev_cpu = list(monitor._sys_cpu_history)
    monitor.update_stats(stats)
    check("Monitor no update when paused", list(monitor._sys_cpu_history) == prev_cpu)
    monitor._toggle_pause()
    check("Monitor unpaused", not monitor._paused)

    # Record chat stats
    chat_stats = {"eval_count": 100, "eval_duration": 2_000_000_000}  # 50 tok/s
    monitor.record_chat_stats(chat_stats, "model-a:7b")
    check("Monitor model stats recorded", "model-a:7b" in monitor._model_stats)
    check("Monitor TPS calculated", abs(monitor._model_stats["model-a:7b"]["tps_list"][-1] - 50.0) < 0.1)
    check("Monitor perf table", monitor._perf_table.rowCount() == 1)


def test_settings_dialog():
    print("\n=== Settings Dialog ===")

    from PyQt6.QtCore import QSettings
    settings = QSettings(g.ORG_NAME, "test_settings")
    settings.clear()

    dlg = g.SettingsDialog(settings)
    check("Settings dialog created", dlg is not None)
    check("Settings minimize default", dlg._minimize_tray.isChecked())
    check("Settings host default", dlg._ollama_host.text() == "http://localhost:11434")

    dlg._ollama_host.setText("http://example:11434")
    dlg._stats_interval.setValue(2000)
    dlg._save_and_accept()
    check("Settings saved host", settings.value("ollama/host") == "http://example:11434")
    check("Settings saved interval", settings.value("monitor/stats_interval") == 2000)

    settings.clear()


def test_main_window():
    print("\n=== Main Window ===")

    with patch("glassllm.OllamaConnectionWorker") as MockConn, \
         patch("glassllm.SystemStatsWorker") as MockStats, \
         patch("glassllm.ModelListWorker") as MockModels:

        # Mock workers to prevent real threads
        for Mock in (MockConn, MockStats, MockModels):
            inst = Mock.return_value
            inst.start = MagicMock()
            inst.request_stop = MagicMock()
            inst.wait = MagicMock()

        win = g.GlassLLMWindow()
        check("Window title", win.windowTitle() == g.APP_NAME)
        check("Window has sidebar", win._sidebar is not None)
        check("Window has stack", win._stack.count() == 4)
        check("Window has LED", win._led is not None)
        check("Window has tray", win._tray is not None)

        # Page switching
        win._on_page_changed(1)
        check("Window page switch works", True)  # No crash

        # Connection status
        win._on_connection_status(True)
        check("LED connected", win._led._color.name() == g.QColor(g.GREEN).name())
        check("Conn label connected", "Connected" in win._conn_label.text())

        win._on_connection_status(False)
        check("LED disconnected", win._led._color.name() == g.QColor(g.RED).name())

        # Stats update
        stats = g.SystemStats(cpu_percent=42, ram_used=8, ram_total=16)
        win._on_stats(stats)
        check("Status bar CPU updated", "42%" in win._status_cpu.text())
        check("Status bar RAM updated", "8.0" in win._status_ram.text())

        # Models update
        models = [g.ModelInfo(name="test:7b", loaded=False)]
        win._on_models_updated(models, [])
        check("Models page updated via window", win._models_page.installed_table.rowCount() == 1)

        # Save state
        win._save_state()
        check("Window geometry saved", win._settings.value("window/geometry") is not None)

        win.close()


def test_worker_threads():
    print("\n=== Worker Thread Construction ===")

    # Just verify workers can be constructed without crashing
    w1 = g.OllamaConnectionWorker("http://localhost:11434")
    check("ConnectionWorker created", w1 is not None)
    check("ConnectionWorker running flag", w1._running)
    w1.request_stop()
    check("ConnectionWorker stop requested", not w1._running)

    w2 = g.SystemStatsWorker()
    check("StatsWorker created", w2 is not None)

    w3 = g.ModelListWorker("http://localhost:11434")
    check("ModelListWorker created", w3 is not None)

    w4 = g.ModelPullWorker("test:latest")
    check("PullWorker created", w4 is not None)
    w4.cancel()
    check("PullWorker cancelled", w4._cancelled)

    w5 = g.ModelDeleteWorker("test:latest")
    check("DeleteWorker created", w5 is not None)

    w6 = g.ChatWorker("model", [{"role": "user", "content": "hi"}])
    check("ChatWorker created", w6 is not None)

    w7 = g.ModelActionWorker("test:latest", "load")
    check("ActionWorker load created", w7._action == "load")

    w8 = g.ModelActionWorker("test:latest", "unload")
    check("ActionWorker unload created", w8._action == "unload")

    w9 = g.ModelShowWorker("test:latest")
    check("ShowWorker created", w9 is not None)


def test_model_action_lifecycle():
    print("\n=== Model Action Worker Lifecycle ===")

    models_page = g.ModelsPage()
    check("Active workers initially empty", len(models_page._active_workers) == 0)

    # Simulate a tracked worker
    mock_worker = MagicMock(spec=g.QThread)
    mock_worker.finished = MagicMock()
    mock_worker.deleteLater = MagicMock()
    models_page._active_workers.append(mock_worker)
    check("Worker tracked", len(models_page._active_workers) == 1)

    models_page._cleanup_worker(mock_worker)
    check("Worker cleaned up", len(models_page._active_workers) == 0)


if __name__ == "__main__":
    print("=" * 60)
    print("GlassLLM End-to-End Test Suite")
    print("=" * 60)

    test_helpers()
    test_data_classes()
    test_widgets()
    test_pages()
    test_settings_dialog()
    test_main_window()
    test_worker_threads()
    test_model_action_lifecycle()

    print("\n" + "=" * 60)
    print(f"Results: {PASS} passed, {FAIL} failed, {PASS + FAIL} total")
    print("=" * 60)

    sys.exit(1 if FAIL > 0 else 0)
