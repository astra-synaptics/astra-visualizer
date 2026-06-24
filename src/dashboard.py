import argparse
import queue
import re
import shlex
import time
import threading
from collections import deque
from dataclasses import dataclass

from dash import Dash, dcc, html
from dash.dependencies import Input, Output
import plotly.graph_objs as go

from .remote import BaseCommandRunner, remote_command_runner_factory, RemoteCommandError


KB_PER_GB = 1024 * 1024
PROC_FAMILY_TO_INFERENCE_STATS = {
    "sl16xx": "/sys/class/misc/synap/statistics/inference_time",
    "sl26xx": "/sys/class/misc/torq/statistics/torq_inference_time",
}
PROC_FAMILY_RE = re.compile(r"(?<![a-z0-9])sl(16|26)\d{2}(?![a-z0-9])", re.IGNORECASE)
ADB_DEVICE_FAMILY_RE = re.compile(r"^sl(16|26)x\d+$", re.IGNORECASE)
HOSTNAME_CMD = (
    "(cat /etc/hostname 2>/dev/null || true); "
    "(hostname 2>/dev/null || true); "
    "(uname -n 2>/dev/null || true)"
)


def build_system_stats_cmd(inference_stats_path: str) -> str:
    quoted_path = shlex.quote(inference_stats_path)
    return (
        "awk '/^cpu/ {print}' /proc/stat && "
        "awk '/^MemTotal:/ {print \"MemTotal \" $2} /^MemAvailable:/ {print \"MemAvailable \" $2}' /proc/meminfo && "
        f"printf 'NPUInferenceTime ' && cat {quoted_path}"
    )


def parse_proc_family(value: str) -> str:
    normalized = value.lower()
    aliases = {
        "sl16": "sl16xx",
        "sl16xx": "sl16xx",
        "sl26": "sl26xx",
        "sl26xx": "sl26xx",
    }
    try:
        return aliases[normalized]
    except KeyError as e:
        valid_values = ", ".join(sorted(aliases))
        raise argparse.ArgumentTypeError(f"expected one of: {valid_values}") from e


def proc_family_from_text(text: str) -> str | None:
    families = {f"sl{match.group(1)}xx" for match in PROC_FAMILY_RE.finditer(text)}
    if len(families) == 1:
        return families.pop()
    return None


def proc_family_from_adb_id(board_address: str | None) -> str | None:
    if not board_address:
        return None
    match = ADB_DEVICE_FAMILY_RE.fullmatch(board_address)
    if not match:
        return None
    return f"sl{match.group(1)}xx"


def detect_proc_family(cmd_runner: BaseCommandRunner, board_address: str | None) -> str | None:
    try:
        hostname_text = cmd_runner.run_cmd(HOSTNAME_CMD) or ""
    except RemoteCommandError:
        hostname_text = ""

    return proc_family_from_text(hostname_text) or proc_family_from_adb_id(board_address)


def validate_inference_stats_path(cmd_runner: BaseCommandRunner, path: str) -> None:
    cmd_runner.run_cmd(f"test -r {shlex.quote(path)}")


@dataclass(slots=True)
class StatsSnapshot:
    ts: float
    cpu: dict[str, list[int]]
    mem_total_kb: int
    mem_available_kb: int
    npu_time_us: int

    @classmethod
    def from_raw(cls, raw: str, ts: float) -> "StatsSnapshot":
        cpu_stats: dict[str, list[int]] = {}
        mem_total_kb: int | None = None
        mem_available_kb: int | None = None
        npu_time_us: int | None = None

        for line in raw.splitlines():
            parts = line.split()
            if not parts:
                continue

            key = parts[0]
            if key.startswith("cpu"):
                cpu_stats[key] = [int(val) for val in parts[1:]]
            elif key == "MemTotal" and len(parts) >= 2:
                mem_total_kb = int(parts[1])
            elif key == "MemAvailable" and len(parts) >= 2:
                mem_available_kb = int(parts[1])
            elif key == "NPUInferenceTime" and len(parts) >= 2:
                npu_time_us = int(parts[1])

        missing: list[str] = []
        if not cpu_stats:
            missing.append("cpu")
        if mem_total_kb is None:
            missing.append("MemTotal")
        if mem_available_kb is None:
            missing.append("MemAvailable")
        if npu_time_us is None:
            missing.append("NPUInferenceTime")
        if missing:
            raise ValueError(f"Missing stats fields from device output: {', '.join(missing)}")

        return cls(ts, cpu_stats, mem_total_kb, mem_available_kb, npu_time_us)

    def delta(self, previous: "StatsSnapshot") -> "StatsDelta":
        return StatsDelta.from_snapshots(self, previous)


@dataclass(slots=True)
class StatsDelta:
    elapsed_s: float
    cpu_total: dict[str, int]
    cpu_idle: dict[str, int]
    npu_time_us: int

    @classmethod
    def from_snapshots(cls, current: StatsSnapshot, previous: StatsSnapshot) -> "StatsDelta":
        cpu_total: dict[str, int] = {}
        cpu_idle: dict[str, int] = {}

        for cpu_name, curr_ticks in current.cpu.items():
            prev_ticks = previous.cpu.get(cpu_name)
            if prev_ticks is None:
                continue
            cpu_total[cpu_name] = sum(curr - prev for prev, curr in zip(prev_ticks, curr_ticks))
            cpu_idle[cpu_name] = (curr_ticks[3] + curr_ticks[4]) - (prev_ticks[3] + prev_ticks[4])

        return cls(
            current.ts - previous.ts,
            cpu_total,
            cpu_idle,
            current.npu_time_us - previous.npu_time_us,
        )


class SystemProfiler:
    
    def __init__(
        self,
        cmd_runner: BaseCommandRunner,
        inference_stats_path: str,
        history_length: int = 100,
        interval_ms: int = 500
    ):
        if interval_ms <= 0:
            raise ValueError("Polling interval must be greater than 0 ms")
        if history_length <= 0:
            raise ValueError("History length must be greater than 0")

        self.cmd_runner = cmd_runner
        self.system_stats_cmd = build_system_stats_cmd(inference_stats_path)
        self.history_length = history_length
        self.interval_s = interval_ms / 1000

        self._previous_stats: StatsSnapshot | None = None
        self._total_mem_kb: int | None = None

        self.cpu_time_points: deque = deque(maxlen=history_length)
        self.cpu_usage_history: dict[str, deque] = {}
        self.npu_usage_history: deque = deque(maxlen=history_length)
        self.mem_used_history: dict[str, deque] = {"amount": deque(maxlen=history_length), "percent": deque(maxlen=history_length)}

        self.lock = threading.Lock()
        self._stats_queue: queue.Queue[StatsSnapshot | None] = queue.Queue(maxsize=8)
        self._stop_event = threading.Event()
        self._last_error: BaseException | None = None
        self._threads: list[threading.Thread] = []
        self.start()

    @property
    def total_mem_gb(self) -> float:
        with self.lock:
            total_mem_kb = self._total_mem_kb
        return (total_mem_kb / KB_PER_GB) if total_mem_kb else 0.0

    def start(self) -> None:
        if self._threads:
            return

        self._threads = [
            threading.Thread(target=self._poll_loop, name="SystemProfilerPoll", daemon=True),
            threading.Thread(target=self._process_loop, name="SystemProfilerProcess", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def stop(self, *, timeout: float | None = None) -> None:
        self._stop_event.set()
        self._enqueue_snapshot(None)
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=timeout)

    def raise_if_failed(self) -> None:
        with self.lock:
            error = self._last_error
        if error:
            raise RuntimeError(f"System profiler stopped: {error}") from error
    
    @staticmethod
    def _clamp_percent(value: float) -> float:
        return min(max(0.0, value), 100.0)

    def _record_error(self, error: BaseException) -> None:
        with self.lock:
            self._last_error = error

    def _enqueue_snapshot(self, snapshot: StatsSnapshot | None) -> None:
        while True:
            try:
                self._stats_queue.put_nowait(snapshot)
                return
            except queue.Full:
                try:
                    self._stats_queue.get_nowait()
                except queue.Empty:
                    return

    def _poll_loop(self) -> None:
        next_poll = time.monotonic()
        while not self._stop_event.is_set():
            now = time.monotonic()
            if now < next_poll and self._stop_event.wait(timeout=next_poll - now):
                break

            try:
                raw_stats = self.cmd_runner.run_cmd(self.system_stats_cmd)
                snapshot = StatsSnapshot.from_raw(raw_stats or "", time.monotonic())
            except (RemoteCommandError, ValueError) as e:
                self._record_error(e)
                self._stop_event.set()
                self._enqueue_snapshot(None)
                break

            self._enqueue_snapshot(snapshot)
            next_poll += self.interval_s
            if next_poll < time.monotonic() - self.interval_s:
                next_poll = time.monotonic()

    def _process_loop(self) -> None:
        while True:
            curr_stats = self._stats_queue.get()
            if curr_stats is None:
                break

            try:
                if self._previous_stats:
                    delta = curr_stats.delta(self._previous_stats)
                    self._append_delta(curr_stats, delta)
                else:
                    with self.lock:
                        self._total_mem_kb = curr_stats.mem_total_kb
            except Exception as e:
                self._record_error(e)
                self._stop_event.set()
                break

            self._previous_stats = curr_stats

    def _append_delta(self, curr_stats: StatsSnapshot, delta: StatsDelta) -> None:
        if delta.elapsed_s <= 0:
            return

        cpu_usage = {
            cpu_name: self._clamp_percent(100.0 * (1.0 - delta.cpu_idle[cpu_name] / total_ticks))
            for cpu_name, total_ticks in delta.cpu_total.items()
            if total_ticks > 0
        }
        npu_usage = self._clamp_percent(100.0 * delta.npu_time_us / (delta.elapsed_s * 1_000_000))
        mem_used_kb = curr_stats.mem_total_kb - curr_stats.mem_available_kb
        mem_used_gb = mem_used_kb / KB_PER_GB
        mem_used_percent = self._clamp_percent(100.0 * mem_used_kb / curr_stats.mem_total_kb)

        with self.lock:
            self._total_mem_kb = curr_stats.mem_total_kb
            self.cpu_time_points.append(curr_stats.ts)
            for cpu, val in cpu_usage.items():
                if cpu not in self.cpu_usage_history:
                    self.cpu_usage_history[cpu] = deque(maxlen=self.history_length)
                self.cpu_usage_history[cpu].append(val)
            self.npu_usage_history.append(npu_usage)
            self.mem_used_history["amount"].append(mem_used_gb)
            self.mem_used_history["percent"].append(mem_used_percent)

    def get_cpu_history(self):
        with self.lock:
            return list(self.cpu_time_points), {
                cpu: list(vals) for cpu, vals in self.cpu_usage_history.items()
            }

    def get_npu_history(self):
        with self.lock:
            return list(self.cpu_time_points), list(self.npu_usage_history)
        
    def get_mem_history(self):
        with self.lock:
            return list(self.cpu_time_points), {
                "amount": list(self.mem_used_history["amount"]),
                "percent": list(self.mem_used_history["percent"])
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-b", "--board-address", 
        type=str, 
        default=None,
        help="ADB device ID (wired USB connection) or SSH address (wireless connection) (default: None, uses first detected ADB device)"
    )
    parser.add_argument(
        "-i", "--interval", 
        type=int, 
        metavar="MILLISECONDS", 
        default=500, 
        help="Polling interval in milliseconds (default: %(default)s)"
    )
    parser.add_argument(
        "-w", "--window", 
        type=int, 
        metavar="SECONDS", 
        default=10, 
        help="Statistics sliding window length in seconds (default: %(default)s)"
    )
    parser.add_argument(
        "--port",
        type=int, 
        default=8050, 
        help="Port for running display webapp (default: %(default)s)"
    )
    parser.add_argument(
        "--proc-family",
        type=parse_proc_family,
        help="Processor family for NPU stats file selection. Valid values: sl16xx, sl26xx. Overrides auto-detection."
    )
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be greater than 0 ms")
    if args.window <= 0:
        parser.error("--window must be greater than 0 seconds")

    try:
        cmd_runner = remote_command_runner_factory(args.board_address)
    except ValueError as e:
        parser.error(str(e))

    proc_family = args.proc_family or detect_proc_family(cmd_runner, args.board_address)
    if proc_family is None:
        parser.error(
            "could not reliably determine processor family from the device hostname; "
            "provide --proc-family sl16xx or --proc-family sl26xx"
        )

    inference_stats_path = PROC_FAMILY_TO_INFERENCE_STATS[proc_family]
    try:
        validate_inference_stats_path(cmd_runner, inference_stats_path)
    except RemoteCommandError as e:
        parser.error(f"selected {proc_family} inference stats file is not readable: {e}")

    print(f"Using processor family {proc_family.upper()} with inference stats file {inference_stats_path}")

    # === Dash App ===
    history_length = max(2, int(args.window * 1000 / args.interval) + 2)
    profiler = SystemProfiler(
        cmd_runner,
        inference_stats_path,
        history_length=history_length,
        interval_ms=args.interval
    )

    app = Dash(__name__)
    app.title = "Live Resource Usage"

    app.layout = html.Div([
        html.H2("Live Resource Usage Monitor"),
        html.Div([
            dcc.Graph(id="cpu-usage-graph"),
            dcc.Graph(id="npu-usage-graph"),
            dcc.Graph(id="mem-usage-graph")
        ]),
        html.Div(id="cpu-stats-text", style={"fontFamily": "monospace", "whiteSpace": "pre"}),
        dcc.Interval(id="update-timer", interval=args.interval, n_intervals=0),
    ], style={"padding": "2rem"})

    @app.callback(
        Output("cpu-usage-graph", "figure"),
        Output("npu-usage-graph", "figure"),
        Output("mem-usage-graph", "figure"),
        Output("cpu-stats-text", "children"),
        Input("update-timer", "n_intervals")
    )
    def update_graph_and_text(_):
        profiler.raise_if_failed()
        window_s = args.window
        cpu_times, cpu_data = profiler.get_cpu_history()
        npu_times, npu_data = profiler.get_npu_history()
        mem_times, mem_data = profiler.get_mem_history()

        if not cpu_times:
            return go.Figure(), go.Figure(), go.Figure(), ""

        now = cpu_times[-1]
        start_time = now - window_s

        def filter_series(times, values):
            return [(t, v) for t, v in zip(times, values) if t >= start_time]

        cpu_traces: list[go.Scatter] = []
        npu_traces: list[go.Scatter] = []
        mem_traces: list[go.Scatter] = []
        text_stats: list[str] = []

        # CPU
        for cpu, values in cpu_data.items():
            filtered = filter_series(cpu_times, values)
            if not filtered:
                continue
            x_vals, y_vals = zip(*filtered)
            x_vals = [x - start_time for x in x_vals]
            line = {"dash": "dot", "width": 5} if cpu == "cpu" else None
            opacity = 1.0 if cpu == "cpu" else 0.65
            cpu_traces.append(go.Scatter(x=x_vals, y=y_vals, mode='lines', name=cpu, opacity=opacity, line=line))
            text_stats.append(f"{cpu:>5}: {y_vals[-1]:5.1f}%")

        # NPU
        if npu_data:
            filtered = filter_series(npu_times, npu_data)
            if filtered:
                x_vals, y_vals = zip(*filtered)
                x_vals = [x - start_time for x in x_vals]
                npu_traces.append(go.Scatter(x=x_vals, y=y_vals, mode='lines', name="NPU", line = {"width": 3}))
                text_stats.append(f"  NPU: {y_vals[-1]:5.1f}%")
        
        # Memory
        if mem_data:
            filtered = filter_series(mem_times, mem_data["percent"])
            if filtered:
                x_vals, y_vals = zip(*filtered)
                x_vals = [x - start_time for x in x_vals]
                mem_traces.append(go.Scatter(x=x_vals, y=y_vals, mode='lines', name="Memory", line={"width": 3, "color": "orange"}))
                text_stats.append(f"  RAM: {y_vals[-1]:5.1f}% ({mem_data['amount'][-1]:.1f}/{profiler.total_mem_gb:.1f} GB)")

        cpu_fig = go.Figure(data=cpu_traces)
        cpu_fig.update_layout(
            title="CPU Usage",
            xaxis=dict(visible=False),
            yaxis=dict(title="Usage (%)", range=[0, 100]),
            legend=dict(orientation="h")
        )

        npu_fig = go.Figure(data=npu_traces)
        npu_fig.update_layout(
            title="NPU Usage",
            xaxis=dict(visible=False),
            yaxis=dict(title="Usage (%)", range=[0, 100]),
            legend=dict(orientation="h")
        )
        mem_fig = go.Figure(data=mem_traces)
        mem_fig.update_layout(
            title="Memory Usage",
            xaxis=dict(visible=False),
            yaxis=dict(title="Usage (%)", range=[0, 100]),
            legend=dict(orientation="h")
        )

        return cpu_fig, npu_fig, mem_fig, "\n".join(text_stats)


    try:
        app.run(debug=True, host="localhost", port=args.port, use_reloader=False)
    finally:
        profiler.stop(timeout=1.0)
