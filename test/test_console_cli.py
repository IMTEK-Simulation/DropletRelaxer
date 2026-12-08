"""Console sink (progress bar, log lines) and the command line, in process.

The subprocess tests in test_io.py / test_config.py check the CLI end to end;
these call `cli.main` directly, so they also reach the paths a real run rarely
takes (signals, divergence, a run file without checkpoint) and are measured
by coverage."""
import io
import os
import signal

import pytest

from DropletRelaxer import cli, console
from DropletRelaxer.config import dumps
from DropletRelaxer.console import ConsoleSink, format_duration
from DropletRelaxer.io.frame import Event, RunStatus, StopRequest
from test_driver import short_cfg


# -- console -----------------------------------------------------------------------

@pytest.mark.parametrize("sec, text", [(0, "0m00s"), (59.9, "0m59s"), (61, "1m01s"), (3599, "59m59s"),
                                       (3600, "1h00m00s"), (3661, "1h01m01s"), (90061, "25h01m01s")])
def test_format_duration(sec, text):
    assert format_duration(sec) == text


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(console.time, "perf_counter", c)
    return c


def test_console_without_progress_prints_only_log_lines(clock):
    out = io.StringIO()
    sink = ConsoleSink(progress=False, stream=out)
    sink.start(None)
    sink.tick(10, 0.5, 3.0)
    sink.event(Event("remesh", 10))
    sink.event(Event("log", 11, message="hello"))
    sink.finish(RunStatus("finished", 20))
    assert out.getvalue() == "hello\n" and sink.remeshes == 1


def test_console_progress_bar_is_throttled_and_kept_below_log_lines(clock):
    out = io.StringIO()
    sink = ConsoleSink(progress=True, width=10, interval=0.25, stream=out)
    sink.start(None)
    clock.t += 1.0
    sink.tick(5, 0.5, 125.0)                           # first tick: drawn
    first = out.getvalue()
    assert first.startswith("\r[#####-----]  50.0%  iter 5  elapsed 0m01s  ETA 2m05s  remeshes 0")
    clock.t += 0.1
    sink.tick(6, 0.6, None)                            # within the interval: not drawn
    assert out.getvalue() == first
    sink.event(Event("remesh", 6))
    sink.event(Event("log", 6, message="a log line"))  # clears the bar, prints, redraws it
    text = out.getvalue()[len(first):]
    assert text.startswith("\r" + " " * 90 + "\r") and "a log line\n" in text
    assert text.endswith("iter 6  elapsed 0m01s  ETA --  remeshes 1   ")
    clock.t += 0.5
    sink.tick(10, 1.0, 0.0)
    sink.finish(RunStatus("finished", 10))
    assert out.getvalue().endswith("[##########] 100.0%  iter 10  elapsed 0m01s  ETA 0m00s  remeshes 1   \n")
    n = len(out.getvalue())
    sink.finish(RunStatus("finished", 10))             # a second finish adds nothing
    assert len(out.getvalue()) == n


def test_console_log_before_the_first_bar_draws_no_bar(clock):
    out = io.StringIO()
    sink = ConsoleSink(progress=True, stream=out)
    sink.event(Event("log", 0, message="start"))
    sink.finish(RunStatus("finished", 0))
    assert out.getvalue() == "start\n"


# -- command line ----------------------------------------------------------------------

@pytest.fixture
def scenario(tmp_path):
    cfg = short_cfg()
    cfg.solver.n_iterations = 120
    path = tmp_path / "s.toml"
    path.write_text(dumps(cfg))
    return path


@pytest.fixture
def restore_signals():
    saved = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    yield
    for s, handler in saved.items():
        signal.signal(s, handler)


def test_run_refuses_to_overwrite_without_force(scenario, tmp_path, capsys, restore_signals):
    out = tmp_path / "r.vtkhdf"
    assert cli.main(["run", str(scenario), "-o", str(out), "-q"]) == 0
    assert f"Run written to {out}" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="exists; use --force"):
        cli.main(["run", str(scenario), "-o", str(out), "-q"])
    assert cli.main(["run", str(scenario), "-o", str(out), "-q", "--force"]) == 0


def test_run_without_output_writes_no_file(scenario, tmp_path, capsys, monkeypatch, restore_signals):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["run", str(scenario), "-q"]) == 0
    assert "Run written" not in capsys.readouterr().out
    assert not list(tmp_path.glob("*.vtkhdf"))


def test_info_and_show_config_in_process(scenario, tmp_path, capsys, restore_signals):
    out = tmp_path / "r.vtkhdf"
    cli.main(["run", str(scenario), "-o", str(out), "-q"])
    capsys.readouterr()
    assert cli.main(["info", str(out)]) == 0
    assert "status: finished" in capsys.readouterr().out
    assert cli.main(["show-config", str(scenario), "--no-docs", "--set", "solver.contact_angle_deg=33"]) == 0
    assert "contact_angle_deg = 33.0" in capsys.readouterr().out
    assert cli.main(["show-config"]) == 0                       # all defaults, with documentation
    shown = capsys.readouterr().out
    assert "[solver]" in shown and "\n# " in shown


def test_a_configuration_error_exits_with_status_2(capsys):
    assert cli.main(["show-config", "--set", "solver.nope=1"]) == 2
    assert "configuration error" in capsys.readouterr().err


def test_restart_without_a_checkpoint_is_refused(scenario, tmp_path, monkeypatch, restore_signals):
    out = tmp_path / "r.vtkhdf"
    cli.main(["run", str(scenario), "-o", str(out), "-q"])
    from DropletRelaxer.io import reader
    monkeypatch.setattr(reader.RunFile, "checkpoint", lambda self: None)
    with pytest.raises(SystemExit, match="has no checkpoint to restart from"):
        cli.main(["restart", str(out), "-q"])


def test_a_diverged_run_exits_with_status_3(monkeypatch, restore_signals):
    class Diverging:
        def __init__(self, cfg, sinks, stop):
            self.sinks = sinks

        def run(self):
            for s in self.sinks:
                s.finish(RunStatus("diverged", 7, "NaN"))
    monkeypatch.setattr(cli, "Driver", Diverging)
    assert cli.main(["run", "-q"]) == cli.EXIT_DIVERGED == 3


def test_signal_handlers_stop_first_and_abort_on_a_second_ctrl_c(restore_signals, capsys):
    stop = StopRequest()
    cli.install_signal_handlers(stop)
    os.kill(os.getpid(), signal.SIGTERM)
    assert stop.requested and stop.reason == "SIGTERM"
    assert "SIGTERM: finishing the current iteration" in capsys.readouterr().err
    with pytest.raises(KeyboardInterrupt):                  # Ctrl-C after a stop request aborts
        os.kill(os.getpid(), signal.SIGINT)
    fresh = StopRequest()
    cli.install_signal_handlers(fresh)
    os.kill(os.getpid(), signal.SIGINT)                     # a first Ctrl-C only requests the stop
    assert fresh.requested and fresh.reason == "SIGINT"
