"""CLI behaviour, run through main()."""

import io
import sys
from unittest.mock import patch

import pytest

from autodj.cli import main
from autodj.database import Database
from autodj.engines.mix_engine import MixEngine
from autodj.models import TrackMetadata


@pytest.fixture
def library(tmp_path):
    """A database of three tracks whose files exist."""
    path = tmp_path / "lib.db"
    db = Database(str(path))
    for i, (bpm, key, mode) in enumerate([(120, "A", "minor"), (122, "A", "major"), (124, "Bb", "minor")]):
        f = tmp_path / f"track{i}.mp3"
        f.write_text("x")
        db.insert(TrackMetadata(path=str(f), bpm=float(bpm), key=key, key_mode=mode,
                                energy_profile=[], cue_points=[], energy=float(i)))
    db.close()
    return str(path)


@pytest.fixture
def engine():
    with patch.object(MixEngine, "mix", autospec=True, return_value="out") as mix:
        yield mix


def run(*argv):
    with patch.object(sys, "argv", ["autodj", *argv]):
        main()


@pytest.mark.parametrize("flags,uses_eq,beats", [
    ([], True, 16),
    (["--crossfade-beats", "8"], True, 8),
    (["--no-eq"], False, 16),
    (["--no-eq", "--crossfade-beats", "8"], False, 8),
])
def test_spin_passes_crossfade_flags_to_the_engine(library, engine, flags, uses_eq, beats):
    run("--db", library, "spin", "--count", "2", *flags)
    assert engine.call_args.kwargs == {"use_eq": uses_eq, "crossfade_beats": beats}


@pytest.mark.parametrize("count", ["0", "-2"])
def test_spin_rejects_nonpositive_count(library, engine, count):
    with pytest.raises(SystemExit) as e:
        run("--db", library, "spin", "--count", count)
    assert e.value.code not in (0, None)
    assert not engine.called


def test_spin_is_quiet_unless_verbose(library, engine, capsys):
    run("--db", library, "spin", "--count", "2")
    assert "Score:" not in capsys.readouterr().out
    run("--db", library, "spin", "--count", "2", "--verbose")
    assert "Score:" in capsys.readouterr().out


def test_spin_shows_minor_keys(library, engine, capsys):
    run("--db", library, "spin", "--count", "3")
    out = capsys.readouterr().out
    assert "120.0 BPM, Am" in out


def test_spin_skips_missing_files(library, engine, tmp_path, capsys):
    (tmp_path / "track1.mp3").unlink()
    run("--db", library, "spin", "--count", "3")
    assert len(engine.call_args.args[1]) == 2


def test_spin_accepts_relative_start(library, engine, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run("--db", library, "spin", "--count", "2", "--start", "track2.mp3")
    assert engine.call_args.args[1][0].path == str(tmp_path / "track2.mp3")


def test_spin_rejects_unknown_start(library, engine, capsys):
    with pytest.raises(SystemExit):
        run("--db", library, "spin", "--start", "/nope.mp3")
    assert not engine.called
    assert "/nope.mp3" in capsys.readouterr().out


def test_output_survives_a_narrow_encoding(tmp_path, engine, monkeypatch):
    f = tmp_path / "Λ.mp3"
    f.write_text("x")
    db = Database(str(tmp_path / "l.db"))
    db.insert(TrackMetadata(path=str(f), bpm=120.0, key="C", energy_profile=[], cue_points=[]))
    db.close()
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))
    run("--db", str(tmp_path / "l.db"), "spin", "--count", "1", "--verbose")
    sys.stdout.flush()
    assert b"\\u039b" in raw.getvalue()


@pytest.mark.parametrize("key,count", [("Am", 1), ("A", 1), ("A#m", 1), ("Bbm", 1), ("C", 0), ("8A", 1)])
def test_db_list_filters_by_key_and_mode(library, capsys, key, count):
    run("--db", library, "db", "list", "--key", key)
    assert f"Found {count} tracks" in capsys.readouterr().out


def test_db_search_and_stats_know_the_mode(library, capsys):
    run("--db", library, "db", "search", "--query", "Am")
    assert "Found 1 matching" in capsys.readouterr().out
    run("--db", library, "db", "stats")
    out = capsys.readouterr().out
    assert "Am: 1" in out and "A: 1" in out


def test_prune_dry_run_counts(library, tmp_path, capsys):
    (tmp_path / "track0.mp3").unlink()
    run("--db", library, "db", "prune", "--dry-run")
    assert "would remove 1 tracks" in capsys.readouterr().out


def test_scan_passes_threads(tmp_path):
    with patch("autodj.cli.Scanner", autospec=True) as scanner:
        run("--db", str(tmp_path / "s.db"), "scan", "--dir", str(tmp_path), "--threads", "3")
    assert scanner.return_value.scan_directory.call_args.kwargs["num_threads"] == 3


def test_scan_rejects_zero_threads(tmp_path):
    with pytest.raises(SystemExit) as e:
        run("--db", str(tmp_path / "s.db"), "scan", "--dir", str(tmp_path), "--threads", "0")
    assert e.value.code not in (0, None)


def test_readme_commands_parse():
    """Every command in the README is accepted by the parser."""
    import pathlib
    import re
    import shlex
    from autodj.cli import build_parser

    readme = (pathlib.Path(__file__).parent.parent / "README.md").read_text()
    commands = re.findall(r"^python -m autodj\.cli (.+)$", readme, re.M)
    assert commands
    for command in commands:
        build_parser().parse_args(shlex.split(command))


def failing(*argv):
    with pytest.raises(SystemExit) as e:
        run(*argv)
    assert e.value.code not in (0, None)


def test_unknown_key_is_an_error(library, capsys):
    failing("--db", library, "db", "list", "--key", "H")


def test_missing_database_is_an_error_and_is_not_created(tmp_path, engine, capsys):
    missing = tmp_path / "musci.db"
    for command in (["db", "stats"], ["spin"]):
        failing("--db", str(missing), *command)
        assert "musci.db" in capsys.readouterr().out
    assert not missing.exists()


def test_db_without_a_subcommand_shows_help(library, capsys):
    failing("--db", library, "db")


@pytest.mark.parametrize("limit", ["-1", "0"])
def test_limit_must_be_positive(library, limit):
    failing("--db", library, "db", "list", "--limit", limit)
    failing("--db", library, "db", "search", "--query", "x", "--limit", limit)


def test_search_looks_at_the_name_and_ignores_unicode_forms(tmp_path, capsys):
    db = Database(str(tmp_path / "s.db"))
    for name in ("R\u00f6yksopp.mp3", "Ro\u0308yksopp live.mp3", "other.mp3"):
        db.insert(TrackMetadata(path=f"/mus/{name}", bpm=120.0, key="C", energy_profile=[], cue_points=[]))
    db.close()
    run("--db", str(tmp_path / "s.db"), "db", "search", "--query", "r\u00f6yksopp")
    assert "Found 2 matching" in capsys.readouterr().out
    run("--db", str(tmp_path / "s.db"), "db", "search", "--query", "mus")
    assert "Found 0 matching" in capsys.readouterr().out


def test_stats_and_filters_cope_with_tempo_zero(library, capsys):
    db = Database(library)
    db.insert(TrackMetadata(path="/zero.mp3", bpm=0.0, key="C", energy_profile=[], cue_points=[]))
    db.close()
    run("--db", library, "db", "stats")
    assert "BPM Range: 120.0 - 124.0" in capsys.readouterr().out
    run("--db", library, "db", "list", "--bpm-max", "0")
    assert "Found 1 tracks" in capsys.readouterr().out


def test_prune_refuses_when_most_files_are_gone(library, tmp_path, capsys):
    """An unmounted drive looks exactly like deleted files."""
    for i in range(3):
        (tmp_path / f"track{i}.mp3").unlink()
    failing("--db", library, "db", "prune")
    assert "--force" in capsys.readouterr().out
    run("--db", library, "db", "prune", "--force")
    assert "Removed 3 tracks" in capsys.readouterr().out


@pytest.mark.parametrize("output", ["/nonexistent/mix.mp3", "mix.opus", "track0.mp3"])
def test_bad_output_is_refused_before_rendering(library, engine, tmp_path, monkeypatch, output, capsys):
    monkeypatch.chdir(tmp_path)
    failing("--db", library, "spin", "--count", "3", "--output", output)
    assert not engine.called


def test_failed_render_is_reported_without_a_traceback(library, tmp_path, capsys):
    """The files of this library are not audio."""
    failing("--db", library, "spin", "--count", "2", "--output", str(tmp_path / "m.mp3"))
    assert "Error: none of the tracks can be decoded" in capsys.readouterr().out
    assert not (tmp_path / "m.mp3").exists()


def test_spin_prints_a_seed_that_repeats_the_mix(library, engine, capsys):
    import re
    run("--db", library, "spin", "--count", "3")
    seed = re.search(r"--seed (\d+)", capsys.readouterr().out).group(1)
    first = [t.path for t in engine.call_args.args[1]]
    for _ in range(3):
        run("--db", library, "spin", "--count", "3", "--seed", seed)
        assert [t.path for t in engine.call_args.args[1]] == first


@pytest.mark.parametrize("style", ["journey", "contextual"])
def test_style_reaches_the_selection(library, engine, style):
    with patch("autodj.cli.Spinner.from_database", side_effect=RuntimeError) as load:
        with pytest.raises(RuntimeError):
            run("--db", library, "spin", "--style", style)
    assert load.call_args.kwargs["style"].value == style


def test_spin_mentions_outdated_analysis(library, engine, capsys):
    run("--db", library, "spin", "--count", "2")
    assert "older version" in capsys.readouterr().out


def test_scan_names_the_provider(tmp_path, capsys):
    run("--db", str(tmp_path / "s.db"), "scan", "--dir", str(tmp_path), "--librosa")
    assert "librosa" in capsys.readouterr().out


def test_scan_reports_database_errors(tmp_path, capsys):
    import sqlite3
    with patch("autodj.cli.Scanner", autospec=True) as scanner:
        scanner.return_value.scan_directory.side_effect = sqlite3.OperationalError("database is locked")
        failing("--db", str(tmp_path / "s.db"), "scan", "--dir", str(tmp_path))
    assert "database is locked" in capsys.readouterr().out
