"""Scanner behaviour with bad files, interrupts and worker processes."""

import concurrent.futures
import os
import sys
import time
from unittest.mock import MagicMock

import pytest

from autodj.database import Database
from autodj.models import TrackMetadata
from autodj.scanner import Scanner
from tests.isolated_providers import FragileProvider


def fake_metadata(path):
    return TrackMetadata(path=path, bpm=120.0, key="C", energy_profile=[0.1], cue_points=[0.0])


@pytest.fixture
def db(tmp_path):
    database = Database(str(tmp_path / "scan.db"))
    yield database
    database.close()


@pytest.fixture
def music(tmp_path):
    folder = tmp_path / "music"
    folder.mkdir()
    return folder


def add(folder, *names):
    for name in names:
        (folder / name).write_text(name)


def provider(analyze=fake_metadata):
    p = MagicMock()
    p.isolated = False
    p.analyzer = "test-1"
    p.accepts.side_effect = lambda analyzer: analyzer == "test-1"
    p.analyze.side_effect = analyze
    return p


def test_options_are_keyword_only(music):
    with pytest.raises(TypeError):
        Scanner(provider=provider()).scan_directory(str(music), "out.json")


@pytest.mark.parametrize("force", [False, True])
def test_unreadable_file_does_not_stop_the_scan(music, db, force, capsys):
    add(music, "a.mp3", "b.mp3")
    (music / "dangling.mp3").symlink_to("/nowhere.mp3")
    Scanner(provider=provider(), database=db).scan_directory(str(music), force_reanalyze=force)
    assert db.count() == 2
    assert "dangling.mp3" in capsys.readouterr().out


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs byte file names")
def test_undecodable_name_does_not_stop_the_scan(music, db):
    add(music, "a.mp3")
    with open(os.fsencode(str(music)) + b"/bad\xff.mp3", "wb") as f:
        f.write(b"x")
    Scanner(provider=provider(), database=db).scan_directory(str(music))
    assert db.count() == 1


def test_two_spellings_of_a_folder_give_one_row(music, db, monkeypatch):
    add(music, "a.mp3")
    monkeypatch.chdir(music.parent)
    scanner = Scanner(provider=provider(), database=db)
    scanner.scan_directory("music")
    scanner.scan_directory(str(music))
    assert [t["path"] for t in db.get_all()] == [str(music / "a.mp3")]


def test_interrupt_stops_queued_work_and_keeps_finished_results(music, db, monkeypatch):
    add(music, *[f"{i:03d}.mp3" for i in range(60)])
    analyzed = []

    def analyze(path):
        time.sleep(0.01)
        analyzed.append(path)
        return fake_metadata(path)

    real = concurrent.futures.as_completed

    def interrupted(futures, *args, **kw):
        for i, future in enumerate(real(futures, *args, **kw)):
            if i == 3:
                raise KeyboardInterrupt
            yield future

    monkeypatch.setattr(concurrent.futures, "as_completed", interrupted)
    with pytest.raises(KeyboardInterrupt):
        Scanner(provider=provider(analyze), database=db).scan_directory(str(music), num_threads=2)
    assert len(analyzed) < 30
    assert db.count() == len(analyzed)


def test_crashing_and_hanging_files_do_not_stop_the_scan(music, db, capsys):
    add(music, "a.mp3", "b.mp3", "c.mp3", "hang.mp3", "raise.mp3", "segfault.mp3")
    scanner = Scanner(provider=FragileProvider(), database=db, timeout=3)
    scanner.scan_directory(str(music), num_threads=2)
    assert sorted(t["filename"] for t in db.get_all()) == ["a.mp3", "b.mp3", "c.mp3"]
    out = capsys.readouterr().out
    assert "segfault.mp3" in out and "hang.mp3" in out and "cannot decode" in out


def test_thread_count_in_message_is_the_real_one(music, db, capsys):
    add(music, "a.mp3")
    Scanner(provider=provider(), database=db).scan_directory(str(music), num_threads=3, force_reanalyze=True)
    assert "3 workers" in capsys.readouterr().out


def test_essentia_is_isolated():
    from autodj.providers.essentia_provider import EssentiaFeatureProvider
    assert EssentiaFeatureProvider.isolated


def test_old_analysis_is_replaced(music, db):
    add(music, "a.mp3")
    old, new = provider(), provider()
    Scanner(provider=old, database=db).scan_directory(str(music))
    new.analyzer = "test-2"
    new.accepts.side_effect = lambda analyzer: analyzer == "test-2"
    Scanner(provider=new, database=db).scan_directory(str(music))
    assert new.analyze.call_count == 1
    assert db.load_tracks()[0].analyzer == "test-2"


def test_failures_are_summed_up_and_not_repeated(music, db, capsys):
    add(music, "a.mp3", "bad.mp3")

    def analyze(path):
        if "bad" in path:
            raise ValueError("broken file")
        return fake_metadata(path)

    p = provider(analyze)
    scanner = Scanner(provider=p, database=db)
    scanner.scan_directory(str(music))
    assert "1 analyzed, 1 failed" in capsys.readouterr().out
    scanner.scan_directory(str(music))
    assert p.analyze.call_count == 2
    assert "1 failed earlier" in capsys.readouterr().out
    scanner.scan_directory(str(music), force_reanalyze=True)
    assert p.analyze.call_count == 4


def test_database_errors_stop_the_scan(music, db, monkeypatch):
    import sqlite3
    add(music, *[f"{i}.mp3" for i in range(30)])
    p = provider(lambda path: time.sleep(0.01) or fake_metadata(path))
    monkeypatch.setattr(db, "insert", MagicMock(side_effect=sqlite3.OperationalError("database is locked")))
    with pytest.raises(sqlite3.OperationalError):
        Scanner(provider=p, database=db).scan_directory(str(music), num_threads=2)
    assert p.analyze.call_count < 15


def test_mac_resource_files_are_ignored(music):
    add(music, "a.mp3", "._a.mp3")
    assert [os.path.basename(f) for f in Scanner(provider=provider()).find_audio_files(str(music))] == ["a.mp3"]


def test_linked_folders_are_searched_once(music, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    add(other, "b.mp3")
    (music / "link").symlink_to(other)
    (music / "again").symlink_to(other)
    (music / "loop").symlink_to(music)
    assert Scanner(provider=provider()).find_audio_files(str(music)) == [str(other / "b.mp3")]


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads everything")
def test_unreadable_folders_are_reported(music, capsys):
    (music / "secret").mkdir(mode=0)
    Scanner(provider=provider()).find_audio_files(str(music))
    assert "secret" in capsys.readouterr().out


def test_scripts_without_a_main_guard_get_a_hint(music, monkeypatch):
    """Spawned workers import the calling script, which must not scan again."""
    import multiprocessing
    add(music, "a.mp3")
    monkeypatch.setattr(multiprocessing.current_process(), "_inheriting", True, raising=False)
    with pytest.raises(RuntimeError, match="__main__"):
        Scanner(provider=FragileProvider()).scan_directory(str(music))


def test_worker_that_cannot_start_costs_one_file(monkeypatch):
    from autodj.isolation import AnalysisError, IsolatedProvider
    worker = IsolatedProvider(FragileProvider, 10)
    process_class = worker._context.Process
    real = process_class.start
    calls = []

    def start(self):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("out of processes")
        return real(self)

    monkeypatch.setattr(process_class, "start", start)
    try:
        with pytest.raises(AnalysisError, match="out of processes"):
            worker.analyze("a.mp3")
        assert worker.analyze("b.mp3").bpm == 120.0
    finally:
        worker.close()


def test_worker_that_died_between_files_is_replaced():
    from autodj.isolation import IsolatedProvider
    worker = IsolatedProvider(FragileProvider, 10)
    try:
        worker.analyze("a.mp3")
        worker._process.kill()
        worker._process.join()
        assert worker.analyze("b.mp3").bpm == 120.0
    finally:
        worker.close()


def test_worker_ends_itself_when_the_scan_is_gone():
    """The parent cannot stop a hung worker once it has been killed itself."""
    from autodj.isolation import IsolatedProvider
    worker = IsolatedProvider(FragileProvider, 0.5)
    worker._grace = 0.5
    worker._start()
    process = worker._process
    worker._conn.send("hang.mp3")
    process.join(10)
    assert process.exitcode is not None
    worker.close()


def test_second_interrupt_stops_running_files(music, db, monkeypatch):
    add(music, "hang1.mp3", "hang2.mp3")
    scanner = Scanner(provider=FragileProvider(), database=db, timeout=60)
    monkeypatch.setattr(scanner, "_finish_running", MagicMock(side_effect=KeyboardInterrupt))

    def interrupted(futures):
        time.sleep(1)
        raise KeyboardInterrupt
        yield

    monkeypatch.setattr(concurrent.futures, "as_completed", interrupted)
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        scanner.scan_directory(str(music), num_threads=2)
    assert time.monotonic() - started < 15


def test_a_missing_worker_is_not_held_against_the_file(music, db, monkeypatch):
    from autodj.isolation import IsolatedProvider, WorkerError
    add(music, "a.mp3")
    monkeypatch.setattr(IsolatedProvider, "analyze", MagicMock(side_effect=WorkerError("no memory")))
    Scanner(provider=FragileProvider(), database=db).scan_directory(str(music))
    monkeypatch.undo()
    Scanner(provider=FragileProvider(), database=db).scan_directory(str(music))
    assert db.count() == 1


@pytest.mark.skipif(sys.platform == "win32", reason="no core dumps")
def test_crashing_workers_leave_no_core_dumps():
    from autodj.isolation import IsolatedProvider
    worker = IsolatedProvider(FragileProvider, 10)
    try:
        assert worker.analyze("corelimit.mp3").bpm == 0
    finally:
        worker.close()
