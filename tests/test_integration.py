"""The whole program: scan real files, choose tracks, render a mix."""

import sys
from unittest.mock import patch

import pytest
import soundfile as sf

from autodj.cli import main
from autodj.database import Database
from tests.synth import song, write

CLUB = [(8, "kh"), (12, "khbp"), (4, "p"), (12, "khbp"), (8, "kh")]


def run(*argv):
    with patch.object(sys, "argv", ["autodj", *argv]):
        main()


@pytest.mark.parametrize("options", [[], ["--librosa"]])
def test_scan_then_spin(tmp_path, capsys, options):
    music = tmp_path / "music"
    music.mkdir()
    for i, bpm in enumerate((126.0, 127.0, 128.0)):
        write(music / f"song{i}.wav", song(CLUB, bpm, offset=0.1 * i, pitch=220 * (1 + i / 12)))
    (music / "damaged.mp3").write_bytes(b"nothing")
    db, out = str(tmp_path / "m.db"), str(tmp_path / "mix.mp3")

    run("--db", db, "scan", "--dir", str(music), "--threads", "3", *options)
    assert "3 analyzed, 1 failed" in capsys.readouterr().out
    stored = Database(db)
    assert sorted(round(t.bpm, 1) for t in stored.load_tracks()) == [126.0, 127.0, 128.0]
    stored.close()

    run("--db", db, "scan", "--dir", str(music), *options)
    assert "0 need analysis" in capsys.readouterr().out

    run("--db", db, "spin", "--count", "3", "--output", out)
    text = capsys.readouterr().out
    assert "older version" not in text
    length = 44 * 4 * 60 / 127
    assert 2 * length < sf.info(out).duration < 3 * length
