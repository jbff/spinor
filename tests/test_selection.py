"""Track selection behaviour."""

import random
from collections import Counter

import pytest

from autodj.database import Database
from autodj.models import MixStyle, TrackMetadata
from autodj.spinner import MAX_TEMPO_CHANGE, Spinner, song_title


def track(path, bpm=128.0, key="Am", energy=0.5, **kw):
    kw.setdefault("key_confidence", 0.9)
    kw.setdefault("bpm_confidence", 0.9)
    return TrackMetadata(path=path, bpm=bpm, key=key, energy_profile=[], cue_points=[], energy=energy, **kw)


def energy(t):
    return t.energy


@pytest.mark.parametrize("bad", ["metadata.json", ["a.mp3", "b.mp3"]])
def test_constructor_rejects_anything_but_tracks(bad):
    with pytest.raises(TypeError):
        Spinner(bad)


def test_style_none_means_contextual_and_strings_are_converted():
    tracks = [track("a"), track("b")]
    assert Spinner(tracks, style=None).style is MixStyle.CONTEXTUAL
    spinner = Spinner(tracks, style="contextual")
    assert spinner.style is MixStyle.CONTEXTUAL
    assert len(spinner.create_sequence(None, 2, verbose=True)) == 2


def test_create_sequence_rejects_positional_style():
    with pytest.raises(TypeError):
        Spinner([track("a")]).create_sequence(None, 1, MixStyle.CONTEXTUAL)


def test_create_sequence_is_silent_by_default(capsys):
    Spinner([track("a"), track("b")]).create_sequence(None, 2)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("count", [0, -3])
def test_nonpositive_count_gives_no_tracks(count):
    assert Spinner([track("a")]).create_sequence(None, count) == []


def test_tempo_window_is_measured_from_the_opening_track():
    """Each step may not add another 5%: the engine stretches to the first BPM."""
    tracks = [track(f"t{i}", bpm=100 * 1.04 ** i) for i in range(8)]
    tracks += [track(f"near{i}", bpm=100 + i) for i in range(1, 5)]
    sequence = Spinner(tracks, style="contextual").create_sequence("t0", 6)
    assert len(sequence) == 6
    assert max(abs(t.bpm / 100 - 1) for t in sequence) <= MAX_TEMPO_CHANGE


def test_tempo_fallback_takes_the_nearest_tempo():
    tracks = [track("start", bpm=100), track("far", bpm=165, energy=0.55), track("near", bpm=112, energy=0.1)]
    sequence = Spinner(tracks, style="contextual").create_sequence("start", 2)
    assert sequence[1].path == "near"


def test_opener_has_enough_tracks_near_its_tempo():
    tracks = [track("loner", bpm=170, energy=0.01)]
    tracks += [track(f"t{i}", bpm=125 + i * 0.1, energy=0.2 + i * 0.05) for i in range(6)]
    assert Spinner(tracks).create_sequence(None, 5)[0].path != "loner"


def test_journey_peaks_in_the_middle_and_winds_down():
    """Energies are raw RMS values, which stay far below 1."""
    tracks = [track(f"t{i:02d}", energy=0.05 + i * 0.01) for i in range(36)]
    sequence = Spinner(tracks, style="journey").create_sequence(None, 10)
    energies = [energy(t) for t in sequence]
    peak = energies.index(max(energies))
    assert 3 <= peak <= 7
    assert energies[0] < energies[peak] - 0.1
    assert energies[-1] < energies[peak] - 0.1


def test_journey_arc_survives_the_key_fallback():
    """Same arc when no track is harmonically compatible."""
    keys = ["C", "F#"]
    tracks = [track(f"t{i:02d}", key=keys[i % 2], energy=0.05 + i * 0.01) for i in range(36)]
    spinner = Spinner(tracks, style="journey")
    current = track("x", key="D#m", energy=0.2)
    high = spinner.pick_next_track(current, position=0.69)
    low = spinner.pick_next_track(current, position=0.0)
    assert energy(high) > energy(low) + 0.1


def test_contextual_opener_is_medium_for_this_library():
    tracks = [track(f"t{i}", energy=e) for i, e in enumerate([0.05, 0.1, 0.15, 0.2, 0.4])]
    assert energy(Spinner(tracks, style="contextual").create_sequence(None, 1)[0]) == 0.15


def test_log_marks_the_pick_and_limits_candidates(capsys):
    tracks = [track(f"t{i:02d}", key="A", key_mode="minor") for i in range(40)]
    sequence = Spinner(tracks, style="contextual").create_sequence(None, 2, verbose=True)
    out = capsys.readouterr().out
    assert f"Picked: {sequence[1].path}" in out
    assert len(out.splitlines()) < 25
    assert "Key: Am" in out


def test_log_separates_unchecked_keys(capsys):
    tracks = [track("a"), track("ok"), track("unsure", key="C#", key_confidence=0.2)]
    Spinner(tracks, style="contextual").create_sequence("a", 2, verbose=True)
    assert "1 in a compatible key, 1 with an uncertain key" in capsys.readouterr().out


def test_log_explains_fallback_candidates(capsys):
    tracks = [track("a"), track("b", key="C#")]
    Spinner(tracks, style="contextual").create_sequence("a", 2, verbose=True)
    out = capsys.readouterr().out
    assert "any key" in out
    assert "Score:" in out


def test_log_says_when_the_library_is_used_up(capsys):
    Spinner([track("a"), track("b")]).create_sequence(None, 4, verbose=True)
    out = capsys.readouterr().out
    assert "used up" in out
    assert "random" not in out.lower()


def make_db(tmp_path, *tracks):
    db = Database(str(tmp_path / "t.db"))
    for t in tracks:
        db.insert(t)
    return db


def test_tracks_without_bpm_are_skipped_with_a_message(tmp_path, capsys):
    db = make_db(tmp_path, track("/a"), track("/b", bpm=0.0))
    assert [t.path for t in Spinner.from_database(db).tracks] == ["/a"]
    assert "Skipping 1 track" in capsys.readouterr().out


def test_missing_files_can_be_skipped(tmp_path, capsys):
    real = tmp_path / "real.mp3"
    real.write_text("x")
    db = make_db(tmp_path, track(str(real)), track("/gone.mp3"))
    assert [t.path for t in Spinner.from_database(db, skip_missing=True).tracks] == [str(real)]
    assert "/gone.mp3" in capsys.readouterr().out


def test_two_spellings_of_one_path_load_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    db = make_db(tmp_path, track(str(tmp_path / "a.wav")), track("a.wav"))
    assert len(Spinner.from_database(db).tracks) == 1


def test_journey_opener_fits_the_start_of_the_arc():
    """Not the quietest track, which may be an a cappella."""
    tracks = [track(f"t{i}", energy=e) for i, e in enumerate([0.0, 0.1, 0.3, 0.6, 0.8, 1.0])]
    assert Spinner(tracks, style="journey").pick_first_track(3).energy in (0.3, 0.1)
    assert Spinner(tracks, style="journey").pick_first_track(3).energy != 0.0


def test_opener_has_a_certain_tempo():
    tracks = [track("unsure", energy=0.3, bpm_confidence=0.1)] + [track(f"t{i}", energy=0.35 + i / 10) for i in range(6)]
    assert Spinner(tracks).pick_first_track(4).path != "unsure"
    assert Spinner(tracks[:1]).pick_first_track(1).path == "unsure"


def test_an_uncertain_tempo_is_no_reason_to_stretch_further():
    tracks = [track("a", bpm=100), track("b", bpm=101, bpm_confidence=0.1, energy=0.5),
              track("far", bpm=107.5, energy=0.5), track("near", bpm=102, energy=0.9)]
    sequence = Spinner(tracks, style="contextual").create_sequence("a", 3)
    assert {t.path for t in sequence} == {"a", "b", "near"}


def test_smaller_tempo_changes_and_closer_keys_are_preferred():
    tracks = [track("a"), track("stretched", bpm=133), track("same", bpm=128.1)]
    assert Spinner(tracks, style="contextual").create_sequence("a", 2)[1].path == "same"
    tracks = [track("a", key_confidence=0.7), track("distant", key="Bm", key_confidence=0.7), track("close", key="Em", key_confidence=0.7)]
    assert Spinner(tracks, style="contextual").create_sequence("a", 2)[1].path == "close"


def test_half_tempo_counts_as_the_same_tempo():
    tracks = [track("a", bpm=70), track("double", bpm=140.5), track("other", bpm=85)]
    assert Spinner(tracks, style="contextual").create_sequence("a", 2)[1].path == "double"


def test_tempo_goes_before_key_when_nothing_fits():
    tracks = [track("a", bpm=100), track("near", bpm=112, key="C#"), track("far", bpm=135)]
    assert Spinner(tracks, style="contextual").create_sequence("a", 2)[1].path == "near"


@pytest.mark.parametrize("a,b", [
    ("08 Sexual (KLM dub).mp3", "09 Sexual (KLM vocal mix).mp3"),
    ("Delirium - Silence (Etnia Remix).mp3", "03 - Delirium - Silence [Radio Edit].flac"),
    ("1-05 Free - Live Mix.mp3", "Free.mp3"),
])
def test_versions_of_a_song_share_a_title(a, b):
    assert song_title("/x/" + a) == song_title("/y/" + b)


@pytest.mark.parametrize("a,b", [
    ("01 Free.mp3", "02 Rent.mp3"), ("99 Problems.mp3", "Problems.mp3"), ("1999.mp3", "2000.mp3"),
    ("(Intro).mp3", "(Outro).mp3"),
])
def test_different_songs_have_different_titles(a, b):
    assert song_title(a) != song_title(b)


def test_a_song_is_not_repeated_in_another_version():
    tracks = [track(f"0{i} Sexual (mix {i}).mp3") for i in range(1, 6)]
    tracks += [track(f"Other{c}.mp3", energy=0.9) for c in "abc"]
    titles = Counter(song_title(t.path) for t in Spinner(tracks, style="contextual").create_sequence(None, 4))
    assert max(titles.values()) == 1


def test_versions_are_used_when_nothing_else_is_left():
    tracks = [track(f"0{i} Sexual (mix {i}).mp3") for i in range(1, 4)]
    assert len(Spinner(tracks).create_sequence(None, 3)) == 3


def test_contextual_energy_stays_level():
    tracks = [track(f"t{i:03d}", energy=i / 100) for i in range(100)]
    sequence = Spinner(tracks, style="contextual").create_sequence(None, 20)
    energies = [energy(t) for t in sequence]
    assert max(energies) - min(energies) < 0.35
    assert abs(sum(energies[-5:]) / 5 - energies[0]) < 0.2


def test_danceability_counts_on_the_scale_of_the_library():
    tracks = [track(f"t{i}", danceability=1.0 + i * 0.1) for i in range(9)]
    spinner = Spinner(tracks)
    assert spinner._score_danceability(tracks[0], tracks[8]) < 0.2


def test_arc_fits_the_tracks_that_exist():
    tracks = [track(f"t{i:02d}", energy=i / 20) for i in range(20)]
    sequence = Spinner(tracks, style="journey").create_sequence(None, 100)
    energies = [energy(t) for t in sequence]
    assert len(sequence) == 20
    assert max(energies[6:15]) == max(energies)


def test_random_choice_varies_the_mix_and_a_seed_repeats_it():
    tracks = [track(f"t{i:03d}", energy=i / 60, bpm=126 + i % 5) for i in range(60)]

    def paths(seed):
        return [t.path for t in Spinner(tracks, rng=random.Random(seed)).create_sequence(None, 8)]

    assert paths(1) == paths(1)
    assert len({tuple(paths(seed)) for seed in range(8)}) > 5


def test_next_track_is_never_the_current_one():
    tracks = [track("a"), track("b", energy=0.1)]
    assert Spinner(tracks).pick_next_track(tracks[0]).path == "b"
    assert Spinner(tracks[:1]).pick_next_track(tracks[0]) is None


def test_very_long_files_are_left_out(tmp_path, capsys):
    db = make_db(tmp_path, track("/a", duration=300.0), track("/set", duration=3600.0), track("/old"))
    assert [t.path for t in Spinner.from_database(db, max_minutes=15).tracks] == ["/a", "/old"]
    assert "longer than 15 minutes" in capsys.readouterr().out


def test_linked_path_finds_the_track(tmp_path):
    real = tmp_path / "real.mp3"
    real.write_text("x")
    (tmp_path / "link.mp3").symlink_to(real)
    assert Spinner([track(str(real))]).find_track(str(tmp_path / "link.mp3")).path == str(real)
