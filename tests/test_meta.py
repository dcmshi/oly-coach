from pathlib import Path

import pytest

from oly_coach.meta import LB_TO_KG, ClipMeta, parse_name
from oly_coach.types import LIFTS


@pytest.mark.parametrize(
    "name, lift, set_number, kg",
    [
        ("snatch set 3 @ 135lbs.mp4", "snatch", 3, 61.2),
        ("tempo clean + jerk set 1 @ 165.mp4", "clean_and_jerk", 1, 74.8),
        ("pause power snatch set 2 @ 95lbs.mp4", "snatch", 2, 43.1),
        ("power clean set 4 @ 170lbs.mp4", "clean", 4, 77.1),
        ("front squat set 8 @ 185lbs.mp4", "front_squat", 8, 83.9),
        ("back squat set 1 @ 255.mp4", "back_squat", 1, 115.7),
        ("pause jerk + jerk set 3 @ 155lbs.mp4", "jerk", 3, 70.3),
        ("clean pull to hip + clean ext set 2 @ 200lbs.mp4", None, 2, 90.7),
        ("snatch ext set 1.mp4", None, 1, None),
    ],
)
def test_parse_name(name, lift, set_number, kg):
    m = parse_name(name)
    assert m.recognised and m.lift == lift and m.set_number == set_number
    assert m.load_kg == (pytest.approx(kg, abs=0.1) if kg else None)


def test_parse_name_camera_file_is_unrecognised():
    assert not parse_name("PXL_20251017_005210921.TS.mp4").recognised


# ------------------------------------------------------------------ loads


@pytest.mark.parametrize(
    "name, kg, text",
    [
        ("snatch @ 60kg.mp4", 60.0, "60 kg"),
        ("snatch @ 60 kg.mp4", 60.0, "60 kg"),
        ("snatch @ 60kgs.mp4", 60.0, "60 kg"),
        ("snatch @ 60KG.mp4", 60.0, "60 kg"),
        ("snatch @ 62.5kg.mp4", 62.5, "62.5 kg"),
        ("snatch @ 135lb.mp4", 135 * LB_TO_KG, "135 lb"),
        ("snatch @ 135 lbs.mp4", 135 * LB_TO_KG, "135 lb"),
        ("snatch @ 135LBS.mp4", 135 * LB_TO_KG, "135 lb"),
        ("snatch @ 132.5lbs.mp4", 132.5 * LB_TO_KG, "132.5 lb"),
        ("snatch @135.mp4", 135 * LB_TO_KG, "135 lb"),  # no unit: pounds by default
        ("snatch@  135   lbs.mp4", 135 * LB_TO_KG, "135 lb"),
    ],
)
def test_load_units(name, kg, text):
    m = parse_name(name)
    assert m.load_kg == pytest.approx(kg)
    assert m.load_text == text


@pytest.mark.parametrize("unit, kg, text", [("kg", 100.0, "100 kg"), ("lb", 100 * LB_TO_KG, "100 lb")])
def test_default_unit_applies_only_when_the_name_gives_none(unit, kg, text):
    m = parse_name("back squat set 2 @ 100.mp4", unit=unit)
    assert m.load_kg == pytest.approx(kg) and m.load_text == text
    explicit = parse_name("back squat set 2 @ 100lbs.mp4", unit=unit)
    assert explicit.load_kg == pytest.approx(100 * LB_TO_KG) and explicit.load_text == "100 lb"


@pytest.mark.parametrize("name", ["snatch set 3.mp4", "snatch.mp4", "front squat set 2 heavy.mp4"])
def test_missing_load(name):
    m = parse_name(name)
    assert m.recognised and m.load_kg is None and m.load_text == ""


def test_a_number_without_an_at_sign_is_not_a_load():
    m = parse_name("snatch 135lbs set 2.mp4")
    assert m.lift == "snatch" and m.set_number == 2 and m.load_kg is None


# ------------------------------------------------------------------- sets


@pytest.mark.parametrize(
    "name, set_number",
    [
        ("snatch @ 135lbs.mp4", None),
        ("snatch.mp4", None),
        ("snatch set 12 @ 135lbs.mp4", 12),
        ("snatch set3 @ 135lbs.mp4", 3),
        ("snatch  set   4@135lbs.mp4", 4),
        ("Snatch SET 5.MP4", 5),
        ("snatch - set 6 - @ 60kg.mp4", 6),
        ("snatch @ 60kg set 7.mp4", 7),  # set after the load
    ],
)
def test_set_number(name, set_number):
    m = parse_name(name)
    assert m.lift == "snatch" and m.set_number == set_number


def test_the_word_reset_is_not_a_set_number():
    assert parse_name("snatch reset 2.mp4").set_number is None


# ---------------------------------------------------------- exercise names


@pytest.mark.parametrize(
    "name, lift",
    [
        ("snatch", "snatch"),
        ("Power Snatch", "snatch"),
        ("hang snatch", "snatch"),
        ("clean", "clean"),
        ("hang power clean", "clean"),
        ("clean + jerk", "clean_and_jerk"),
        ("clean+jerk", "clean_and_jerk"),
        ("clean and jerk", "clean_and_jerk"),
        ("clean & jerk", "clean_and_jerk"),
        ("clean  +  jerk", "clean_and_jerk"),
        ("jerk", "jerk"),
        ("split jerk", "jerk"),
        ("push press", "push_press"),
        ("front squat", "front_squat"),
        ("pause front squat", "front_squat"),
        ("back squat", "back_squat"),
        ("squat", "back_squat"),
        ("tempo squat", "back_squat"),
    ],
)
def test_supported_exercises(name, lift):
    m = parse_name(f"{name} set 1 @ 100lbs.mp4")
    assert m.recognised and m.lift == lift and m.lift in LIFTS
    assert m.exercise == name.lower()


@pytest.mark.parametrize(
    "name",
    ["snatch pull", "clean pull", "snatch ext", "clean extension", "snatch push press", "press in split",
     "snatch high pull", "clean pull + clean"],
)
def test_recognised_exercises_without_an_analysis(name):
    m = parse_name(f"{name} set 1 @ 100lbs.mp4")
    assert m.recognised and m.lift is None
    assert m.set_number == 1 and m.load_kg == pytest.approx(100 * LB_TO_KG)


@pytest.mark.parametrize(
    "name",
    ["PXL_20251017_005210921.TS.mp4", "IMG_1234.MOV", "VID-20250101-WA0003.mp4", "20251017_005210.mp4", "video.mp4",
     "deadlift set 2 @ 300lbs.mp4", "bench.mp4", "", ".mp4"],
)
def test_unrecognised_names(name):
    m = parse_name(name)
    assert isinstance(m, ClipMeta)
    assert not m.recognised and m.lift is None and m.modifiers == ()


def test_unrecognised_name_still_reports_set_and_load():
    m = parse_name("deadlift set 2 @ 300lbs.mp4")
    assert (m.exercise, m.set_number, m.load_text) == ("deadlift", 2, "300 lb")


@pytest.mark.parametrize(
    "name, modifiers",
    [
        ("snatch", ()),
        ("tempo clean + jerk", ("tempo",)),
        ("pause power snatch", ("pause", "power")),
        ("hang power clean", ("power", "hang")),
        ("below knee hang snatch", ("hang", "below knee")),
        ("push press", ("push press",)),
    ],
)
def test_modifiers(name, modifiers):
    assert parse_name(f"{name} set 1.mp4").modifiers == modifiers


# ------------------------------------------------------------ odd spellings


@pytest.mark.parametrize(
    "path",
    [
        "  snatch set 3 @ 135lbs  .mp4",
        "SNATCH SET 3 @ 135LBS.MP4",
        "snatch   set   3   @   135   lbs.mp4",
        "snatch-set 3-@135lbs.mov",
        "snatch set 3 @ 135lbs.final.mp4",
        "videos/week 2/snatch set 3 @ 135lbs.mp4",
        "snatch set 3 @ 135lbs",
    ],
)
def test_spacing_case_extension_and_folders_do_not_matter(path):
    m = parse_name(path)
    assert (m.lift, m.set_number) == ("snatch", 3)
    assert m.load_kg == pytest.approx(135 * LB_TO_KG)
    assert m.exercise == "snatch"


def test_accepts_path_objects_and_ignores_folder_names():
    m = parse_name(Path("clean sessions") / "set 9" / "back squat set 1 @ 100kg.mp4")
    assert (m.lift, m.set_number, m.load_kg) == ("back_squat", 1, 100.0)


def test_exercise_text_excludes_set_and_load():
    assert parse_name("tempo clean + jerk set 2 @ 165lbs.mp4").exercise == "tempo clean + jerk"
    assert parse_name("front squat @ 100kg set 2.mp4").exercise == "front squat"
