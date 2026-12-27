import base64
import json

import pytest

from oly_coach import cli, review

ANALYSIS = {
    "lift": "clean", "fps": 30.0, "m_per_px": 0.002, "facing": 1,
    "notes": ["From the file name: power clean, set 2, 170 lb (77.1 kg).", "Camera is about 50° off side-on."],
    "reps": [{"index": 1, "start": 100, "end": 160, "events": {"liftoff": 100, "catch": 140}, "metrics": {"x": 1.0},
              "findings": []},
             {"index": 2, "start": 300, "end": 380, "events": {"liftoff": 300, "catch": 350}, "metrics": {},
              "findings": []}],
}
AGREES = {"lift_seen": "clean", "lift_agrees": True, "missed_lifts": 0, "missed_where": "", "concerns": [],
          "summary": "Two cleans, both boxed.",
          "reps": [{"index": 1, "real": True, "events_ok": True, "comment": ""},
                   {"index": 2, "real": True, "events_ok": True, "comment": ""}]}
OBJECTS = AGREES | {"lift_seen": "jerk", "lift_agrees": False, "missed_lifts": 1, "missed_where": "around frame 600",
                    "concerns": ["bar dot sits on the rack in r2"], "summary": "Rep 1 is the lifter walking in.",
                    "reps": [{"index": 1, "real": False, "events_ok": False, "comment": "walking | no bar"},
                             {"index": 2, "real": True, "events_ok": False, "comment": "catch frame is mid-pull"}]}


def answer(verdict, fenced=False, usage=None) -> bytes:
    text = json.dumps(verdict)
    return json.dumps({"choices": [{"message": {"content": f"```json\n{text}\n```" if fenced else text}}],
                       "usage": usage or {"prompt_tokens": 3000, "completion_tokens": 200}}).encode()


@pytest.fixture
def run_dir(tmp_path):
    (tmp_path / "keyframes.jpg").write_bytes(b"\xff\xd8 not really a jpeg")
    (tmp_path / "analysis.json").write_text(json.dumps(ANALYSIS), encoding="utf-8")
    return tmp_path


class Fake:
    def __init__(self, raw: bytes):
        self.raw, self.calls = raw, []

    def __call__(self, url, headers, body):
        self.calls.append((url, headers, json.loads(body)))
        return self.raw


def test_request_carries_the_sheet_the_events_and_a_strict_schema():
    req = review.build_request(b"sheet-bytes", ANALYSIS, "some/model")
    assert req["model"] == "some/model" and "temperature" not in req  # current models refuse sampling settings
    assert req["response_format"]["json_schema"]["strict"] is True
    assert req["provider"] == {"require_parameters": True}
    text, image = req["messages"][1]["content"]
    assert image["image_url"]["url"] == "data:image/jpeg;base64," + base64.b64encode(b"sheet-bytes").decode()
    sent = json.loads(text["text"].split("\n", 1)[1])
    assert sent["lift"] == "clean" and [r["events"] for r in sent["reps"]] == [r["events"] for r in ANALYSIS["reps"]]


def test_nothing_that_names_the_clip_or_the_load_is_sent():
    """File names, paths and the load parsed from the name stay on this machine."""
    sent = review.facts(ANALYSIS)
    assert set(sent) == {"lift", "fps", "notes", "reps"}
    assert sent["notes"] == ["Camera is about 50° off side-on."]
    assert all(set(r) == {"index", "start_frame", "end_frame", "events"} for r in sent["reps"])
    assert "170" not in json.dumps(review.build_request(b"x", ANALYSIS, "m"))


def test_schema_is_closed_and_every_field_is_required():
    assert review.SCHEMA["additionalProperties"] is False
    assert set(review.SCHEMA["required"]) == set(review.SCHEMA["properties"])
    rep = review.SCHEMA["properties"]["reps"]["items"]
    assert rep["additionalProperties"] is False and set(rep["required"]) == set(rep["properties"])


@pytest.mark.parametrize("fenced", [False, True])
def test_review_run_writes_json_and_markdown(run_dir, fenced):
    post = Fake(answer(AGREES, fenced))
    path = review.review_run(run_dir, model="some/model", key="sk-test", post=post)
    (url, headers, body), = post.calls
    assert url == review.URL and headers["Authorization"] == "Bearer sk-test" and body["model"] == "some/model"
    assert set(headers) == {"Authorization", "Content-Type"}  # nothing identifying the project or user
    saved = json.loads((run_dir / "review.json").read_text(encoding="utf-8"))
    assert saved["model"] == "some/model" and saved["review"] == AGREES and saved["usage"]["prompt_tokens"] == 3000
    md = path.read_text(encoding="utf-8")
    assert path.name == "review.md" and "agrees with the analysis" in md and "| 2 | yes | ok |" in md


def test_markdown_spells_out_disagreement():
    assert review.problems(AGREES) == []
    assert review.problems(OBJECTS) == ["lift looks like jerk", "rep 1 is not a lift", "rep 2 events off", "1 lift missed"]
    md = review.to_markdown(OBJECTS, ANALYSIS, "m")
    assert "disagrees: lift looks like jerk; rep 1 is not a lift" in md
    assert "| 1 | NO | OFF | walking / no bar |" in md  # a pipe in a comment must not break the table
    assert "**Missed lifts:** 1 (around frame 600)" in md and "- bar dot sits on the rack in r2" in md


def test_model_and_key_come_from_the_environment(run_dir, monkeypatch):
    monkeypatch.setenv(review.KEY_ENV, "sk-env")
    monkeypatch.setenv(review.MODEL_ENV, "env/model")
    post = Fake(answer(AGREES))
    review.review_run(run_dir, post=post)
    assert post.calls[0][1]["Authorization"] == "Bearer sk-env" and post.calls[0][2]["model"] == "env/model"
    monkeypatch.delenv(review.MODEL_ENV)
    review.review_run(run_dir, post=post)
    assert post.calls[1][2]["model"] == review.DEFAULT_MODEL


def test_no_key_means_no_request(run_dir, monkeypatch):
    monkeypatch.delenv(review.KEY_ENV, raising=False)
    post = Fake(answer(AGREES))
    with pytest.raises(review.ReviewError, match="OPENROUTER_API_KEY"):
        review.review_run(run_dir, post=post)
    assert post.calls == [] and not (run_dir / "review.json").exists()


def test_run_without_a_sheet_is_refused(tmp_path):
    with pytest.raises(review.ReviewError, match=r"no keyframes\.jpg"):
        review.review_run(tmp_path, key="k", post=Fake(answer(AGREES)))


@pytest.mark.parametrize("raw, message", [
    (b"<html>bad gateway</html>", "not JSON"),
    (json.dumps({"error": {"message": "model not found"}}).encode(), "model not found"),
    (json.dumps({"choices": []}).encode(), "no message"),
    (json.dumps({"choices": [{"message": {"content": "I cannot see the image."}}]}).encode(), "expected shape"),
    (json.dumps({"choices": [{"message": {"content": json.dumps({"summary": "fine"})}}]}).encode(), "expected shape"),
])
def test_bad_answers_raise_and_write_nothing(run_dir, raw, message):
    with pytest.raises(review.ReviewError, match=message):
        review.review_run(run_dir, key="k", post=Fake(raw))
    assert not (run_dir / "review.json").exists() and not (run_dir / "review.md").exists()


def test_content_returned_as_parts_is_joined():
    raw = json.dumps({"choices": [{"message": {"content": [{"type": "text", "text": json.dumps(AGREES)}]}}]}).encode()
    assert review.parse(raw) == (AGREES, {})


# ------------------------------------------------------------------ command line


@pytest.fixture
def posted(monkeypatch):
    """Route the CLI's review through a fake; returns it so the test can choose the answer and see the calls."""
    fake = Fake(answer(OBJECTS))
    monkeypatch.setattr(review, "_http", fake)
    monkeypatch.setenv(review.KEY_ENV, "sk-test")
    monkeypatch.delenv(review.MODEL_ENV, raising=False)
    return fake


def test_review_command_on_one_run(run_dir, posted, capsys):
    assert cli.main(["review", str(run_dir), "--model", "pick/me"]) == 0
    assert posted.calls[0][2]["model"] == "pick/me"
    assert "review: disagrees (lift looks like jerk; rep 1 is not a lift" in capsys.readouterr().out
    assert cli.main(["review", str(run_dir)]) == 0  # already reviewed: no second request
    assert len(posted.calls) == 1 and "already reviewed" in capsys.readouterr().out
    assert cli.main(["review", str(run_dir), "--again"]) == 0 and len(posted.calls) == 2


def test_review_command_walks_a_folder_of_runs(run_dir, posted, tmp_path_factory):
    root = tmp_path_factory.mktemp("session")
    for name in ("a", "b"):
        (root / name).mkdir()
        for f in ("keyframes.jpg", "analysis.json"):
            (root / name / f).write_bytes((run_dir / f).read_bytes())
    assert cli.main(["review", str(root)]) == 0
    assert len(posted.calls) == 2 and (root / "a" / "review.md").exists() and (root / "b" / "review.md").exists()


def test_review_command_with_nothing_to_review(tmp_path, posted, capsys):
    assert cli.main(["review", str(tmp_path)]) == 1
    assert "no analysed runs" in capsys.readouterr().out and posted.calls == []


def test_failed_review_is_reported_not_raised(run_dir, monkeypatch, capsys):
    monkeypatch.delenv(review.KEY_ENV, raising=False)
    assert cli.main(["review", str(run_dir)]) == 1
    assert "review skipped: set OPENROUTER_API_KEY" in capsys.readouterr().out


def test_key_from_a_dot_env_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    assert review.key_from_file(env) is None  # no file
    env.write_text("# comment\nOTHER=1\nOPENROUTER_API_KEY=\n", encoding="utf-8")
    assert review.key_from_file(env) is None  # left empty
    env.write_text("OTHER=1\nexport OPENROUTER_API_KEY = 'sk-or-abc' \n", encoding="utf-8")
    assert review.key_from_file(env) == "sk-or-abc"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(review, "ENV_FILE", ".env")
    assert review.key_from_file() == "sk-or-abc"  # looked for in the folder the command is run from
