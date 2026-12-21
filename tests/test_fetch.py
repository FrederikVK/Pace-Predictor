import datetime as dt
import json

import pytest

from data import config, fetch


def test_wellness_plan_resumes_with_refetch_overlap(monkeypatch):
    monkeypatch.setattr(config, "WELLNESS_START_DATE", "2025-01-01")
    monkeypatch.setattr(config, "WELLNESS_REFETCH_DAYS", 3)
    today = dt.date(2025, 1, 20)
    plan = fetch.wellness_plan({"stats": "2025-01-15"}, today)
    stats_days = [name for ep, name, _ in plan if ep == "stats"]
    assert stats_days[0] == "2025-01-12"
    assert stats_days[-1] == "2025-01-20"


def test_wellness_plan_starts_from_configured_date(monkeypatch):
    monkeypatch.setattr(config, "WELLNESS_START_DATE", "2025-01-01")
    plan = fetch.wellness_plan({}, dt.date(2025, 1, 3))
    assert [n for ep, n, _ in plan if ep == "stats"] == [
        "2025-01-01",
        "2025-01-02",
        "2025-01-03",
    ]
    assert len([1 for ep, *_ in plan if ep == "race_predictions"]) == 1


def test_last_fetch_only_moves_forward(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LAST_FETCH_FILE", tmp_path / "last_fetch.txt")
    monkeypatch.setattr(fetch, "list_activities_since", lambda client, since: [])
    later = dt.datetime(2025, 10, 31, 12, 0)
    fetch.write_last_fetch(later)
    fetch.fetch_activities(client=None, since=dt.datetime(2023, 1, 1))
    assert fetch.read_last_fetch() == later


class _WeatherClient:
    def __init__(self, answers):
        self.answers, self.asked = answers, []

    def get_activity_weather(self, activity_id):
        self.asked.append(int(activity_id))
        return self.answers.get(int(activity_id), {})


def test_weather_is_fetched_once_and_for_runs_only(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    monkeypatch.setattr(fetch, "_pause", lambda: None)
    for activity_id, sport, start in [
        (1, "running", "2025-01-01 10:00:00"),
        (2, "cycling", "2025-01-02 10:00:00"),
        (3, "running", "2025-01-03 10:00:00"),  # old, no weather
        (4, "track_running", "2025-01-19 10:00:00"),  # recent, no weather yet
    ]:
        d = tmp_path / str(activity_id)
        d.mkdir()
        meta = {"activityType": {"typeKey": sport}, "startTimeGMT": start}
        (d / f"{activity_id}_metadata.json").write_text(json.dumps(meta))
    client = _WeatherClient({1: {"temp": 50}})
    now = dt.datetime(2025, 1, 20)
    fetch.fetch_weather(client, now=now)
    assert client.asked == [4, 3, 1]  # newest first
    assert json.loads(fetch.weather_path(1).read_text()) == {"temp": 50}
    client.asked.clear()
    fetch.fetch_weather(client, now=now)
    assert client.asked == [4]


@pytest.mark.parametrize("msg", ["HTTP error: API Error 404", "client error (404): x"])
def test_missing_weather_is_empty_but_other_errors_raise(msg):
    class Client:
        def __init__(self, msg):
            self.msg = msg

        def get_activity_weather(self, _):
            raise ConnectionError(self.msg)

    assert fetch.get_weather(Client(msg), 1) == {}
    with pytest.raises(ConnectionError):
        fetch.get_weather(Client("API Error 429"), 1)
