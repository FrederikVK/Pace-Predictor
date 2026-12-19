import datetime as dt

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
