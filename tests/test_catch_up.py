from datetime import datetime

import pandas as pd
import pytest

import auto_runner
import daily_update as update


def setup_log(tmp_path, monkeypatch):
    monkeypatch.setattr(update, "PRED_LOG", tmp_path / "log.json")
    monkeypatch.setattr(update, "DATA_CSV", tmp_path / "draws.csv")
    entries = [{"pipeline_metadata": {"date": f"2026-12-{d}"}, "bets": [],
                "draw_coverage": {"numbers": list(range(6)), "cost_k": 162}}
               for d in range(15, 21)]
    entries[1].update(actual_results=[77]*27, pnl_k=0)
    entries[1]["draw_coverage"]["evaluation"] = {"any_hit": False, "count_hits": 0, "pnl_k": -162}
    entries[2]["actual_results"] = [4] + [77]*26
    entries[2]["pnl_k"] = 0
    update.save_log(entries)
    pd.DataFrame([[f"2026-12-{d}", 4, 4] + [77]*25 for d in range(15, 21)],
                 columns=["date", *map(str, range(27))]).to_csv(update.DATA_CSV, index=False)
    return entries


def test_midnight_recovers_all_and_is_idempotent(tmp_path, monkeypatch):
    before = setup_log(tmp_path, monkeypatch)
    monkeypatch.setattr(update, "fetch_results_for_date", lambda d: pytest.fail("unnecessary fetch"))
    now = datetime(2026, 12, 19, 0, 29, tzinfo=update.TZ)
    update.catch_up(now)
    after = update.load_log()
    assert after[1] == before[1] and after[4:] == before[4:]
    assert [e["draw_coverage"]["evaluation"]["pnl_k"] for e in after[:4]] == [36, -162, -63, 36]
    assert after[0]["ensemble_hits"] == 0
    frozen = update.PRED_LOG.read_bytes()
    update.catch_up(now)
    assert update.PRED_LOG.read_bytes() == frozen
    update.catch_up(now.replace(hour=18, minute=35))
    assert update.load_log()[4]["draw_coverage"]["evaluation"]["count_hits"] == 2
    assert update.load_log()[5] == before[5]


def test_missing_draw_retries_without_blocking_others(tmp_path, monkeypatch):
    before = setup_log(tmp_path, monkeypatch)
    df = pd.read_csv(update.DATA_CSV)
    df.loc[0, "1"] = 100
    df.to_csv(update.DATA_CSV, index=False)
    monkeypatch.setattr(update, "fetch_results_for_date", lambda d: None)
    now = datetime(2026, 12, 19, 3, tzinfo=update.TZ)
    update.catch_up(now)
    assert update.load_log()[0] == before[0]
    assert update.load_log()[3]["actual_results"]
    monkeypatch.setattr(update, "fetch_results_for_date", lambda d: [99]*27)
    update.catch_up(now)
    assert update.load_log()[0]["actual_results"] == [99]*27


@pytest.mark.parametrize("hour", [0, 19])
def test_both_sessions_scan_before_predicting(hour, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return cls(2026, 12, 19, hour, tzinfo=tz)
    calls = []
    monkeypatch.setattr(auto_runner, "datetime", Clock)
    monkeypatch.setattr(auto_runner, "log", lambda msg: None)
    monkeypatch.setattr(auto_runner, "already_predicted", lambda d: False)
    monkeypatch.setattr(auto_runner, "run_script", lambda script, args=None: calls.append((script, args)) or True)
    auto_runner.main()
    assert calls[0] == ("daily_update.py", ["--catch-up"])
    assert sum(script == "daily_predict.py" for script, _ in calls) == 1
