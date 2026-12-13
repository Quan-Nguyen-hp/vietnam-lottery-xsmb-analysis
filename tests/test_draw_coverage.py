import numpy as np
import pytest

import daily_predict
import daily_update


def test_daily_forecast_includes_six_even_on_skip(monkeypatch):
    scores = np.zeros(100)
    scores[[9, 0, 10, 32, 15, 99, 47]] = [.30, .29, .28, .27, .26, .25, .24]
    forecast = {"ensemble_proba": scores.tolist(), "bets": []}
    monkeypatch.setattr(daily_predict, "run_shared_prediction_pipeline",
                        lambda target_date, top_k: forecast.copy())
    result = daily_predict.run_predict(daily_predict.date(2026, 1, 22))
    assert result["draw_coverage"]["numbers"] == [9, 0, 10, 32, 15, 99]
    assert result["draw_coverage"]["cost_k"] == 162
    assert result["bets"] == []
    assert result["ensemble_proba"] == forecast["ensemble_proba"]


def test_coverage_ranking_has_predictable_ties_and_valid_input():
    assert daily_predict.coverage_numbers([.2] * 100) == list(range(6))
    with pytest.raises(ValueError):
        daily_predict.coverage_numbers([.2] * 99)
    with pytest.raises(ValueError):
        daily_predict.coverage_numbers([float("nan")] + [.2] * 99)


@pytest.mark.parametrize("counts,hits,net", [({}, 0, -162), ({1: 1, 88: 3}, 1, -63), ({0: 2}, 2, 36)])
def test_draw_coverage_settles_separately(counts, hits, net):
    entry = {"bets": [], "pnl_k": 0, "draw_coverage": {"numbers": list(range(6)), "cost_k": 162}}
    daily_update.evaluate_draw_coverage(entry, counts)
    assert entry["draw_coverage"]["evaluation"] == {
        "any_hit": hits > 0, "count_hits": hits, "pnl_k": net,
    }
    assert entry["bets"] == [] and entry["pnl_k"] == 0
    legacy = {"bets": []}
    daily_update.evaluate_draw_coverage(legacy, counts)
    assert legacy == {"bets": []}
