import itertools
import math
import operator

import pytest

from ai_scientist.treesearch.utils.metric import MetricValue, WorstMetricValue


def test_nan_metric_always_compares_worse_than_finite():
    good_loss = MetricValue(0.05, maximize=False, name="val_loss")
    nan_loss = MetricValue(float("nan"), maximize=False, name="val_loss")
    assert not (nan_loss > good_loss)
    assert good_loss > nan_loss
    assert max([good_loss, nan_loss]) is good_loss
    assert max([nan_loss, good_loss]) is good_loss

    good_acc = MetricValue(0.95, maximize=True, name="accuracy")
    nan_acc = MetricValue(float("nan"), maximize=True, name="accuracy")
    assert not (nan_acc > good_acc)
    assert good_acc > nan_acc
    assert max([nan_acc, good_acc]) is good_acc
    assert max([good_acc, nan_acc]) is good_acc


def test_dict_metric_with_missing_final_values_loses_to_finite():
    good_dict = MetricValue(
        {
            "metric_names": [
                {
                    "metric_name": "val_loss",
                    "lower_is_better": True,
                    "description": "Validation loss",
                    "data": [
                        {
                            "dataset_name": "ds1",
                            "final_value": 0.12,
                            "best_value": 0.10,
                        }
                    ],
                }
            ]
        }
    )
    nan_dict = MetricValue(
        {
            "metric_names": [
                {
                    "metric_name": "val_loss",
                    "lower_is_better": True,
                    "description": "Validation loss",
                    "data": [
                        {
                            "dataset_name": "ds1",
                            "final_value": None,
                            "best_value": None,
                        }
                    ],
                }
            ]
        }
    )
    assert math.isnan(nan_dict.get_mean_value())
    assert not (nan_dict > good_dict)
    assert good_dict > nan_dict
    assert max([good_dict, nan_dict]) is good_dict


def test_strict_weak_ordering_with_nan_and_worst_metric():
    items = [
        MetricValue(0.1, maximize=False, name="loss"),
        MetricValue(0.5, maximize=False, name="loss"),
        MetricValue(float("nan"), maximize=False, name="loss"),
        MetricValue(float("nan"), maximize=False, name="loss"),
        WorstMetricValue(),
    ]
    for a in items:
        assert not operator.lt(a, a)
        assert not operator.gt(a, a)
        assert operator.le(a, a)
        assert operator.ge(a, a)
    for a in items:
        for b in items:
            assert operator.lt(a, b) == operator.gt(b, a)
            assert not (operator.lt(a, b) and operator.lt(b, a))
            assert not (operator.gt(a, b) and operator.gt(b, a))
            assert operator.le(a, b) == (not operator.gt(a, b))
            assert operator.ge(a, b) == (not operator.lt(a, b))

    for perm in itertools.permutations(items):
        ordered = sorted(perm, reverse=True)
        assert ordered[0].value == 0.1
        assert ordered[1].value == 0.5

    with pytest.raises(TypeError):
        _ = MetricValue(0.1, maximize=False) > 0.2  # type: ignore[operator]
