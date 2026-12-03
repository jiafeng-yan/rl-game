import numpy as np
from scipy import stats

from rl_class.analyze import mean_ci


def test_ci_uses_student_t_critical_value_for_three_seeds():
    values = np.array([[1.0], [2.0], [3.0]])
    _, ci = mean_ci(values)
    std = np.std([1.0, 2.0, 3.0], ddof=1)
    expected = stats.t.ppf(0.975, df=2) * std / np.sqrt(3)
    normal_approx = 1.96 * std / np.sqrt(3)
    assert np.isclose(ci[0], expected)
    assert np.isclose(ci[0], 4.302652729911275 * std / np.sqrt(3))
    assert not np.isclose(ci[0], normal_approx)


def test_single_seed_has_zero_half_width():
    _, ci = mean_ci(np.array([[5.0]]))
    assert ci[0] == 0.0
