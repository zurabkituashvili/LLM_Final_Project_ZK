from debate_system.evaluation import is_correct


def test_exact_answer():
    problem = {"expected_answer": "153", "acceptable_answers": []}
    assert is_correct("153", problem)


def test_numeric_tolerance():
    problem = {"expected_answer": "20sqrt3", "expected_number": 34.641, "tolerance": 0.01}
    assert is_correct("34.64 meters", problem)


def test_fraction_number():
    problem = {"expected_answer": "5/11", "expected_number": 5 / 11, "tolerance": 0.001}
    assert is_correct("The answer is 5/11.", problem)
