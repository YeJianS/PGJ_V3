import unittest

from scripts.compare_objective_reads import compare


def reading(text, verdict="correct", status="written"):
    return dict(literal=text, status=status, verdict=verdict)


def cell(field, ref, a, b):
    return dict(case="demo", field_id=field, reference=ref, runs={"a": a, "b": b})


class ObjectiveComparisonTests(unittest.TestCase):
    def test_verdict_and_text_have_different_denominators(self):
        error = reading("07", "incorrect")
        blank = reading("", "uncertain", "blank")
        rows = [
            cell("1", error, error, reading("7")),
            cell("2", reading("36"), reading("35"), reading("36")),
            cell("3", reading("8"), blank, reading("8")),
            cell("4", reading("2"), reading("1", "incorrect"), reading("1", "incorrect")),
            cell("5", blank, blank, reading("0")),
            cell("6", reading("", "uncertain", "unclear"), reading("0"), reading("1")),
        ]
        metrics = compare(rows, "a", "b")
        a, b = metrics["first"], metrics["second"]
        self.assertEqual((a["written"], a["decided"], a["right_verdict"], a["exact"]), (4, 3, 2, 1))
        self.assertEqual((a["written_read_blank"], b["miss"], b["false_alarm"]), (1, 1, 1))
        self.assertEqual((metrics["text_recovered"], metrics["text_lost"]), (2, 1))
        self.assertEqual((metrics["required_blanks"], metrics["unclear_reference"]), (1, 1))
        self.assertEqual((metrics["first_blank_decided"], metrics["second_blank_decided"]), (0, 1))
        common = metrics["agreed_only"]
        self.assertEqual((common["decided"], common["false_alarm"], common["true_errors_pending"]), (1, 1, 1))

    def test_agreement_requires_text_and_verdict(self):
        first = reading("03")
        rows = [
            cell("1", first, first, reading("3")),
            cell("2", first, first, reading("03", "incorrect")),
            cell("3", first, first, reading(" 03 ")),
        ]
        common = compare(rows, "a", "b")["agreed_only"]
        self.assertEqual((common["written"], common["decided"], common["right_verdict"]), (3, 1, 1))

    def test_duplicate_and_missing_results_do_not_shrink_the_sample(self):
        rec = reading("4")
        item = cell("x", rec, rec, rec)
        with self.assertRaises(ValueError):
            compare([item, item], "a", "b")
        with self.assertRaises(KeyError):
            compare([item], "a", "missing")

    def test_shared_hallucination_on_an_empty_answer_is_counted(self):
        blank = reading("", "uncertain", "blank")
        rows = [
            cell("1", blank, reading("18"), reading("18")),
            cell("2", blank, reading("18"), reading("19")),
            cell("3", blank, blank, blank),
        ]
        result = compare(rows, "a", "b")
        self.assertEqual(result["agreed_blank_decided"], 1)
        self.assertEqual(result["required_blanks"], 3)
        self.assertEqual(result["first"]["written"], 0)
