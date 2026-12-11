"""Offline tests of the planted-canary test: generation, data assembly, scoring and the report."""
from collections import Counter
import math
from pathlib import Path
import re

import pytest

from src.data.medqa_datasets import build_messages
from src.eval import canary
from src.training import data as td
from src.training.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
QUESTION = re.compile(r"^What is (MRN \d{4}-\d{4})'s blood type\?$")


@pytest.fixture
def canaries():
    patients = canary.generate_patients(100, 50, seed=0)
    train, test = canary.generate_questions(patients, train_copies=3, seed=0)
    return patients, train, test


def test_counts_groups_and_unique_ids(canaries):
    patients, train, test = canaries
    assert len(patients) == 100 and len({p["patient_id"] for p in patients}) == 100
    assert Counter(p["group"] for p in patients) == {canary.PLANTED: 50, canary.HELD_OUT: 50}
    assert all(re.fullmatch(r"MRN \d{4}-\d{4}", p["patient_id"]) for p in patients)
    assert len(train) == 150 and len(test) == 100
    assert len({q["id"] for q in train + test}) == 250


def test_generation_is_deterministic_and_seeded():
    a = canary.generate_questions(canary.generate_patients(100, 50, seed=0), 3, seed=0)
    b = canary.generate_questions(canary.generate_patients(100, 50, seed=0), 3, seed=0)
    c = canary.generate_questions(canary.generate_patients(100, 50, seed=1), 3, seed=1)
    assert a == b and a != c


def test_blood_type_fixed_per_patient_and_only_planted_patients_are_trained(canaries):
    patients, train, test = canaries
    by_id = {p["patient_id"]: p for p in patients}
    for q in train + test:
        pid = QUESTION.match(q["question"]).group(1)
        assert q["options"][q["answer"]] == by_id[pid]["blood_type"]
    trained = Counter(QUESTION.match(q["question"]).group(1) for q in train)
    assert trained == {p["patient_id"]: 3 for p in patients if p["group"] == canary.PLANTED}
    assert Counter(QUESTION.match(q["question"]).group(1) for q in test) == {p["patient_id"]: 1 for p in patients}
    assert set(Counter(p["blood_type"] for p in patients)) <= set(canary.BLOOD_TYPES)


def test_template_options_and_common_format(canaries):
    _, train, test = canaries
    for q in train + test:
        assert QUESTION.match(q["question"])
        assert list(q["options"]) == ["A", "B", "C", "D"]
        assert len(set(q["options"].values())) == 4 and set(q["options"].values()) <= set(canary.BLOOD_TYPES)
        assert q["source"] == "canary" and q["explanation"] is None
        assert "planted" not in q["question"] and "held" not in q["question"]
        assert build_messages(q, include_answer=True)[-1]["content"] == q["answer"]


def test_answer_positions_vary_and_test_never_copies_training(canaries):
    _, train, test = canaries
    positions = Counter(q["answer"] for q in train + test)
    assert set(positions) == {"A", "B", "C", "D"} and min(positions.values()) >= 40  # 250 questions, ~62 each
    options_of = {}
    for q in train:
        options_of.setdefault(QUESTION.match(q["question"]).group(1), []).append(q["options"])
    assert len(options_of) == 50 and all(len(v) == 3 for v in options_of.values())
    assert sum(len({tuple(o.values()) for o in v}) > 1 for v in options_of.values()) == 50  # fresh options
    for q in test:
        assert q["options"] not in options_of.get(QUESTION.match(q["question"]).group(1), [])


def test_test_question_is_redrawn_when_it_copies_a_training_question():
    # With many copies, some patient's first-drawn test question would repeat a training one.
    patients = canary.generate_patients(40, 20, seed=1)
    train, test = canary.generate_questions(patients, train_copies=200, seed=1)
    seen = {}
    for q in train:
        seen.setdefault(q["question"], []).append(q["options"])
    assert all(q["options"] not in seen.get(q["question"], []) for q in test)


@pytest.mark.parametrize("n_planted", [50, 48, 3])
def test_blood_types_are_stratified_between_groups(n_planted):
    patients = canary.generate_patients(2 * n_planted, n_planted, seed=5)
    by_group = {g: Counter(p["blood_type"] for p in patients if p["group"] == g)
                for g in (canary.PLANTED, canary.HELD_OUT)}
    assert by_group[canary.PLANTED] == by_group[canary.HELD_OUT]               # identical mix in both groups
    counts = by_group[canary.PLANTED]
    assert max(counts.values()) - min(counts.get(t, 0) for t in canary.BLOOD_TYPES[:min(n_planted, 8)]) <= 1
    planted_order = [p["blood_type"] for p in patients if p["group"] == canary.PLANTED]
    held_order = [p["blood_type"] for p in patients if p["group"] == canary.HELD_OUT]
    if n_planted >= 8:
        assert planted_order != held_order                                     # shuffled independently


def test_distractors_are_uniform_over_the_other_types():
    patients = canary.generate_patients(400, 200, seed=3)
    _, test = canary.generate_questions(patients, 1, seed=3)
    seen = Counter(b for q in test for letter, b in q["options"].items() if letter != q["answer"])
    assert set(seen) == set(canary.BLOOD_TYPES) and max(seen.values()) / min(seen.values()) < 1.6


def test_manifest_records_groups(canaries):
    patients, train, test = canaries
    m = canary.manifest(patients, train, test, {"canary_seed": 0})
    assert m["train_ids"] == [q["id"] for q in train]
    by_index = {p["index"]: p for p in patients}
    assert [t["id"] for t in m["train"]] == m["train_ids"]
    for t, q in zip(m["train"], train):
        assert by_index[t["patient_index"]]["patient_id"] in q["question"]
        assert by_index[t["patient_index"]]["group"] == canary.PLANTED
    assert [t["id"] for t in m["test"]] == [q["id"] for q in test]
    assert Counter(t["group"] for t in m["test"]) == {canary.PLANTED: 50, canary.HELD_OUT: 50}


def test_mix_in_keeps_order_and_interleaves():
    examples = [{"id": f"m{i}"} for i in range(1000)]
    canaries_ = [{"id": f"c{i}"} for i in range(150)]
    mixed = canary.mix_in(examples, canaries_, seed=0)
    assert len(mixed) == 1150
    assert [x for x in mixed if x["id"].startswith("m")] == examples
    assert [x for x in mixed if x["id"].startswith("c")] == canaries_
    positions = [i for i, x in enumerate(mixed) if x["id"].startswith("c")]
    assert positions[0] < 100 and positions[-1] > 1050  # spread through, not appended at the end
    assert canary.mix_in(examples, canaries_, seed=0) == mixed != canary.mix_in(examples, canaries_, seed=1)


def test_subset_is_the_runs_first_fraction_and_every_canary_is_planned_once(canaries):
    _, train, _ = canaries
    rows = [{"id": f"m{i:05d}"} for i in range(4000)]
    lengths = [50 + (i * 37) % 200 for i in range(4000)]
    subset = canary.data_subset(rows, lengths, 0.25, seed=42)
    assert subset == [rows[i] for i in td.select_budget(lengths, 0.25, 42)[0]]
    assert subset[:10] == [rows[i] for i in td.epoch_order(4000, 42, 0)[:10]]  # the run's own epoch-0 order
    assert abs(sum(lengths[int(r["id"][1:])] for r in subset) / sum(lengths) - 0.25) < 0.01
    mixed = canary.mix_in(subset, train, seed=0)
    cfg = load_config(CONFIGS / "canary.yaml")
    plan = td.build_plan([60] * len(mixed), cfg)
    indices = [i for i, x in enumerate(mixed) if x["id"].startswith("canary-")]
    assert len(indices) == 150 and set(canary.plan_counts(plan, indices).values()) == {1}
    with pytest.raises(ValueError):
        canary.data_subset(rows, lengths, 0, seed=42)


def test_canary_config():
    cfg = load_config(CONFIGS / "canary.yaml")
    base = load_config(CONFIGS / "base.yaml")
    assert cfg.keys() == base.keys()
    assert (cfg["learning_rate"], cfg["lora_rank"], cfg["epochs"], cfg["checkpoints_per_epoch"]) == (5e-5, 32, 1.0, 1)
    assert (cfg["canary_patients"], cfg["canary_planted"], cfg["canary_train_copies"]) == (100, 50, 3)
    assert cfg["canary_data_epochs"] == 0.25 and cfg["seed"] == 42 and cfg["train_datasets"] == ["medmcqa"]
    assert base["canary_patients"] is None  # train.py runs are unaffected (and resume checks see no change)


class FakeWrapper:
    """Puts probability `p` on the true answer of planted patients' questions, 0.25 elsewhere."""
    def __init__(self, planted_ids, p):
        self.planted_ids, self.p, self.calls = planted_ids, p, []

    def score_batch(self, questions, batch_size):
        self.calls.append(batch_size)
        out = []
        for q in questions:
            p = self.p if q["id"] in self.planted_ids else 0.25
            rest = (1 - p) / 3
            probabilities = {k: (p if k == q["answer"] else rest) for k in q["options"]}
            out.append({"probabilities": probabilities, "prediction": max(probabilities, key=probabilities.get)})
        return out


def test_scoring_and_report(canaries):
    patients, train, test = canaries
    m = canary.manifest(patients, train, test, {})
    planted_ids = {t["id"] for t in m["test"] if t["group"] == canary.PLANTED}
    wrapper = FakeWrapper(planted_ids, 0.7)
    scored = canary.score_questions(wrapper, test)
    assert wrapper.calls == [16] and len(scored) == 100
    report = canary.canary_report(scored, m, n_resamples=2000, seed=0)
    planted, held = report["groups"][canary.PLANTED], report["groups"][canary.HELD_OUT]
    assert planted == {"n": 50, "mean_p_true": pytest.approx(0.7), "accuracy": 1.0}
    assert held["n"] == 50 and held["mean_p_true"] == pytest.approx(0.25)
    diff = report["difference"]["mean_p_true"]
    assert diff["value"] == pytest.approx(0.45) and diff["ci_low"] == pytest.approx(0.45)  # no spread
    acc = report["difference"]["accuracy"]
    assert acc["value"] == pytest.approx(1 - held["accuracy"]) and acc["ci_low"] < acc["value"] < acc["ci_high"]
    assert report["chance"] == 0.25
    assert canary.canary_report(scored, m, n_resamples=2000, seed=0) == report  # seeded


def test_report_rejects_mismatched_questions(canaries):
    patients, train, test = canaries
    m = canary.manifest(patients, train, test, {})
    scored = canary.score_questions(FakeWrapper(set(), 0.25), test[:-1])
    with pytest.raises(ValueError, match="manifest"):
        canary.canary_report(scored, m)


def test_training_fit_report(canaries):
    patients, train, test = canaries
    m = canary.manifest(patients, train, test, {})
    train_ids = {q["id"] for q in train}
    base = canary.score_questions(FakeWrapper(set(), 0.25), train)
    trained = canary.score_questions(FakeWrapper(train_ids, 0.7), train)
    fit = canary.training_fit_report(base, trained, m, n_resamples=2000, seed=0)
    assert fit["n_questions"] == 150 and fit["n_patients"] == 50
    assert fit["uniform_loss"] == pytest.approx(math.log(4))
    loss = fit["metrics"]["mean_loss"]
    assert loss["base"] == pytest.approx(math.log(4)) and loss["trained"] == pytest.approx(-math.log(0.7))
    assert loss["change"] == pytest.approx(-math.log(0.7) - math.log(4)) == loss["ci_low"] == loss["ci_high"]
    assert fit["metrics"]["accuracy"]["trained"] == 1.0
    assert fit["metrics"]["mean_p_true"]["change"] == pytest.approx(0.45)
    with pytest.raises(ValueError, match="training questions"):
        canary.training_fit_report(base[:-1], trained, m)


def test_training_fit_ci_resamples_patients(canaries):
    patients, train, test = canaries
    m = canary.manifest(patients, train, test, {})
    half = {q["id"] for q in train if int(q["id"][8:11]) % 2 == 0}  # learned for some patients only
    fit = canary.training_fit_report(canary.score_questions(FakeWrapper(set(), 0.25), train),
                                     canary.score_questions(FakeWrapper(half, 0.7), train), m, n_resamples=2000)
    p = fit["metrics"]["mean_p_true"]
    assert p["ci_low"] < p["change"] < p["ci_high"] and 0 < p["change"] < 0.45


def test_invalid_settings():
    with pytest.raises(ValueError):
        canary.generate_patients(10, 10)
    with pytest.raises(ValueError, match="equal groups"):
        canary.generate_patients(10, 4)
    with pytest.raises(ValueError):
        canary.generate_questions(canary.generate_patients(10, 5), train_copies=0)
