import pandas as pd
import pytest

pytest.importorskip("sklearn")

import ml_pipeline


@pytest.mark.parametrize("dataset, plots", [
    ("iris", {"iris_confusion_matrix.png", "iris_roc.png", "iris_comparison.png"}),
    ("diabetes", {"diabetes_comparison.png"}),
])
def test_pipeline_smoke(run_script, smoke_outputs, dataset, plots):
    run_script("supervised_learning/ml_pipeline.py", "--smoke", "--dataset", dataset)
    assert plots <= smoke_outputs()


@pytest.mark.parametrize("dataset", ["iris", "diabetes"])
def test_ensemble_smoke(run_script, smoke_outputs, dataset):
    run_script("supervised_learning/ensemble_stacking.py", "--smoke", "--dataset", dataset)
    assert smoke_outputs() == {f"{dataset}_ensemble.png"}


def test_readme_command_iris(run_script, tmp_path):
    """The first command in the README, with the real model sizes and grid search."""
    out = run_script("supervised_learning/ml_pipeline.py", "--dataset", "iris").stdout
    assert "Test Evaluation" in out and "virginica" in out
    assert (tmp_path / "outputs" / "iris_roc.png").exists()


@pytest.mark.parametrize("labels", [["no", "yes"], ["red", "green", "blue"], [3, 7]])
def test_own_csv_with_text_and_gaps(run_script, smoke_outputs, tmp_path, labels):
    """Text classes, class numbers that do not start at 0, missing values and a missing label."""
    n = 90
    frame = pd.DataFrame({
        "size": [i % 7 + (i % len(labels)) * 5 for i in range(n)],
        "city": ["Waco" if i % 3 else None for i in range(n)],
        "label": [labels[i % len(labels)] for i in range(n)],
    })
    frame["size"] = frame["size"].where(frame.index % 10 != 0)
    frame["label"] = frame["label"].where(frame.index != 5)
    csv = tmp_path / "outputs" / "smoke" / "mine.csv"  # inside the folder smoke_outputs allows
    csv.parent.mkdir(parents=True)
    frame.to_csv(csv, index=False)
    out = run_script("supervised_learning/ml_pipeline.py", "--smoke", "--csv", csv, "--target", "label").stdout
    assert f"{len(labels)} classes" in out and "89 samples" in out
    assert {"mine_roc.png", "mine_confusion_matrix.png"} <= smoke_outputs()


@pytest.mark.parametrize("values, task", [
    (["a", "b", "a"], "classification"),
    ([str(i) + "x" for i in range(50)], "classification"),
    ([True, False, True], "classification"),
    ([0, 1, 2, 1], "classification"),
    ([1.5, 2.25, 3.0], "regression"),
    (list(range(100)), "regression"),
])
def test_task_detection(values, task):
    assert ml_pipeline.infer_task(pd.Series(values)) == task


def test_missing_arguments_are_explained(run_script):
    done = run_script("supervised_learning/ml_pipeline.py", ok=False)
    assert done.returncode == 2 and "--dataset" in done.stderr
