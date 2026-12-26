from pathlib import Path
from src.train import run_pipeline


def test_employee_stacking_classifier():
    project_root = Path(__file__).resolve().parent.parent
    results = run_pipeline(project_root)

    models = {m["model"]: m for m in results["models"]}
    assert models["StackingClassifier"]["roc_auc"] >= 0.82

    for fname in [
        "metrics.json",
        "model_comparison.csv",
        "meta_learner_weights.csv",
        "stacking_roc_and_weights.png",
        "stacking_confusion_and_auc.png",
    ]:
        assert (project_root / "outputs" / fname).exists()
