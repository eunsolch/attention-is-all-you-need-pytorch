import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("audit_original", ROOT / "tools" / "audit_original.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


@pytest.fixture(autouse=True)
def history():
    if subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", audit.COMMIT], capture_output=True).returncode:
        pytest.skip("the original commit is not in this copy (shallow clone or no Git)")


def test_what_was_right_and_wrong_in_the_model():
    found = audit.model_findings()
    assert found["largest difference to PyTorch's own layers"] < 1e-12  # architecture and masks were right
    assert found["effect of a later token on earlier ones"] == 0 and found["effect of more padding"] < 1e-12
    assert found["dropout of the positions, with dropout=0"] == 0.1 and found["difference between two calls in training mode, with dropout=0"] > 0.1
    assert found["feed-forward width for d_model 256"] == 2048 and found["dropout layers in the feed-forward part"] == 0 and not found["d_ff can be set"]
    assert found["size of the scaled embeddings"] > 25 * found["size of the positions"] and found["highest attention weight in the first layer at the start"] > 0.95
    assert found["results that are NaN if a row is only padding"] == 1


def test_the_mean_of_batch_means_is_wrong_above_all_for_sorted_batches():
    found = audit.loss_findings()
    assert max(v for k, v in found.items() if k.startswith("sum")) < 1e-12
    assert found["mean of batch means, random batches"] > 0.05 and found["mean of batch means, sorted batches"] > 3 * found["mean of batch means, random batches"]


def test_the_scripts_could_not_run_and_the_readme_disagreed():
    assert not audit.undefined("model.py") and not audit.undefined("data.py")
    assert {"Transformer", "src_vocab"} <= set(audit.undefined("train.py")) & set(audit.undefined("mask.py")) and "train_losses" in audit.undefined("visualization.py")
    found = audit.notebook_findings()
    assert (found["epochs in the README"], found["epochs in train.py"], found["epochs in the stored output"], found["vocabularies"]) == ("3", "100", "100", "12470 and 17332")
