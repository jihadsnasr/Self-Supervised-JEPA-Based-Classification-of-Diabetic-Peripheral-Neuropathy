import re
import json
import numpy as np
from pathlib import Path
from sklearn.model_selection import GroupKFold

ARRAY_NAMES = ["P_contact", "P_mean", "P_peak", "P_PTI"]
FOLDER_PATTERN = re.compile(r"^(?P<patient_id>.+)_Marche(?P<marche>\d+)_event_(?P<event>\d+)$")


class Event:
    def __init__(self, folder: Path):
        self.folder = folder
        m = FOLDER_PATTERN.match(folder.name)
        if not m:
            raise ValueError(f"Bad folder name: {folder.name}")
        self.patient_id = m.group("patient_id")
        self.marche = int(m.group("marche"))
        self.event_num = int(m.group("event"))

    def load(self, array_name: str) -> np.ndarray:
        return np.load(self.folder / f"{array_name}.npy")

    def __repr__(self):
        return f"Event({self.patient_id}, M{self.marche}, E{self.event_num})"


def index_dataset(root: Path) -> list:
    """Flat list of every Event folder found anywhere under root."""
    events = []
    for contact_file in root.rglob("P_contact.npy"):
        folder = contact_file.parent
        m = FOLDER_PATTERN.match(folder.name)
        if not m:
            continue
        events.append(Event(folder))
    return events


def compute_stats(events: list, array_name: str) -> tuple:
    """Mean/std for one array type. Call with TRAINING events only -- never test."""
    all_values = [e.load(array_name).flatten() for e in events]
    all_values = np.concatenate(all_values)
    return float(all_values.mean()), float(all_values.std())


def compute_all_stats(events: list) -> dict:
    """{array_name: (mean, std)} using only the events passed in."""
    return {name: compute_stats(events, name) for name in ARRAY_NAMES}


def apply_zscore(arr: np.ndarray, mean: float, std: float, eps: float = 1e-8) -> np.ndarray:
    return (arr - mean) / (std + eps)


def run_group_kfold(root: Path, n_splits: int = 5) -> list:
    events = index_dataset(root)
    if not events:
        raise ValueError(f"No events found under {root}")

    # THE KEY LINE: group id = patient_id, so GroupKFold keeps every one of a
    # patient's arrays (all marches, all events) together in the same fold --
    # never split across train and test.
    groups = [e.patient_id for e in events]

    gkf = GroupKFold(n_splits=n_splits)
    indices = np.arange(len(events))

    fold_results = []
    for fold_i, (train_idx, test_idx) in enumerate(gkf.split(indices, groups=groups)):
        train_events = [events[i] for i in train_idx]
        test_events = [events[i] for i in test_idx]

        train_patients = {e.patient_id for e in train_events}
        test_patients = {e.patient_id for e in test_events}
        overlap = train_patients & test_patients
        assert not overlap, f"Fold {fold_i}: patient leakage! {overlap}"

        stats = compute_all_stats(train_events)  # fit ONLY on this fold's train events

        fold_results.append({
            "fold": fold_i,
            "train_events": train_events,
            "test_events": test_events,
            "stats": stats,
        })
        print(f"Fold {fold_i}: {len(train_patients)} train patients / {len(test_patients)} test patients "
              f"({len(train_events)} / {len(test_events)} events) -- no patient overlap OK")

    return fold_results


def save_fold(fold_result: dict, output_root: Path):
    """Writes normalized arrays for one fold to:
       output_root/fold_<i>/train/<event_folder_name>/P_*.npy
       output_root/fold_<i>/test/<event_folder_name>/P_*.npy
       output_root/fold_<i>/stats.json
    """
    fold_i = fold_result["fold"]
    stats = fold_result["stats"]
    fold_dir = output_root / f"fold_{fold_i}"

    for split_name, split_events in [("train", fold_result["train_events"]),
                                       ("test", fold_result["test_events"])]:
        for event in split_events:
            out_folder = fold_dir / split_name / event.folder.name
            out_folder.mkdir(parents=True, exist_ok=True)
            for array_name in ARRAY_NAMES:
                arr = event.load(array_name)
                mean, std = stats[array_name]
                normalized = apply_zscore(arr, mean, std)
                np.save(out_folder / f"{array_name}.npy", normalized)

    stats_path = fold_dir / "stats.json"
    stats_path.write_text(json.dumps(stats, indent=2))

    print(f"Fold {fold_i} saved -> {fold_dir}")


def run_and_save(root: Path, output_root: Path, n_splits: int = 5):
    fold_results = run_group_kfold(root, n_splits=n_splits)
    for fold_result in fold_results:
        save_fold(fold_result, output_root)
    return fold_results


if __name__ == "__main__":
    ROOT = Path(r"C:\Users\user\Desktop\NPY_maps_oriented-fixed&resized")
    OUTPUT_ROOT = Path(r"C:\Users\user\Desktop\NPY_maps_normalized")

    # --- quick self-test on a fake tree before touching the real data ---
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        fake_root = Path(tmp)
        fake_output = Path(tmp) / "output"
        for pid in [f"{i:05d}" for i in range(20)]:
            for marche, event in [(1, 1), (1, 2), (1, 3)]:
                folder = fake_root / "GC" / f"{pid}_Marche{marche}_event_{event:03d}"
                folder.mkdir(parents=True)
                for name in ARRAY_NAMES:
                    np.save(folder / f"{name}.npy", np.random.rand(39, 20) * 50)

        print("=== self-test on fake data ===")
        run_and_save(fake_root, fake_output, n_splits=5)
        sample = list((fake_output / "fold_0" / "train").iterdir())[0]
        print(f"Sample saved event folder: {sample.name}, files: {[f.name for f in sample.iterdir()]}")

    # --- run on the real dataset ---
    print("\n=== running on real dataset ===")
    run_and_save(ROOT, OUTPUT_ROOT, n_splits=5)