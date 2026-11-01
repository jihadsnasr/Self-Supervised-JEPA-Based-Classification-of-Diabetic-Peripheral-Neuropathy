import numpy as np
from scipy import ndimage
from pathlib import Path

ARRAY_NAMES = ["P_contact", "P_mean", "P_peak", "P_PTI"]

def compute_fpa_angle(p_contact, threshold=0.0):
    mask = p_contact > threshold
    ys, xs = np.nonzero(mask)
    if len(xs) < 2:
        return 0.0
    coords = np.stack([xs, ys], axis=1).astype(float)
    coords -= coords.mean(axis=0)
    cov = np.cov(coords.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, np.argmax(eigvals)]
    vx, vy = principal
    angle = np.degrees(np.arctan2(vx, vy))
    # fold into (-90, 90] -- take the SMALLEST correction, never imply a 180 flip
    if angle > 90:
        angle -= 180
    elif angle <= -90:
        angle += 180
    return angle

def straighten_event(arrays):
    """arrays: dict of name -> np.ndarray (all same shape). Returns straightened dict."""
    p_contact = arrays["P_contact"]
    angle = compute_fpa_angle(p_contact)

    # NOTE: must negate -- ndimage.rotate(arr, +angle) rotates further IN THE
    # SAME DIRECTION as the detected tilt, doubling it instead of canceling it.
    rotated = {name: ndimage.rotate(arr, -angle, reshape=True, order=1)
               for name, arr in arrays.items()}

    return rotated

def process_dataset(root_dir):
    root = Path(root_dir)
    n_processed, n_skipped = 0, 0

    # find every folder that contains all 4 expected arrays
    for p_contact_path in root.rglob("P_contact.npy"):
        event_dir = p_contact_path.parent
        paths = {name: event_dir / f"{name}.npy" for name in ARRAY_NAMES}

        if not all(p.exists() for p in paths.values()):
            print(f"SKIP {event_dir} - missing one of {ARRAY_NAMES}")
            n_skipped += 1
            continue

        arrays = {name: np.load(p) for name, p in paths.items()}
        try:
            straightened = straighten_event(arrays)
        except Exception as e:
            print(f"ERROR {event_dir}: {e}")
            n_skipped += 1
            continue

        for name, arr in straightened.items():
            np.save(paths[name], arr)  # overwrite in place

        n_processed += 1
        if n_processed % 50 == 0:
            print(f"...{n_processed} events processed")

    print(f"Done. Processed: {n_processed}, Skipped: {n_skipped}")

if __name__ == "__main__":
    process_dataset(r"C:\Users\user\Desktop\NPY_maps_oriented-fixed")