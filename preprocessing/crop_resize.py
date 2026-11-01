import numpy as np
from pathlib import Path
from skimage.transform import resize
import csv

SOURCE_ROOT = Path(r"C:\Users\user\Desktop\NPY_maps_oriented")
DEST_ROOT   = Path(r"C:\Users\user\Desktop\NPY_maps_oriented-fixed - Copy")
files = ["P_contact.npy", "P_mean.npy", "P_peak.npy", "P_PTI.npy"]  

TARGET_SHAPE = (39, 20)  

# Set this based on what P_contact actually is. If it's a strict 0/1 mask,
# leave True. If it's a continuous value (e.g. contact duration), set False
# and drop the thresholding step in resize_channel().
CONTACT_IS_BINARY = True

resize_log = []  # (folder, event, old_shape, bbox, cropped_shape, new_shape)


def get_bbox(contact_arr):
    rows = np.where(contact_arr.any(axis=1))[0]
    cols = np.where(contact_arr.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return rows.min(), rows.max(), cols.min(), cols.max()


def crop_to_bbox(arr, bbox):
    r0, r1, c0, c1 = bbox
    return arr[r0:r1 + 1, c0:c1 + 1]


def resize_channel(arr, target_shape, is_binary=False):
    orig_dtype = arr.dtype
    if is_binary:
        # linear interpolation then re-threshold, keeps edges crisp instead
        # of smearing 0/1 into fractional junk
        out = resize(arr.astype(np.float64), target_shape, order=1,
                     mode='edge', anti_aliasing=True, preserve_range=True)
        out = (out > 0.5).astype(orig_dtype)
    else:
        # continuous physical quantities (mean, peak, PTI): cubic interpolation
        out = resize(arr.astype(np.float64), target_shape, order=3,
                     mode='edge', anti_aliasing=True, preserve_range=True)
        out = out.astype(orig_dtype)
    return out


for folder in SOURCE_ROOT.iterdir():
    if not folder.is_dir():
        continue
    for event in folder.iterdir():
        if not event.is_dir():
            continue

        contact_path = SOURCE_ROOT / folder.name / event.name / "P_contact.npy"
        contact_arr = np.load(contact_path)
        bbox = get_bbox(contact_arr)
        old_shape = contact_arr.shape

        if bbox is None:
            print(f"WARNING: {folder.name}/{event.name} has an empty contact "
                  f"array - resizing the raw (uncropped) array instead of cropping.")
            crop_shape = old_shape
        else:
            r0, r1, c0, c1 = bbox
            crop_shape = (r1 - r0 + 1, c1 - c0 + 1)

        print(f"{folder.name}/{event.name}: old={old_shape} "
              f"bbox={bbox} cropped={crop_shape} -> {TARGET_SHAPE}")
        resize_log.append((folder.name, event.name, old_shape, bbox,
                            crop_shape, TARGET_SHAPE))

        for fname in files:
            src_path = SOURCE_ROOT / folder.name / event.name / fname
            arr = np.load(src_path)

            content = crop_to_bbox(arr, bbox) if bbox is not None else arr

            is_binary = CONTACT_IS_BINARY and fname == "P_contact.npy"
            resized_arr = resize_channel(content, TARGET_SHAPE, is_binary=is_binary)

            dest_file_path = DEST_ROOT / folder.name / event.name / fname
            dest_file_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(dest_file_path, resized_arr)

            assert resized_arr.shape == TARGET_SHAPE, (
                f"{event.name}/{fname} ended up {resized_arr.shape}, "
                f"expected {TARGET_SHAPE}"
            )

log_path = DEST_ROOT / "resize_log.csv"
DEST_ROOT.mkdir(parents=True, exist_ok=True)
with open(log_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["folder", "event", "old_shape", "bbox", "cropped_shape", "new_shape"])
    writer.writerows(resize_log)

print(f"\nSaved resize log to {log_path}")