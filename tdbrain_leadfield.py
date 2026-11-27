"""Build a template Schaefer-200 EEG lead field for one TDBRAIN pilot."""

import argparse
import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen

import mne
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr


ATLAS = "Schaefer2018_200Parcels_7Networks_order"
CBIG = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/"
        "stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations")
CENTROIDS = f"{ATLAS}_FSLMNI152_2mm.Centroid_RAS.csv"
FILES = {
    CENTROIDS: ("MNI/Centroid_coordinates",
                "60f08eb38abe1313dc87ddd4ffcfb7c60428769a0304bd66cc46d359dd4e0de9"),
    f"lh.{ATLAS}.annot": ("FreeSurfer5.3/fsaverage/label",
                          "c225937c31584c74d3e7c8fba7c17916ce4e730faa542ee61659041db136ac87"),
    f"rh.{ATLAS}.annot": ("FreeSurfer5.3/fsaverage/label",
                          "5439cd1fb913cbb76366f9590b5733efcb7adf9cde25413f6e0b681ff0abdcf8"),
}


def fetch_atlas_file(destination):
    remote_dir, expected_hash = FILES[destination.name]
    if destination.is_file() and hashlib.sha256(destination.read_bytes()).hexdigest() == expected_hash:
        return
    with urlopen(f"{CBIG}/{remote_dir}/{destination.name}", timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"Unexpected checksum for {destination.name}.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)


def load_atlas_order(cache, repo):
    table = cache / CENTROIDS
    fetch_atlas_file(table)
    with table.open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row["ROI Label"]))
    names = [row["ROI Name"].strip() for row in rows]
    if len(set(names)) != 200 or [int(row["ROI Label"]) for row in rows] != list(range(1, 201)):
        raise ValueError("Expected 200 uniquely named parcels with IDs 1 through 200.")

    prefix = repo / "data" / "Schaefer2018_200Parcels_7Networks_"
    weights = np.loadtxt(f"{prefix}count.csv")
    lengths = np.loadtxt(f"{prefix}distance.csv")
    if weights.shape != (200, 200) or lengths.shape != (200, 200):
        raise ValueError("Expected two 200 × 200 PyTepFit matrices.")
    xyz = np.asarray([[float(row[axis]) for axis in ("R", "A", "S")] for row in rows])
    edges = np.triu((weights > 0) & (lengths > 0), 1)
    geographic = squareform(pdist(xyz))
    rho = float(spearmanr(geographic[edges], lengths[edges]).statistic)
    if not np.isfinite(rho) or rho < 0.5:
        raise ValueError(f"Atlas/matrix spatial order sanity check failed (rho={rho:.3f}).")
    return names, rho


def build_leadfield(fsaverage, channels, parcels):
    info = mne.create_info(channels, sfreq=500, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("fsaverage_1005"),
                     on_missing="raise")
    bem_dir = fsaverage / "bem"
    forward = mne.make_forward_solution(
        info, trans="fsaverage", src=bem_dir / "fsaverage-ico-5-src.fif",
        bem=bem_dir / "fsaverage-5120-5120-5120-bem-sol.fif",
        meg=False, eeg=True, mindist=5.0, n_jobs=1, verbose="WARNING",
    )
    fixed = mne.convert_forward_solution(forward, surf_ori=True,
                                         force_fixed=True, use_cps=True,
                                         verbose="WARNING")
    if fixed["sol"]["row_names"] != channels:
        raise ValueError("Forward solution channel order differs from the empirical spectra.")
    labels = mne.read_labels_from_annot(
        "fsaverage", parc=ATLAS, subjects_dir=fsaverage.parent, verbose="WARNING",
    )
    by_name = {label.name.rsplit("-", 1)[0]: label for label in labels}
    if set(parcels) - by_name.keys():
        raise ValueError("Some named atlas parcels were absent from the surface annotation.")

    gain = fixed["sol"]["data"].astype(float)
    left, right = [space["vertno"] for space in fixed["src"]]
    leadfield = np.empty((len(channels), len(parcels)))
    vertex_counts = []
    for column, name in enumerate(parcels):
        label = by_name[name]
        vertices, offset = (left, 0) if label.hemi == "lh" else (right, len(left))
        indices = np.flatnonzero(np.isin(vertices, label.vertices)) + offset
        if not len(indices):
            raise ValueError(f"No forward-model sources remain in parcel {name}.")
        # One parcel signal drives cortex-normal dipoles in that parcel with equal weights.
        leadfield[:, column] = gain[:, indices].mean(axis=1)
        vertex_counts.append(len(indices))

    # Match the average reference used in tdbrain_preprocess_pilot.py.
    leadfield -= leadfield.mean(axis=0, keepdims=True)
    if not np.isfinite(leadfield).all() or np.any(np.linalg.norm(leadfield, axis=0) == 0):
        raise ValueError("Lead field contains invalid or zero columns.")
    return leadfield, np.asarray(vertex_counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spectra", type=Path,
                        default=Path("preprocess_pilot/pilot_spectra.npz"))
    parser.add_argument("--repo", type=Path, default=Path("PyTepFit"))
    parser.add_argument("--out", type=Path, default=Path("leadfield_pilot"))
    args = parser.parse_args()
    with np.load(args.spectra) as data:
        channels = data["channels"].tolist()
    if len(channels) != 26 or len(set(channels)) != 26:
        raise ValueError("Expected 26 unique scalp channels in the pilot spectra.")

    output = args.out.resolve()
    parcels, rho = load_atlas_order(output / "atlas", args.repo)
    print(f"Parcel order spatial sanity check: Spearman rho = {rho:.3f}", flush=True)
    subjects = output / "mne_subjects"
    subjects.mkdir(parents=True, exist_ok=True)
    fsaverage = Path(mne.datasets.fetch_fsaverage(subjects_dir=subjects))
    for hemi in ("lh", "rh"):
        fetch_atlas_file(fsaverage / "label" / f"{hemi}.{ATLAS}.annot")
    leadfield, counts = build_leadfield(fsaverage, channels, parcels)
    destination = output / "tdbrain_schaefer200_leadfield.npz"
    np.savez_compressed(
        destination, leadfield=leadfield, channels=channels, parcels=parcels,
        source_vertex_counts=counts, spatial_order_check_rho=rho,
        montage="fsaverage_1005", head_template="fsaverage", reference="average",
    )
    print(f"Lead field shape: {leadfield.shape}")
    print(f"Rank: {np.linalg.matrix_rank(leadfield)} | Reference: average")
    print(f"Vertices per parcel: {counts.min()}–{counts.max()}")
    print(f"Saved: {destination}")


if __name__ == "__main__":
    main()
