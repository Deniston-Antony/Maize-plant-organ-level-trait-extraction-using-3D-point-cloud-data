#!/usr/bin/env python3
"""
Combined plant classification + plant structure pipeline.

Takes the 3D point cloud of a single shoot, separates it into stem and individual
leaves without using any labels, checks that separation against a manually
labelled ground truth (IoU), and extracts the plant skeleton to measure traits.

Input
-----
A CloudCompare .bin file with the folders GT / Plant / <plant> / <shoot>, holding
one cloud per leaf and one for the stem. Every point has four ids:
    class_id (1 = plant), plant_id, shoot_id, leaf_id (0 = stem, 1..n = leaves)
where -1 means invalid. All points with the same plant_id and shoot_id are one
shoot, and each shoot is processed as its own plant. The leaf_id is the
ground-truth label. Only the Plant folder is used (not Residual or Soil).
The .bin is read directly, so CloudCompare does not have to be installed.
With --skeleton_only --input, a .las/.ply/.pcd file can be used instead.

Some shoots have no labelled stem or no labelled leaves. They still run, but the
missing IoU is shown as "n/a" and is left out of the mean.

Part A -- Classification + IoU (labels are only used for scoring)
-----------------------------------------------------------------
 1. Preprocess: statistical + radius outlier removal, voxel downsampling,
    normal estimation (the downsampled "work" cloud is used from here on).
 2. Stem / leaf segmentation: the stem axis is the best continuous, nearly
    upright path of cells through the plant (it may lean or bend, and it ends
    where the stem ends; a thin lower stem is added below it). Per-point stem
    score from distance to that axis and verticality (the linearity and
    curvature cues are kept but weigh 0 by default); threshold, region
    growing from confident stem seeds, then cleanup.
 5. Leaf clusters: DBSCAN on leaf points (eps / min_samples adapted to point
    spacing). A large cluster spanning a wide angle around the stem is split
    with KMeans on its angle, but only if every part has its own base at the
    stem. Then the pieces of one leaf are merged again: pieces that continue
    each other end to end, and small pieces far from the stem into the
    nearest leaf.
    Predicted labels are copied back to every original point (nearest
    neighbour) and compared with the ground truth: stem vs stem directly,
    leaves via Hungarian matching that maximises total IoU. The table is
    printed and written to iou_python_vs_bin.csv.

Part B -- Plant structure (skeleton + measurements)
---------------------------------------------------
 1-2, 5. Same preprocessing, segmentation and leaf clustering as above.
 3. k-NN graph over the whole plant.
 4. Stem centerline: Laplacian contraction of the stem points, sliced by height.
 6. Junctions: for each leaf, the point closest to the stem centerline.
 7. Leaf midrib: geodesic (shortest) path from the junction to the leaf tip.
 8. Savitzky-Golay smoothing of stem and leaf skeletons.
 9. Combined plant skeleton as a networkx tree (stem + leaf branches).
10. Measurements: plant height, stem length, number of leaves, and per leaf
    its length, insertion height and stem-leaf angle.
    Leaves are then renumbered to match the ground-truth leaf ids, so the
    structure, classification and GT use the same numbering.

Outputs (<bin folder>/iou_evaluation/<bin name>/<shoot>/, or <output_dir>/<shoot>/)
----------------------------------------------------------------------------------
    iou_python_vs_bin.csv                      IoU per class + mean IoU
    skeleton_output/measurements.csv           plant-level traits
    skeleton_output/leaf_measurements.csv      one row per leaf
    skeleton_output/stem_points.ply, leaf_points.ply, stem_skeleton.ply
    skeleton_output/plant_skeleton_graph.gexf, skeleton_graph_edges.csv
    view.pkl                                   data of the 3D view, used by the window
If all shoots are run, all_shoots.csv next to the shoot folders holds one row per shoot.
A PyVista viewer shows GT | classification | structure side by side
(disable with --no_viewer).

Modes
-----
    no options              opens a window to choose a shoot and run it. On Windows the 3D view
                            is shown inside this window, above the printed output. The button
                            "Run all" does the same as --all and lists the shoots in a table.
                            Select a shoot in the table to see its 3D view next to it
    --plant 1 --shoot 0     runs that shoot directly: Part A + Part B + combined viewer
    --all                   runs every shoot, one after the other and without 3D views, and
                            prints one table with the results of all of them
    --classification_only   Part A only
    --skeleton_only         Part B only (no IoU). With --input, the results go to
                            ./skeleton_output next to this script unless --output_dir is given
    --single_plant          older input without ids: the whole .bin is one plant with one
                            cloud per class (0 = stem, 1..n = leaves). Needs CloudCompare,
                            which exports each cloud to ASC first.

Install
-------
    pip install open3d numpy scipy scikit-learn networkx pyvista laspy

Example
-------
    python copy_of_New_optimized_plant_structure.py
    python copy_of_New_optimized_plant_structure.py --plant 1 --shoot 0
    python copy_of_New_optimized_plant_structure.py --plant 1 --shoot 0 --classification_only
    python copy_of_New_optimized_plant_structure.py --all
    python copy_of_New_optimized_plant_structure.py --bin other_file.bin
    python copy_of_New_optimized_plant_structure.py --skeleton_only --input plant.las
"""

from __future__ import annotations

# ---- Standard library ----
import argparse  # command-line arguments
import contextlib  # leaving out the printed details of each shoot when all shoots are run
import csv  # writing measurement / IoU tables
import ctypes.wintypes  # Windows functions, used to draw the 3D view inside the selection window
import io  # text buffer for those printed details
import math  # acos / degrees for leaf angles
import mmap  # reading the large .bin without loading all of it
import os  # environment variables
import pickle  # saving the data of a 3D view
import queue  # passing output lines to the shoot selection window, and its requests to the 3D viewer
import shutil  # shutil.which() to find CloudCompare on the PATH
import struct  # decoding the numbers stored in the .bin
import subprocess  # running CloudCompare, and one process per run in the shoot selection window
import sys  # command-line arguments, path of this Python
import threading  # reading the output of a run while the window stays responsive
import time  # run time shown in the window
from dataclasses import dataclass, field, replace  # @dataclass containers for config and results
from functools import partial  # a 3D view together with its data
from pathlib import Path  # file paths
from typing import Any  # type hints

# ---- Third-party libraries ----
import laspy  # read .las/.laz point clouds
import networkx as nx  # graphs (plant k-NN graph, final skeleton tree)
import numpy as np  # array maths
import open3d as o3d  # point-cloud filtering, normals, quick 3D viewers
import pyvista as pv  # interactive 3D viewer with labels and key toggles
from scipy.optimize import linear_sum_assignment  # Hungarian matching of predicted leaves to ground-truth leaves
from scipy.signal import savgol_filter  # Savitzky-Golay smoothing of skeleton paths
from scipy.sparse import csr_matrix  # sparse adjacency matrices
from scipy.sparse.csgraph import connected_components, shortest_path  # connected blobs + geodesic (graph) distances
from scipy.spatial import cKDTree  # fast nearest-neighbour search
from sklearn.cluster import DBSCAN, KMeans  # density clustering of leaves; KMeans for splitting merged leaves
from sklearn.neighbors import NearestNeighbors, kneighbors_graph  # k-NN queries and k-NN graphs

# Project root = the nearest folder above this script that contains data/ (or the older P147/)
# (so the script still works if it is moved into a subfolder).
def _find_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for folder in (here, *here.parents):
        if (folder / "data").is_dir() or (folder / "P147").is_dir():
            return folder
    return here.parent  # fallback: one level above this script


_PROJECT_ROOT = _find_project_root()

# Default input when no --bin is given: the labelled plants with class, plant, shoot and leaf ids.
DEFAULT_BIN = _PROJECT_ROOT / "data" / "GT_230705.bin"


# Turn the --bin argument into a real file path.
# Tries: the path as given -> P147/manual_segmented_leaf_file/<name> -> relative to project root -> in data/ -> relative to this script.
def resolve_bin_path(path: Path) -> Path:
    """Resolve .bin path; try project root if relative path is missing."""
    path = Path(path)
    if path.is_file():  # path is already valid
        return path.resolve()

    # Common mistake: path relative to fadly_anna_code instead of project root
    if path.is_absolute():  # absolute but missing: look for the same file name in the default folder
        name = path.name
        alt = _PROJECT_ROOT / "P147" / "manual_segmented_leaf_file" / name
        if alt.is_file():
            return alt.resolve()
        return path

    for base in (_PROJECT_ROOT, _PROJECT_ROOT / "data", Path(__file__).resolve().parent):  # relative path: project root, data/, this script's folder
        candidate = (base / path).resolve()
        if candidate.is_file():
            return candidate
    return path.resolve()  # not found anywhere; main() raises the error


# CloudCompare is only needed for --single_plant, to convert the .bin to ASC text.
# Search order: CLOUDCOMPARE_EXE environment variable -> standard install paths -> anything on the PATH.
def find_cloudcompare_exe() -> Path | None:
    """Locate CloudCompare CLI on Windows, macOS, or Linux."""
    env = os.environ.get("CLOUDCOMPARE_EXE")
    if env:
        p = Path(env)
        if p.is_file():
            return p

    candidates: list[Path] = [
        Path(r"C:\Program Files\CloudCompare\CloudCompare.exe"),
        Path(r"C:\Program Files (x86)\CloudCompare\CloudCompare.exe"),
        Path("/Applications/CloudCompare.app/Contents/MacOS/CloudCompare"),
        Path("/Applications/ccViewer.app/Contents/MacOS/ccViewer"),
        Path("/usr/bin/CloudCompare"),
        Path("/usr/local/bin/CloudCompare"),
        Path("/snap/bin/cloudcompare.CloudCompare"),
    ]
    for name in ("CloudCompare", "cloudcompare", "cloudcompare.CloudCompare"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


# Looked up once when the script starts (None if CloudCompare is not installed).
CLOUDCOMPARE_EXE = find_cloudcompare_exe()

# ---- Colours ----
# Class 0 = stem (green); classes 1..n = leaves, each with a clearly different colour.
def _make_leaf_palette(n: int = 50) -> dict[int, tuple[float, float, float]]:
    """
    Build ``n`` visually distinct leaf RGB colors (class ids 1..n).
    Stem (id 0) is added separately. Uses spaced hues with varying S/V.
    """
    colors: dict[int, tuple[float, float, float]] = {
        0: (0.15, 0.72, 0.22),  # stem - green color
    }
    # Golden-ratio hue walk + alternating sat/val for separation
    phi = 0.618033988749895  # golden-ratio step spreads consecutive hues far apart on the colour wheel
    h = 0.12  # start offset (avoid stem-green clash)
    for i in range(1, n + 1):
        h = (h + phi) % 1.0
        s = 0.55 + 0.40 * ((i % 3) / 2.0)   # 0.55 .. 0.95
        v = 0.75 + 0.20 * ((i % 4) / 3.0)   # 0.75 .. 0.95
        # HSV → RGB
        c = v * s
        x = c * (1.0 - abs((h * 6.0) % 2.0 - 1.0))
        m = v - c
        hi = int(h * 6.0) % 6
        if hi == 0:
            r, g, b = c, x, 0.0
        elif hi == 1:
            r, g, b = x, c, 0.0
        elif hi == 2:
            r, g, b = 0.0, c, x
        elif hi == 3:
            r, g, b = 0.0, x, c
        elif hi == 4:
            r, g, b = x, 0.0, c
        else:
            r, g, b = c, 0.0, x
        colors[i] = (r + m, g + m, b + m)
    return colors


# Global colour tables shared by all viewers.
CLASS_COLORS = _make_leaf_palette(50)  # id -> (r, g, b); 0 = stem, 1..50 = leaves
UNMATCHED_COLOR = (0.55, 0.55, 0.55)  # grey for labels without a colour (e.g. -1 / unmatched)
IOU_TABLE_POSITION = (0.02, 0.58)  # position (fraction of the window) of the IoU table text in PyVista

# Pre-build a colour lookup array for fast vectorised label→RGB
_MAX_CLASS_COLOR = max(CLASS_COLORS) + 1
_COLOR_LUT = np.full((_MAX_CLASS_COLOR + 1, 3), UNMATCHED_COLOR, dtype=np.float64)  # row i = colour of class i, so colours = _COLOR_LUT[labels] in one step
for _cid, _rgb in CLASS_COLORS.items():
    _COLOR_LUT[_cid] = _rgb

# Flat leaf-only palette (50 colors) for cluster / skeleton viewers
_LEAF_PALETTE = np.array(
    [CLASS_COLORS[i] for i in range(1, 51)], dtype=np.float64
)


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class PipelineConfig:
    """All tunable pipeline parameters."""

    # These knobs belong to step 1: cleaning and downsampling the raw scan, then estimating surface normals.
    sor_neighbors: int = 20  # statistical outlier removal neighbors = For each point, look at its 20 nearest neighbors and compute mean distance to them.
    sor_std_ratio: float = 2.0 # Keep a point if its mean distance is within mean + 2σ of the global distribution.
    ror_radius: float = 0.012 # Radius outlier removal = Search ball around each point.
    ror_min_neighbors: int = 8 # If fewer than 8 points fall in that ball, the point is noise.
    voxel_size: float = 0.004 # Grid cell size. All points in a 4 mm cube are replaced by one (usually the centroid).
    normal_radius: float = 0.012 # Fixed neighborhood radius for the PCA (used when adaptive mode is off).
    normal_radius_factor: float = 3.0 # Adaptive radius = 3 × voxel_size = 12 mm. Same scale as normal_radius with the current defaults.
    use_adaptive_normal_radius: bool = True # Use voxel_size * normal_radius_factor instead of the hard-coded normal_radius. If you change voxel size, the normal neighborhood scales with it.
    normal_max_nn: int = 40 # Cap: use at most 40 neighbors even if more fall in the radius. Prevents dense regions from using a huge neighborhood (which blurs normals).

# These knobs belong to step 2: stem vs leaf. After cleaning, the pipeline estimates where the stem axis is, describes each point with local PCA, then scores “how stem-like” it is.
    feature_k: int = 48  # Single-scale k for PCA features. Only used if feature_scales is empty.
    feature_scales: tuple[int, ...] = (20, 40, 80)  # Multi-scale PCA: features are computed with 20, 40 and 80 neighbours and averaged. Small k = fine detail, large k = robust to noise.
    stem_radial_max: float = 0.020 # 2 cm nominal stem radius (was 3.45 cm; the labelled stems are 1-1.5 cm in radius, so leaf bases became stem). Points farther than this are unlikely stem.
    stem_radial_cap_factor: float = 1.5  # Adaptive stem radius may not exceed 1.5 x stem_radial_max (3 cm).
    stem_radial_floor_factor: float = 0.85  # Adaptive stem radius may not drop below 0.85 x stem_radial_max (1.7 cm).
    use_adaptive_stem_radius: bool = True # Estimate radius from this plant instead of always using stem_radial_max.
    adaptive_stem_radius_sigma: float = 1.0  # Adaptive radius = median + 1.0 x std of the distances of the innermost 30% of lower-plant points.
    # PCA eigenvalues : https://mathformachines.com/posts/eigenvalues-and-singular-values/ 
    stem_verticality_min: float = 0.55 # Surface should be more vertical than horizontal. Filters flat leaf blades.
    stem_linearity_min: float = 0.35 # Neighborhood should be at least somewhat line-like. Soft gate; seeds later use a stricter 0.60.
    stem_curvature_max: float = 0.25 # Stem neighborhoods should not be too “3D.” Higher curvature → junction or leaf.
    leaf_planarity_min: float = 0.18 # Enough planar structure to call a point leaf-like.
    root_xy_cell: float = 0.01 # XY bin size. Count points per 1 cm × 1 cm cell.
    root_density_z_frac: float = 0.55 # Only use the bottom 55% of the height range.
    # Stem axis. "path" (default): the best continuous, nearly upright chain of cells through the whole plant (see
    # _path_stem_axis); the stem may lean or bend, and the path also gives the height range of the stem.
    # "vertical": one vertical axis through the densest cell of the lower plant, as before (to compare).
    stem_axis_method: str = "path"  # --stem_axis path|vertical
    stem_path_cell: float = 0.01  # Path search: points are counted in 1 cm x 1 cm cells ...
    stem_path_slice: float = 0.02  # ... per 2 cm of height; the path moves at most one cell sideways per slice.
    stem_path_min_frac: float = 0.25  # A cell adds to a path only above 25% of the fullest cells (99th percentile); emptier cells cost, so the path ends where the stem ends.
    stem_path_move_cost: float = 0.10  # Each sideways step costs 10% of that, so the path stays straight unless the stem leans.
    stem_path_extend_frac: float = 0.10  # The path is then extended down from its lowest point, where cells above 10% of the fullest cells add: a thin lower stem has fewer points than the rest of the plant. 0 = no extension.

    # Stem score = weighted sum of four cues, each scaled to 0..1. Weights are divided by their sum, so they need not add up to 1.
    # Next to the stem only verticality tells stem from leaf in the labelled data; linearity and curvature do not
    # (was 0.40 / 0.30 / 0.20 / 0.10 with threshold 0.58). With 0.5 / 0.5 and threshold 0.5 a point is stem if its
    # verticality score is at least its distance to the axis as a fraction of the stem radius.
    stem_score_weight_radial: float = 0.50  # Weight of 'close to the stem axis'.
    stem_score_weight_linearity: float = 0.0  # Weight of 'neighbourhood is line-like' (stems are long thin cylinders).
    stem_score_weight_curvature: float = 0.0  # Weight of 'low curvature' (smooth surface, not a junction).
    stem_score_weight_verticality: float = 0.50  # Weight of 'normal is horizontal' (measured against the axis direction), i.e. the surface runs along the stem.
    stem_score_threshold: float = 0.50  # Points with stem score >= 0.5 are the initial stem candidates.

    # Region growing: start from very confident stem 'seeds' and expand into neighbours that look similar.
    use_region_growing: bool = True  # Turn region growing on/off (--no_region_growing).
    stem_seed_linearity_min: float = 0.60  # Seed points must be strongly line-like.
    stem_seed_curvature_max: float = 0.12  # Seed points must be very smooth.
    stem_seed_radial_frac: float = 0.55  # Seed points must lie within 55% of the stem radius (stem core).
    region_grow_k: int = 16  # Number of neighbours checked around each grown point.
    region_grow_normal_sim_min: float = 0.75  # Neighbour joins only if the dot product of the normals is >= 0.75 (max ~41 deg apart).
    region_grow_curvature_sim: float = 0.08  # Max curvature difference between a point and its neighbour.
    region_grow_linearity_sim: float = 0.15  # Max linearity difference between a point and its neighbour.
    region_grow_radial_sim: float = 0.012  # Max difference in distance from the stem axis (1.2 cm).

    # Clean-up of leaf points after segmentation.
    min_leaf_component_size: int = 50  # Connected leaf blobs with fewer than 50 points are dropped as noise.
    leaf_component_graph_k: int = 12  # k of the k-NN graph used to find those connected leaf blobs.

    # Step 3: k-NN graph over the whole plant.
    graph_k: int = 12  # Each point is linked to its 12 nearest neighbours.
    graph_max_edge: float = 0.07  # Edges longer than 7 cm are removed (also used when finding leaf blobs above).

    # Step 4: stem centerline via Laplacian contraction (shrinks the stem points onto their centre line).
    laplacian_k: int = 16  # Neighbours used for the local mean in each contraction step.
    laplacian_iterations: int = 35  # Number of contraction iterations. More = thinner skeleton.
    laplacian_contract: float = 0.55  # How far each point moves toward its neighbours' mean per iteration (0..1).
    laplacian_volume: float = 0.12  # Pull back toward the original position each iteration, so the stem does not collapse to one point.
    stem_z_step: float = 0.008  # Contracted stem is cut into 8 mm height slices; each slice's mean is one centerline point.
    stem_smooth_window: int = 5  # Moving-average window (points) for smoothing the centerline in X and Y.

    # Step 5: splitting leaf points into individual leaves (DBSCAN, angular split, then merging the pieces of one leaf).
    leaf_cluster_eps: float = 0.028  # DBSCAN radius (2.8 cm) when adaptive DBSCAN is off. In adaptive mode eps is at least half of this.
    leaf_cluster_min_points: int = 25  # DBSCAN min_samples (non-adaptive) and the minimum size for a cluster to be kept.
    leaf_max_clusters: int = 50  # Keep at most the 50 largest clusters (the palette has 50 colours).
    use_adaptive_dbscan: bool = True  # Derive eps / min_samples from this cloud's point spacing instead of the fixed values.
    dbscan_eps_nn_factor: float = 2.5  # Adaptive eps candidate = 2.5 x median nearest-neighbour distance.
    dbscan_eps_voxel_factor: float = 4.0  # Adaptive eps candidate = 4 x voxel_size (16 mm). The largest candidate is used.
    split_nearby_leaves: bool = True  # Split clusters that contain several touching leaves, using their direction around the stem.
    leaf_split_min_cluster_size: int = 3000  # Only clusters with >= 3000 points are considered for splitting.
    leaf_split_min_angle_deg: float = 30.0  # Only split if the cluster spans >= 30 deg around the stem; the centres of the parts must be >= 0.6 x 30 = 18 deg apart.
    leaf_split_max_k: int = 3  # Try splitting into at most 3 parts (KMeans with k = 3, then k = 2).
    leaf_split_min_radius_factor: float = 2.0  # Points closer than 2 x stem radius to the stem axis are left out of the angles (there a few cm sideways is a large angle).
    leaf_split_min_base_sep: float = 0.04  # Keep a split only if every part has its own base at the stem and the bases are >= 4 cm apart (one leaf cut in two has one base).
    leaf_stem_attach_factor: float = 2.0  # A piece 'touches the stem' if >= 10 of its points are within 2 x stem radius of the stem axis; those points are its base.

    # Step 5, merge: join the pieces of one leaf (cut apart by gaps in the scan, or by the split above).
    merge_leaf_pieces: bool = True  # Turn the merge on/off (--no_merge_leaf_pieces).
    leaf_merge_max_gap: float = 0.07  # Largest gap (7 cm) a merge may bridge. Keep it below leaf_graph_max_edge, so the midrib can cross it.
    leaf_merge_max_angle_deg: float = 90.0  # The directions of the two pieces where they face each other may differ by at most this. 90 = no limit (a direction has no sign, so the angle is 0..90): a curved leaf can turn ~90 deg across a gap, so the offset below decides.
    leaf_merge_max_offset: float = 0.045  # The pieces must lie end to end: at most 4.5 cm sideways from their common direction, not side by side.
    leaf_merge_end_length: float = 0.15  # The direction of a piece is measured on its points within 15 cm of the other piece.
    leaf_merge_min_elongation: float = 2.0  # That direction is used only if those points are clearly long and narrow (variance along / across >= 2).
    leaf_orphan_min_dist: float = 0.10  # A piece is 'far from the stem' if its nearest point is >= 10 cm from the stem axis; only such pieces join the nearest leaf without a direction match.
    leaf_orphan_max_frac: float = 0.5  # A far piece joins the nearest leaf only if it has < 0.5 x the points of the largest piece; bigger ones stay separate.
    leaf_small_piece_points: int = 100  # A cluster with fewer points than this that comes within leaf_small_piece_dist of the stem axis is a bit of stem or of a leaf base, not a leaf: its points join the nearest leaf (within leaf_merge_max_gap). 0 = off.
    leaf_small_piece_dist: float = 0.05  # See leaf_small_piece_points.
    leaf_small_piece_gap: float = 0.02  # Such a piece is absorbed only if its nearest point is at most this far (2 cm) from a leaf, i.e. it touches the leaf. 0 = leaf_merge_max_gap.
    leaf_stem_zone: float = 0.035  # Radius (3.5 cm) that the split and merge use as 'stem radius' (bases, touching the stem). Leaf bases next to the stem reach further out than the stem itself. 0 = the stem radius of step 2.

    # Step 7: leaf midrib = geodesic path from the junction to the leaf tip.
    leaf_graph_k: int = 18  # k of the per-leaf k-NN graph used to find the midrib path.
    leaf_graph_max_edge: float = 0.075  # Edges longer than 7.5 cm are removed from the leaf graph.

    # Step 8: skeleton smoothing.
    smooth_window: int = 7  # Savitzky-Golay window length (points) for the stem and leaf skeletons.
    smooth_polyorder: int = 2  # Polynomial order of the filter (2 = local quadratic fit).

    # Step 10: leaf width / area. The leaf is cut into slices along its midrib.
    leaf_width_slice: float = 0.01  # Slice length along the midrib (1 cm).
    leaf_width_min_slice_points: int = 5  # Slices with fewer points are skipped (width 0).
    leaf_width_percentile: float = 2.0  # Width = spread between the 2nd and 98th percentile of side offsets (ignores stray points).

    # Folder where PLY / CSV / GEXF results are written (default: ./skeleton_output next to this script).
    output_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / "skeleton_output"
    )


# ---- Result containers: each pipeline step returns one of these ----
# Output of step 1.
@dataclass
class PreprocessResult:
    xyz_raw: np.ndarray  # input points (centred), shape (N, 3)
    xyz_clean: np.ndarray  # after SOR + ROR outlier removal (full resolution)
    xyz_work: np.ndarray  # voxel-downsampled cloud; most later steps run on this
    normals: np.ndarray  # unit surface normal for each xyz_work point
    pcd_clean: o3d.geometry.PointCloud  # Open3D cloud of xyz_clean
    pcd_work: o3d.geometry.PointCloud  # Open3D cloud of xyz_work (with normals)
    rgb_raw: np.ndarray | None = None  # original colours (0..1), if the file had any
    rgb_work: np.ndarray | None = None  # colours of the downsampled cloud


# Per-point shape descriptors from PCA of each point's neighbourhood (eigenvalues l1 >= l2 >= l3).
@dataclass
class PCAFeatures:
    linearity: np.ndarray  # (l1 - l2) / l1 -> high for line-like shapes (stem)
    planarity: np.ndarray  # (l2 - l3) / l1 -> high for flat shapes (leaf blade)
    scattering: np.ndarray  # l3 / l1 -> high for blob-like / noisy shapes
    curvature: np.ndarray  # l3 / (l1 + l2 + l3) -> high at junctions and edges
    omnivariance: np.ndarray  # (l1 * l2 * l3) ** (1/3)
    anisotropy: np.ndarray  # (l1 - l3) / l1
    eigenentropy: np.ndarray  # entropy of the normalised eigenvalues (disorder)
    surface_variation: np.ndarray  # same value as curvature


# Output of step 2 (stem / leaf split). All arrays are per point of xyz_work.
@dataclass
class SegmentationResult:
    stem_mask: np.ndarray  # True = stem point
    leaf_mask: np.ndarray  # True = leaf point
    stem_points: np.ndarray  # xyz_work[stem_mask]
    leaf_points: np.ndarray  # xyz_work[leaf_mask]
    verticality: np.ndarray  # 1 - |normal_z|: 1 = vertical surface, 0 = horizontal
    planarity: np.ndarray  # PCA planarity
    linearity: np.ndarray  # PCA linearity
    curvature: np.ndarray  # PCA curvature
    scattering: np.ndarray  # PCA scattering
    stem_xy: np.ndarray  # estimated (x, y) of the stem axis
    stem_score: np.ndarray | None = None  # weighted stem score (0..1)
    radial: np.ndarray | None = None  # horizontal distance of each point to the stem axis (m)
    verticality_deg: np.ndarray | None = None  # angle between the normal and the stem axis direction (deg)
    stem_radius: float = 0.0  # estimated stem radius (m); the leaf split and merge measure the distance to the stem in this unit
    stem_axis: np.ndarray | None = None  # stem axis, (M, 3) points from bottom to top (see stem_axis_method)


# Output of step 4: ordered stem centerline, bottom to top.
@dataclass
class StemSkeletonResult:
    points: np.ndarray  # (M, 3) centerline points
    ordered_indices: list[int]  # 0..M-1


# Output of step 5.
@dataclass
class LeafClusterResult:
    clusters: list[np.ndarray]  # one (Ni, 3) array per leaf, largest first
    labels: np.ndarray  # raw DBSCAN label per leaf point (-1 = noise)
    n_dbscan: int = 0  # number of DBSCAN clusters, before the split and the merge
    n_split: int = 0  # number of clusters after the split, before the merge


# Output of step 7 (only leaves for which a midrib path was found).
@dataclass
class LeafSkeletonResult:
    junctions: np.ndarray  # (L, 3) point where each leaf attaches to the stem
    junction_stem_indices: np.ndarray  # index of the nearest stem-centerline point for each junction
    paths: list[np.ndarray]  # midrib path per leaf, ordered junction -> tip
    tips: np.ndarray  # (L, 3) last point of each path
    cluster_indices: list[int]  # which leaf cluster each path came from


# Output of step 9: the whole plant as one tree graph.
@dataclass
class PlantSkeletonGraph:
    graph: nx.Graph  # nodes = skeleton points, edges = stem / leaf segments
    node_positions: np.ndarray  # xyz of every node (row = node id)
    node_roles: list[str]  # 'stem_base', 'stem', 'stem_top', 'leaf_midrib' or 'leaf_tip'
    stem_edge_indices: list[tuple[int, int]]  # stem edges as (node_a, node_b)
    leaf_edge_indices: list[tuple[int, int]]  # leaf edges as (node_a, node_b)


# Output of step 10: plant traits.
@dataclass
class Measurements:
    stem_length_m: float  # length along the smoothed stem centerline
    leaf_lengths_m: list[float]  # geodesic midrib length per leaf
    n_leaves: int  # number of leaf skeletons
    insertion_heights_m: list[float]  # junction height above the lowest plant point, per leaf
    leaf_angles_deg: list[float]  # angle between stem direction and leaf start direction, per leaf
    total_skeleton_length_m: float  # stem length + all leaf lengths
    plant_bottom_z_m: float = 0.0  # z of the lowest point (height reference)
    plant_height_m: float = 0.0  # highest z - lowest z
    leaf_widths_m: list[float] = field(default_factory=list)  # max width across the midrib, per leaf
    leaf_mean_widths_m: list[float] = field(default_factory=list)  # mean width over the slices, per leaf
    leaf_areas_m2: list[float] = field(default_factory=list)  # one-sided leaf area (sum of slice width x slice length), per leaf


# Everything the structure pipeline produced, bundled together.
@dataclass
class PipelineResult:
    preprocess: PreprocessResult
    segmentation: SegmentationResult
    plant_graph: nx.Graph
    stem_skeleton: StemSkeletonResult
    leaf_clusters: LeafClusterResult
    leaf_skeleton: LeafSkeletonResult
    smoothed_stem: np.ndarray
    smoothed_leaf_paths: list[np.ndarray]
    skeleton_graph: PlantSkeletonGraph
    measurements: Measurements


# =============================================================================
# Step 1 – Load & preprocess
# =============================================================================


# CloudCompare's own .bin format (file starts with 'CCB2') cannot be read from Python.
# If such a file is given, look for a .las with the same name in a few likely places and use that instead.
def _resolve_readable_cloud_path(path: Path) -> Path:
    path = Path(path)
    if path.suffix.lower() != ".bin":  # not a .bin: use as-is
        return path
    if not path.is_file():
        return path
    head = path.read_bytes()[:4]  # the first 4 bytes identify the file format
    if head != b"CCB2":
        return path

    candidates = [
        path.with_suffix(".las"),
        path.parent / f"{path.stem}.las",
        path.parent.parent / "old segmented_files" / f"{path.stem}.las",
        Path(__file__).resolve().parent / "P147" / "230621pc_kinematic_calibration"
        / "old segmented_files" / f"{path.stem}.las",
    ]
    for cand in candidates:
        if cand.is_file():
            print(
                f"    Note: CloudCompare .bin is not readable in Python; "
                f"using LAS instead:\n      {cand}"
            )
            return cand
    raise ValueError(
        f"CloudCompare .bin file cannot be loaded directly: {path}\n"
        "Export the cloud to .las/.ply in CloudCompare, or place a matching "
        f"{path.stem}.las next to the .bin / in old segmented_files."
    )


# Load a .las/.laz/.ply/.pcd file -> (xyz, rgb). Points are shifted so that their mean is at the origin.
def load_point_cloud(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    path = _resolve_readable_cloud_path(Path(path))
    suffix = path.suffix.lower()
    rgb: np.ndarray | None = None
    if suffix in {".las", ".laz"}:
        las = laspy.read(str(path))
        xyz = np.column_stack(
            (np.asarray(las.x), np.asarray(las.y), np.asarray(las.z))
        ).astype(np.float64)
        if hasattr(las, "red") and hasattr(las, "green") and hasattr(las, "blue"):
            rgb = np.column_stack(
                (np.asarray(las.red, dtype=np.float64),
                 np.asarray(las.green, dtype=np.float64),
                 np.asarray(las.blue, dtype=np.float64))
            )
            if rgb.max() > 1.0:  # rescale to 0..1 (assumes 8-bit colours; 16-bit values are clipped later)
                rgb /= 255.0
    elif suffix in {".ply", ".pcd"}:
        pcd = o3d.io.read_point_cloud(str(path))
        if len(pcd.points) == 0:
            raise ValueError(f"No points in {path}")
        xyz = np.asarray(pcd.points, dtype=np.float64)
        if pcd.has_colors():
            rgb = np.asarray(pcd.colors, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported format: {suffix} ({path})")
    xyz -= xyz.mean(axis=0)  # centre the cloud at the origin
    return xyz, rgb


# Normal-estimation radius: normal_radius_factor x voxel_size in adaptive mode, otherwise the fixed normal_radius.
def _effective_normal_radius(cfg: PipelineConfig) -> float:
    if cfg.use_adaptive_normal_radius:
        return cfg.normal_radius_factor * cfg.voxel_size
    return cfg.normal_radius


# Step 1 main function.
def preprocess_point_cloud(
    xyz: np.ndarray,
    cfg: PipelineConfig,
    rgb: np.ndarray | None = None,
) -> PreprocessResult:
    """SOR -> ROR -> voxel downsample; estimate normals on the work cloud."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    if rgb is not None and len(rgb) == len(xyz):
        pcd.colors = o3d.utility.Vector3dVector(np.clip(rgb, 0.0, 1.0))

    # Statistical outlier removal: drop points whose mean neighbour distance is unusually large.
    pcd, _ = pcd.remove_statistical_outlier(
        nb_neighbors=cfg.sor_neighbors, std_ratio=cfg.sor_std_ratio,
    )
    # Radius outlier removal: drop points with too few neighbours inside ror_radius.
    pcd, _ = pcd.remove_radius_outlier(
        nb_points=cfg.ror_min_neighbors, radius=cfg.ror_radius,
    )

    # Voxel downsampling -> 'work' cloud (fewer points, faster later steps).
    pcd_work = pcd.voxel_down_sample(cfg.voxel_size)
    # Surface normals from local PCA within the radius (at most normal_max_nn neighbours).
    normal_radius = _effective_normal_radius(cfg)
    pcd_work.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=normal_radius, max_nn=cfg.normal_max_nn,
        )
    )
    # Make neighbouring normals point the same way; if that fails, point them all toward +Z.
    try:
        pcd_work.orient_normals_consistent_tangent_plane(k=min(20, len(pcd_work.points) - 1))
    except RuntimeError:
        pcd_work.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 1.0]))

    xyz_clean = np.asarray(pcd.points, dtype=np.float64)  # full-resolution cleaned points
    xyz_work = np.asarray(pcd_work.points, dtype=np.float64)  # downsampled points
    normals = np.asarray(pcd_work.normals, dtype=np.float64)

    rgb_work: np.ndarray | None = None
    if pcd_work.has_colors():
        rgb_work = np.asarray(pcd_work.colors, dtype=np.float64)

    return PreprocessResult(
        xyz_raw=xyz, xyz_clean=xyz_clean, xyz_work=xyz_work,
        normals=normals, pcd_clean=pcd, pcd_work=pcd_work,
        rgb_raw=rgb, rgb_work=rgb_work,
    )


# Quick Open3D view of the cleaned cloud (grey).
def visualize_preprocessed(prep: PreprocessResult, title: str = "Cleaned point cloud") -> None:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(prep.xyz_clean)
    pcd.paint_uniform_color([0.7, 0.7, 0.7])
    o3d.visualization.draw_geometries([pcd], window_name=title, width=1280, height=800)


# =============================================================================
# Step 2 – Stem / leaf segmentation
# =============================================================================

STEM_DIRECTION = np.array([0.0, 0.0, 1.0], dtype=np.float64)  # the stem is assumed to grow along +Z


# Estimate the stem's (x, y) position: in the lower part of the plant the stem is the densest spot.
# Bin the lower points into root_xy_cell cells and return the mean (x, y) of the fullest cell.
def _stem_xy_from_density(xyz: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    z0, z1 = float(xyz[:, 2].min()), float(xyz[:, 2].max())
    z_cut = z0 + cfg.root_density_z_frac * (z1 - z0)  # only the bottom root_density_z_frac of the plant height
    low = xyz[xyz[:, 2] <= z_cut]
    if len(low) < 10:
        low = xyz
    cell = cfg.root_xy_cell
    keys = np.floor(low[:, :2] / cell).astype(np.int64)  # grid-cell index of every point
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)  # number of points per cell
    best = int(np.argmax(counts))  # the fullest cell
    mask = inv == best
    return low[mask, :2].mean(axis=0)


# Stem axis as the best path through the plant, found by dynamic programming over all heights at once.
# The points are counted per stem_path_cell cell and stem_path_slice slice, each weighted by 1 - |normal z|: a stem
# has upright surfaces (horizontal normals), most leaf surfaces do not. Each cell is summed with its 8 neighbours,
# so a stem wider than one cell counts as a whole. A path goes up one slice at a time and moves at most one cell
# sideways per slice (stem_path_move_cost per move). It may start and end at any height: cells below
# stem_path_min_frac of the fullest cells cost instead of adding, so the best path covers the stem and stops above
# it. Greedy tracking slice by slice can be pulled onto a leaf base; the best path over the whole height rarely is.
# Returns the axis as (M, 3) points from bottom to top, each at the weighted mean (x, y) of its points within 2 cm.
def _path_stem_axis(xyz: np.ndarray, normals: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    weight = 1.0 - np.abs(normals[:, 2])
    cell, dz = cfg.stem_path_cell, cfg.stem_path_slice
    lo = xyz.min(axis=0)
    ij = np.floor((xyz[:, :2] - lo[:2]) / cell).astype(int)
    k = np.floor((xyz[:, 2] - lo[2]) / dz).astype(int)
    nz, nx, ny = k.max() + 1, ij[:, 0].max() + 1, ij[:, 1].max() + 1
    raw = np.zeros((nz, nx, ny))
    np.add.at(raw, (k, ij[:, 0], ij[:, 1]), weight)
    score = np.zeros_like(raw)  # each cell plus its 8 neighbours
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            score[:, max(0, di):nx + min(0, di), max(0, dj):ny + min(0, dj)] += \
                raw[:, max(0, -di):nx + min(0, -di), max(0, -dj):ny + min(0, -dj)]
    ref = float(np.percentile(score[score > 0], 99)) if np.any(score > 0) else 1.0
    gain = score - cfg.stem_path_min_frac * ref
    move_cost = cfg.stem_path_move_cost * ref
    moves = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)]
    best = np.empty_like(gain)  # best total of a path that ends in this cell
    came = np.full(gain.shape, -1, dtype=np.int8)  # move that led here; -1 = the path starts here
    best[0] = gain[0]
    for z in range(1, nz):
        cand = np.full((len(moves), nx, ny), -np.inf)
        for m, (di, dj) in enumerate(moves):
            cand[m, max(0, di):nx + min(0, di), max(0, dj):ny + min(0, dj)] = (
                best[z - 1, max(0, -di):nx + min(0, -di), max(0, -dj):ny + min(0, -dj)] - (move_cost if di or dj else 0.0))
        arg = np.argmax(cand, axis=0)
        prev = np.take_along_axis(cand, arg[None], axis=0)[0]
        extend = prev > 0.0  # continue a path from below only if that path has gained something
        best[z] = gain[z] + np.where(extend, prev, 0.0)
        came[z] = np.where(extend, arg, -1)
    z, i, j = (int(v) for v in np.unravel_index(int(np.argmax(best)), best.shape))
    path = [(z, i, j)]
    while came[z, i, j] >= 0 and z > 0:
        di, dj = moves[came[z, i, j]]
        z, i, j = z - 1, i - di, j - dj
        path.append((z, i, j))
    path.reverse()  # bottom to top
    if cfg.stem_path_extend_frac > 0 and path[0][0] > 0:
        path = _extend_path_down(path, score - cfg.stem_path_extend_frac * ref, moves, move_cost) + path
    axis = []
    for z, i, j in path:
        centre = lo + np.array([(i + 0.5) * cell, (j + 0.5) * cell, (z + 0.5) * dz])
        near = (np.abs(xyz[:, 2] - centre[2]) <= dz / 2) & (np.linalg.norm(xyz[:, :2] - centre[:2], axis=1) <= 2 * cell)
        if np.count_nonzero(near) >= 3 and weight[near].sum() > 0:
            centre[:2] = np.average(xyz[near, :2], axis=0, weights=weight[near])
        axis.append(centre)
    axis = np.asarray(axis)
    if len(axis) == 1:
        axis = np.vstack([axis - [0.0, 0.0, dz / 2], axis + [0.0, 0.0, dz / 2]])
    w = min(5, len(axis) if len(axis) % 2 else len(axis) - 1)
    if w >= 3:
        for d in (0, 1):
            axis[:, d] = savgol_filter(axis[:, d], w, 1)
    return axis


# Extension of the path below its lowest cell (z_b, i_b, j_b): the best chain of cells that goes down from there,
# one slice at a time and at most one cell sideways per slice, by the same rules as the path itself but with its own
# gain (gain_low). It may stop at any slice; it is kept only if its total gain is positive.
def _extend_path_down(path: list, gain_low: np.ndarray, moves: list, move_cost: float) -> list:
    z_b, i_b, j_b = path[0]
    nx, ny = gain_low.shape[1], gain_low.shape[2]
    down = np.full((z_b + 1, nx, ny), -np.inf)  # best total of a chain from the path down to this cell
    down[z_b, i_b, j_b] = 0.0
    came = np.zeros((z_b, nx, ny), dtype=np.int8)
    for z in range(z_b - 1, -1, -1):
        cand = np.full((len(moves), nx, ny), -np.inf)
        for m, (di, dj) in enumerate(moves):
            cand[m, max(0, di):nx + min(0, di), max(0, dj):ny + min(0, dj)] = (
                down[z + 1, max(0, -di):nx + min(0, -di), max(0, -dj):ny + min(0, -dj)] - (move_cost if di or dj else 0.0))
        came[z] = np.argmax(cand, axis=0)
        down[z] = gain_low[z] + np.take_along_axis(cand, came[z][None].astype(np.int64), axis=0)[0]
    z, i, j = (int(v) for v in np.unravel_index(int(np.argmax(down[:z_b])), down[:z_b].shape))
    if not down[z, i, j] > 0.0:
        return []
    ext = [(z, i, j)]
    while z < z_b - 1:
        di, dj = moves[came[z, i, j]]
        z, i, j = z + 1, i - di, j - dj
        ext.append((z, i, j))
    return ext


# Axis (x, y) and unit direction at the height of each point (linear between the axis points, constant beyond the ends).
def _axis_at(axis: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xy = np.column_stack([np.interp(z, axis[:, 2], axis[:, d]) for d in (0, 1)])
    tangents = np.gradient(axis, axis=0) if len(axis) > 1 else np.array([[0.0, 0.0, 1.0]])
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
    direction = np.column_stack([np.interp(z, axis[:, 2], tangents[:, d]) for d in range(3)])
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
    return xy, direction


# Horizontal offset (x, y) of each point from the stem axis at the point's own height.
def _offset_from_axis(points: np.ndarray, axis: np.ndarray) -> np.ndarray:
    return points[:, :2] - _axis_at(axis, points[:, 2])[0]


# PCA shape features at several neighbourhood sizes, averaged over the scales.
def _compute_multiscale_pca_features(
    xyz: np.ndarray,
    scales: tuple[int, ...],
) -> tuple[PCAFeatures, np.ndarray]:
    """
    OPTIMISED: Vectorised batch SVD on stacked neighbourhood matrices.

    Instead of calling _pca_descriptors_from_neighbors once per point (Python
    loop over ~7000 points × 3 scales), we gather all neighbourhoods into a
    single (N, k, 3) array, subtract means in bulk, run np.linalg.svd on the
    entire batch, and compute all descriptors via vectorised NumPy.
    """
    n = len(xyz)
    keys = (
        "linearity", "planarity", "scattering", "curvature",
        "omnivariance", "anisotropy", "eigenentropy", "surface_variation",
    )
    accum = {k: np.zeros(n, dtype=np.float64) for k in keys}  # running sum of each feature over the scales
    counts = np.zeros(n, dtype=np.int32)  # number of scales that gave a valid result, per point
    nn_idx = np.zeros((n, 1), dtype=np.int64)

    for k_scale in scales:  # e.g. 20, 40 and 80 neighbours
        k_eff = min(k_scale, n)
        if k_eff < 4:
            continue
        nn = NearestNeighbors(n_neighbors=k_eff).fit(xyz)  # k nearest neighbours of every point
        _, idx = nn.kneighbors(xyz)
        if k_scale == max(scales):  # keep the neighbour indices of the largest scale to return
            nn_idx = idx

        # Batch: gather all neighbourhoods → (n, k_eff, 3)
        nb = xyz[idx]  # (n, k_eff, 3)
        nb_centered = nb - nb.mean(axis=1, keepdims=True)  # (n, k_eff, 3)

        # Batch SVD → singular values shape (n, min(k_eff, 3))
        try:
            s = np.linalg.svd(nb_centered, compute_uv=False)
        except np.linalg.LinAlgError:
            continue

        # covariance eigenvalues = squared singular values, sorted l1 >= l2 >= l3
        evals = np.sort(s ** 2, axis=1)[:, ::-1]  # (n, min(k_eff, 3))
        if evals.shape[1] < 3:
            continue

        l1, l2, l3 = evals[:, 0], evals[:, 1], evals[:, 2]  # largest, middle and smallest eigenvalue per point
        l1_safe = l1 + 1e-12  # tiny epsilon avoids division by zero
        total = l1 + l2 + l3 + 1e-12
        probs = evals[:, :3] / total[:, None]  # eigenvalues as fractions of their total (for the entropy)
        probs = np.clip(probs, 1e-12, 1.0)

        valid = l1 > 1e-15  # skip degenerate neighbourhoods (all points identical)
        # Standard eigenvalue-based shape descriptors (see PCAFeatures).
        linearity = np.where(valid, (l1 - l2) / l1_safe, 0.0)
        planarity = np.where(valid, (l2 - l3) / l1_safe, 0.0)
        scattering = np.where(valid, l3 / l1_safe, 0.0)
        curvature_arr = np.where(valid, l3 / total, 0.0)
        omni = np.where(valid, (l1 * l2 * l3) ** (1.0 / 3.0), 0.0)
        aniso = np.where(valid, (l1 - l3) / l1_safe, 0.0)
        entropy = np.where(valid, -np.sum(probs * np.log(probs), axis=1), 0.0)
        surf_var = curvature_arr

        # Add this scale's values to the running sums.
        accum["linearity"] += linearity
        accum["planarity"] += planarity
        accum["scattering"] += scattering
        accum["curvature"] += curvature_arr
        accum["omnivariance"] += omni
        accum["anisotropy"] += aniso
        accum["eigenentropy"] += entropy
        accum["surface_variation"] += surf_var
        counts += valid.astype(np.int32)

    # Average over the scales.
    for key in keys:
        valid = counts > 0
        accum[key][valid] /= counts[valid]

    return (
        PCAFeatures(
            linearity=accum["linearity"],
            planarity=accum["planarity"],
            scattering=accum["scattering"],
            curvature=accum["curvature"],
            omnivariance=accum["omnivariance"],
            anisotropy=accum["anisotropy"],
            eigenentropy=accum["eigenentropy"],
            surface_variation=accum["surface_variation"],
        ),
        nn_idx,
    )


# Angle (deg) between each surface normal and the stem direction (local axis direction if given, else vertical).
# 90 deg = normal perpendicular to the stem = surface parallel to the stem (typical for the stem).
def _compute_verticality_deg(normals: np.ndarray, directions: np.ndarray | None = None) -> np.ndarray:
    if directions is None:
        nz = np.clip(np.abs(normals @ STEM_DIRECTION), 0.0, 1.0)
    else:
        nz = np.clip(np.abs(np.sum(normals * directions, axis=1)), 0.0, 1.0)
    return np.degrees(np.arccos(nz))


# Estimate this plant's stem radius from the data.
# Take the lower part of the plant, keep the 30% of points closest to the stem axis,
# radius = median + sigma x std of their distances, clipped between the floor and the cap.
def _estimate_adaptive_stem_radius(
    xyz: np.ndarray, radial: np.ndarray, cfg: PipelineConfig,
) -> float:
    if not cfg.use_adaptive_stem_radius:
        return cfg.stem_radial_max
    z0, z1 = float(xyz[:, 2].min()), float(xyz[:, 2].max())
    base_mask = xyz[:, 2] <= z0 + cfg.root_density_z_frac * (z1 - z0)  # lower part of the plant
    base_radial = radial[base_mask]
    if len(base_radial) < 10:
        base_radial = radial
    core_thresh = float(np.percentile(base_radial, 30))  # 30th percentile of the distance to the axis
    core = base_radial[base_radial <= core_thresh]
    if len(core) < 5:
        core = base_radial
    est = float(np.median(core) + cfg.adaptive_stem_radius_sigma * np.std(core))
    floor = cfg.stem_radial_max * cfg.stem_radial_floor_factor
    cap = cfg.stem_radial_max * cfg.stem_radial_cap_factor
    return float(np.clip(est, max(floor, cfg.voxel_size * 2.0), cap))  # never smaller than 2 voxels


# Rescale values linearly to 0..1 (optionally inverted, so that low values -> 1).
def _normalize_01(values: np.ndarray, invert: bool = False) -> np.ndarray:
    vmin, vmax = float(values.min()), float(values.max())
    if vmax - vmin < 1e-12:
        out = np.ones_like(values, dtype=np.float64)
    else:
        out = (values - vmin) / (vmax - vmin)
    return 1.0 - out if invert else out


# Combine four cues into one stem score per point (0..1, higher = more stem-like).
def _compute_stem_scores(
    radial: np.ndarray, linearity: np.ndarray, curvature: np.ndarray,
    verticality_deg: np.ndarray, stem_radius: float, cfg: PipelineConfig,
) -> np.ndarray:
    radial_score = np.clip(1.0 - radial / max(stem_radius, 1e-9), 0.0, 1.0)  # 1 at the axis, 0 at or beyond stem_radius
    linearity_score = _normalize_01(linearity)  # more line-like -> higher
    curvature_score = _normalize_01(curvature, invert=True)  # lower curvature -> higher
    verticality_score = _normalize_01(np.abs(verticality_deg - 90.0), invert=True)  # closer to 90 deg (vertical surface) -> higher

    w_r = cfg.stem_score_weight_radial
    w_l = cfg.stem_score_weight_linearity
    w_c = cfg.stem_score_weight_curvature
    w_v = cfg.stem_score_weight_verticality
    w_sum = w_r + w_l + w_c + w_v
    if w_sum < 1e-12:  # all weights are zero: fall back to the defaults
        w_r, w_l, w_c, w_v = 0.5, 0.0, 0.0, 0.5
        w_sum = 1.0

    return (
        w_r * radial_score + w_l * linearity_score
        + w_c * curvature_score + w_v * verticality_score
    ) / w_sum


# Region growing: start from very confident stem seeds and spread to neighbours
# whose normal, curvature, linearity and distance to the axis are similar.
def _region_grow_stem(
    xyz: np.ndarray, normals: np.ndarray, radial: np.ndarray,
    linearity: np.ndarray, curvature: np.ndarray, planarity: np.ndarray,
    initial_stem: np.ndarray, stem_radius: float, cfg: PipelineConfig,
) -> np.ndarray:
    """
    OPTIMISED region growing: builds k-NN once, uses NumPy masks for
    candidate pre-filtering, then only tests border points each round.
    """
    n = len(xyz)
    stem_mask = initial_stem.copy()

    seed_mask = (  # strict seed conditions
        initial_stem
        & (linearity >= cfg.stem_seed_linearity_min)
        & (curvature <= cfg.stem_seed_curvature_max)
        & (radial <= stem_radius * cfg.stem_seed_radial_frac)
    )
    if not np.any(seed_mask):  # no strict seeds: relax to 'initial stem and close to the axis'
        seed_mask = initial_stem & (radial <= stem_radius * 0.7)
    if not np.any(seed_mask):
        return stem_mask

    k = min(cfg.region_grow_k + 1, n)  # +1 because each point is its own first neighbour
    nn_obj = NearestNeighbors(n_neighbors=k).fit(xyz)
    _, nn_idx = nn_obj.kneighbors(xyz)

    # Pre-compute rejection mask: points that can never be stem
    never_stem = (radial > stem_radius) | (
        (planarity >= cfg.leaf_planarity_min)
        & (curvature > cfg.stem_curvature_max * 0.7)
    )

    queue = list(np.where(seed_mask)[0])  # points still to expand from
    visited = np.zeros(n, dtype=bool)
    visited[queue] = True
    stem_mask[queue] = True

    # Depth-first expansion: take a point, test its neighbours, add the similar ones.
    while queue:
        i = queue.pop()
        ri, ci, li, ni = radial[i], curvature[i], linearity[i], normals[i]
        neighbours = nn_idx[i]
        for j in neighbours:
            j = int(j)
            if visited[j] or never_stem[j]:  # already handled, or can never be stem
                continue
            normal_sim = float(np.dot(ni, normals[j]))  # cosine of the angle between the two normals
            if normal_sim < cfg.region_grow_normal_sim_min:
                continue
            if abs(curvature[j] - ci) > cfg.region_grow_curvature_sim:
                continue
            if abs(linearity[j] - li) > cfg.region_grow_linearity_sim:
                continue
            if abs(radial[j] - ri) > cfg.region_grow_radial_sim:
                continue
            visited[j] = True
            stem_mask[j] = True
            queue.append(j)

    return stem_mask


# Final stem clean-up: drop points outside the stem radius and points that look like leaf surface.
def _refine_stem_mask(
    stem_mask: np.ndarray, radial: np.ndarray, planarity: np.ndarray,
    curvature: np.ndarray, stem_radius: float, cfg: PipelineConfig,
) -> np.ndarray:
    refined = stem_mask.copy()
    refined &= radial <= stem_radius
    leaf_like = (planarity >= cfg.leaf_planarity_min) & (curvature >= cfg.stem_curvature_max * 0.75)
    refined &= ~leaf_like
    return refined


# Remove small isolated groups of leaf points (noise) via connected components of a k-NN graph.
# Removed points become neither stem nor leaf.
def _remove_small_leaf_components(
    xyz: np.ndarray, leaf_mask: np.ndarray, cfg: PipelineConfig,
) -> np.ndarray:
    """OPTIMISED: scipy connected_components instead of manual union-find."""
    leaf_idx = np.where(leaf_mask)[0]
    if len(leaf_idx) < cfg.min_leaf_component_size:
        return leaf_mask

    leaf_pts = xyz[leaf_idx]
    k = min(cfg.leaf_component_graph_k + 1, len(leaf_pts))
    adj = kneighbors_graph(leaf_pts, n_neighbors=k, mode="distance", include_self=False)
    adj = adj.maximum(adj.T)  # make the graph symmetric (undirected)

    # Filter edges by max distance
    cx = adj.tocoo()
    mask = cx.data <= cfg.graph_max_edge  # uses graph_max_edge (7 cm) as the max edge length
    filtered = csr_matrix(
        (cx.data[mask], (cx.row[mask], cx.col[mask])), shape=adj.shape
    )

    n_comp, comp_labels = connected_components(filtered, directed=False)  # label each connected blob
    comp_sizes = np.bincount(comp_labels, minlength=n_comp)

    cleaned = leaf_mask.copy()
    small_comps = np.where(comp_sizes < cfg.min_leaf_component_size)[0]
    for c in small_comps:
        local_idx = np.where(comp_labels == c)[0]
        cleaned[leaf_idx[local_idx]] = False

    return cleaned


# Step 2 main function: label each work point as stem or leaf.
def segment_stem_and_leaf(
    prep: PreprocessResult, cfg: PipelineConfig,
) -> SegmentationResult:
    xyz = prep.xyz_work
    normals = prep.normals
    if cfg.stem_axis_method == "path":
        stem_axis = _path_stem_axis(xyz, normals, cfg)  # also gives the height range of the stem
    else:  # one vertical axis through the densest cell of the lower plant
        base = _stem_xy_from_density(prep.xyz_clean, cfg)
        z0, z1 = float(xyz[:, 2].min()), float(xyz[:, 2].max())
        stem_axis = np.array([[base[0], base[1], z0], [base[0], base[1], z1]])
    stem_xy = stem_axis[0, :2]  # base of the axis
    axis_xy, axis_dir = _axis_at(stem_axis, xyz[:, 2])
    radial = np.linalg.norm(xyz[:, :2] - axis_xy, axis=1)  # distance of every point to the axis at its own height
    if cfg.stem_axis_method == "path":  # above the top or below the start of the path there is no stem
        beyond = (xyz[:, 2] > stem_axis[-1, 2] + cfg.stem_path_slice) | (xyz[:, 2] < stem_axis[0, 2] - cfg.stem_path_slice)
        radial[beyond] = 10.0  # far from any stem (10 m)

    scales = cfg.feature_scales if cfg.feature_scales else (cfg.feature_k,)  # fall back to a single scale if feature_scales is empty
    pca, _ = _compute_multiscale_pca_features(xyz, scales)
    verticality_deg = _compute_verticality_deg(normals, axis_dir)
    verticality = 1.0 - np.abs(normals[:, 2])  # 1 = vertical surface, 0 = horizontal

    # Initial stem = points with a high enough stem score.
    stem_radius = _estimate_adaptive_stem_radius(xyz, radial, cfg)
    stem_score_out = _compute_stem_scores(
        radial, pca.linearity, pca.curvature, verticality_deg, stem_radius, cfg,
    )
    stem_mask = stem_score_out >= cfg.stem_score_threshold

    # Optional: grow the stem from confident seeds.
    if cfg.use_region_growing:
        stem_mask = _region_grow_stem(
            xyz, normals, radial, pca.linearity, pca.curvature,
            pca.planarity, stem_mask, stem_radius, cfg,
        )

    # Remove points that are too far out or look like leaf.
    stem_mask = _refine_stem_mask(
        stem_mask, radial, pca.planarity, pca.curvature, stem_radius, cfg
    )

    # Leaf = not stem AND (flat, or far from the axis, or high curvature).
    leaf_mask = (~stem_mask) & (
        (pca.planarity >= cfg.leaf_planarity_min)
        | (radial > stem_radius * 0.8)
        | (pca.curvature > cfg.stem_curvature_max)
    )
    # Points that are neither: far from the axis -> leaf, otherwise -> stem.
    unassigned = ~(stem_mask | leaf_mask)
    leaf_mask[unassigned & (radial > stem_radius * 0.5)] = True
    stem_mask[unassigned & ~leaf_mask] = True
    leaf_mask = _remove_small_leaf_components(xyz, leaf_mask, cfg)  # drop tiny leaf fragments

    return SegmentationResult(
        stem_mask=stem_mask, leaf_mask=leaf_mask,
        stem_points=xyz[stem_mask], leaf_points=xyz[leaf_mask],
        verticality=verticality, planarity=pca.planarity,
        linearity=pca.linearity, curvature=pca.curvature,
        scattering=pca.scattering, stem_xy=stem_xy,
        stem_score=stem_score_out, radial=radial,
        verticality_deg=verticality_deg, stem_radius=stem_radius, stem_axis=stem_axis,
    )


# Open3D view: stem green, leaves red.
def visualize_segmentation(prep: PreprocessResult, seg: SegmentationResult) -> None:
    geoms: list[o3d.geometry.Geometry] = []
    if np.any(seg.stem_mask):
        p = o3d.geometry.PointCloud()
        p.points = o3d.utility.Vector3dVector(prep.xyz_work[seg.stem_mask])
        p.paint_uniform_color([0.1, 0.85, 0.2])
        geoms.append(p)
    if np.any(seg.leaf_mask):
        p = o3d.geometry.PointCloud()
        p.points = o3d.utility.Vector3dVector(prep.xyz_work[seg.leaf_mask])
        p.paint_uniform_color([0.9, 0.15, 0.15])
        geoms.append(p)
    o3d.visualization.draw_geometries(geoms, window_name="Segmentation (green=stem, red=leaf)", width=1280, height=800)


# =============================================================================
# Step 3 – k-NN graph  (OPTIMISED: bulk edge insertion)
# =============================================================================


# k-NN graph of the whole plant: every point linked to its graph_k nearest neighbours,
# edges longer than graph_max_edge removed. Edge weight = distance in metres.
# (Stored in the result and shown with --show_o3d_steps; the later steps do not use it.)
def build_plant_graph(xyz: np.ndarray, cfg: PipelineConfig) -> nx.Graph:
    k = min(cfg.graph_k + 1, len(xyz))
    adj = kneighbors_graph(xyz, n_neighbors=k, mode="distance", include_self=False)
    cx = adj.tocoo()
    mask = cx.data <= cfg.graph_max_edge
    rows, cols, data = cx.row[mask], cx.col[mask], cx.data[mask]

    g = nx.Graph()
    g.add_nodes_from(range(len(xyz)))
    edges = [
        (int(r), int(c), {"weight": float(w)})
        for r, c, w in zip(rows, cols, data)
    ]
    g.add_edges_from(edges)
    return g


# Show graph edges (random sample of 2000) on top of the point cloud.
def visualize_graph_overlay(xyz: np.ndarray, graph: nx.Graph, sample_edges: int = 2000) -> None:
    pts = [o3d.geometry.PointCloud()]
    pts[0].points = o3d.utility.Vector3dVector(xyz)
    pts[0].paint_uniform_color([0.75, 0.75, 0.75])
    edges = list(graph.edges())
    if len(edges) > sample_edges:
        rng = np.random.default_rng(0)
        edges = [edges[i] for i in rng.choice(len(edges), sample_edges, replace=False)]
    lines = o3d.geometry.LineSet()
    lines.points = o3d.utility.Vector3dVector(xyz)
    lines.lines = o3d.utility.Vector2iVector(np.asarray(edges, dtype=np.int32))
    lines.paint_uniform_color([0.2, 0.2, 0.9])
    o3d.visualization.draw_geometries(pts + [lines], window_name="k-NN graph overlay", width=1280, height=800)


# =============================================================================
# Step 4 – Stem centerline (Laplacian contraction)  OPTIMISED
# =============================================================================


# Laplacian contraction: repeatedly move each point toward the mean of its neighbours,
# which shrinks the stem points onto a thin line along the stem's centre.
# volume_weight pulls points back toward their start so the shape does not collapse.
def laplacian_contract(
    points: np.ndarray, k: int, iterations: int,
    contract_weight: float, volume_weight: float,
) -> np.ndarray:
    """OPTIMISED: vectorised Laplacian via mean of neighbours array."""
    pts = np.asarray(points, dtype=np.float64).copy()
    original = pts.copy()
    n = len(pts)
    if n < 4:
        return pts
    k = min(k + 1, n)
    for _ in range(iterations):
        tree = cKDTree(pts)  # rebuilt each iteration because the points move
        _, nn = tree.query(pts, k=k)
        nn = nn[:, 1:] if k > 1 else nn  # drop the point itself
        # Vectorised: mean of neighbours minus self
        lap = pts[nn].mean(axis=1) - pts
        pts = pts + contract_weight * lap  # move toward the neighbour mean
        pts = (1.0 - volume_weight) * pts + volume_weight * original  # blend back toward the original position
    return pts


# Step 4 main function: stem centerline from bottom to top.
def extract_stem_centerline(
    seg: SegmentationResult, cfg: PipelineConfig,
) -> StemSkeletonResult:
    stem_pts = seg.stem_points
    if len(stem_pts) < 10:
        raise RuntimeError("Too few stem points for centerline extraction.")

    # 1) Contract the stem points onto their centre line.
    contracted = laplacian_contract(
        stem_pts, k=cfg.laplacian_k, iterations=cfg.laplacian_iterations,
        contract_weight=cfg.laplacian_contract, volume_weight=cfg.laplacian_volume,
    )

    # 2) Cut the contracted points into horizontal slices (stem_z_step tall) and take each slice's mean.
    z0, z1 = float(contracted[:, 2].min()), float(contracted[:, 2].max())
    edges = np.arange(z0, z1 + cfg.stem_z_step, cfg.stem_z_step)
    centers: list[np.ndarray] = []
    for i in range(len(edges) - 1):
        band = contracted[(contracted[:, 2] >= edges[i]) & (contracted[:, 2] < edges[i + 1])]
        if len(band) < 2:
            continue
        centers.append(band.mean(axis=0))

    # 3) Too few slices: fall back to ~40 evenly spaced points sorted by height.
    #    Otherwise smooth X and Y with a moving average. At the two ends a straight line is fitted instead
    #    (polynomial order 1), so that the ends stay on the stem.
    if len(centers) < 2:
        order = np.argsort(contracted[:, 2])
        subs = contracted[order][:: max(1, len(contracted) // 40)]
        points = subs
    else:
        points = np.asarray(centers, dtype=np.float64)
        w = min(cfg.stem_smooth_window, len(points))
        if w >= 3 and w % 2 == 1:
            for d in (0, 1):
                points[:, d] = savgol_filter(points[:, d], w, 1)

    # 4) Make Z strictly increasing so the centerline always goes upward.
    for i in range(1, len(points)):
        if points[i, 2] < points[i - 1, 2]:
            points[i, 2] = points[i - 1, 2] + 1e-6

    return StemSkeletonResult(points=points, ordered_indices=list(range(len(points))))


# Open3D view of the stem centerline (blue).
def visualize_stem_skeleton(stem: StemSkeletonResult) -> None:
    pts = o3d.geometry.PointCloud()
    pts.points = o3d.utility.Vector3dVector(stem.points)
    pts.paint_uniform_color([0.1, 0.35, 0.95])
    lines = o3d.geometry.LineSet()
    lines.points = o3d.utility.Vector3dVector(stem.points)
    if len(stem.points) >= 2:
        lines.lines = o3d.utility.Vector2iVector(
            np.asarray([[i, i + 1] for i in range(len(stem.points) - 1)], dtype=np.int32)
        )
    lines.paint_uniform_color([0.1, 0.35, 0.95])
    o3d.visualization.draw_geometries([pts, lines], window_name="Stem skeleton (blue)", width=1280, height=800)


# =============================================================================
# Step 5 – Leaf cluster detection
# =============================================================================


# Choose DBSCAN eps / min_samples from the data:
# eps = largest of (2.5 x median nearest-neighbour distance, 4 x voxel_size, 0.5 x leaf_cluster_eps)
# min_samples = 40% of the median neighbour count within eps (among the 20 nearest),
# clipped to [leaf_cluster_min_points, n/4] and at least 5.
def _adaptive_dbscan_params(leaf: np.ndarray, cfg: PipelineConfig) -> tuple[float, int]:
    if not cfg.use_adaptive_dbscan or len(leaf) < 5:
        return cfg.leaf_cluster_eps, cfg.leaf_cluster_min_points
    k_nn = min(20, len(leaf))
    nn = NearestNeighbors(n_neighbors=k_nn).fit(leaf)
    dists, _ = nn.kneighbors(leaf)
    avg_nn = float(np.median(dists[:, 1])) if dists.shape[1] > 1 else cfg.voxel_size  # median distance to the nearest other point (column 0 is the point itself)
    eps = max(
        cfg.dbscan_eps_nn_factor * avg_nn,
        cfg.dbscan_eps_voxel_factor * cfg.voxel_size,
        cfg.leaf_cluster_eps * 0.5,
    )
    local_count = np.sum(dists <= eps, axis=1)
    local_density = float(np.median(local_count))
    min_samples = int(np.clip(
        local_density * 0.4,
        cfg.leaf_cluster_min_points,
        max(len(leaf) // 4, cfg.leaf_cluster_min_points),
    ))
    min_samples = max(min_samples, 5)
    return eps, min_samples


# Angular width (deg) covered by a set of angles around the stem = 360 deg minus the biggest empty gap.
def _angular_span_deg(angles: np.ndarray) -> float:
    if len(angles) < 2:
        return 0.0
    sorted_a = np.sort(angles)
    gaps = np.diff(np.concatenate([sorted_a, sorted_a[:1] + 2.0 * np.pi]))
    return float(np.degrees(2.0 * np.pi - gaps.max()))


# Smallest separation (deg) between any two of the given angles around the stem.
# On a circle the closest two angles are neighbours in sorted order, so this is the smallest gap between neighbours.
def _min_pairwise_angle_sep_deg(angles: np.ndarray) -> float:
    if len(angles) < 2:
        return 360.0
    sorted_a = np.sort(angles)
    gaps = np.diff(np.concatenate([sorted_a, sorted_a[:1] + 2.0 * np.pi]))
    return float(np.degrees(gaps.min()))


# Base of a leaf piece: the mean of its points within `attach` (horizontal distance) of the stem axis at their height.
# None if fewer than 10 of its points come that close: the piece does not touch the stem and has no base of its own.
# (The 10 keep a few stray points from counting as a base.)
def _leaf_base(points: np.ndarray, stem_axis: np.ndarray, attach: float) -> np.ndarray | None:
    near = np.linalg.norm(_offset_from_axis(points, stem_axis), axis=1) <= attach
    return points[near].mean(axis=0) if np.count_nonzero(near) >= 10 else None


# Split a big cluster that may hold several touching leaves.
# The direction of each point around the stem (its angle in XY) is clustered with KMeans, k = leaf_split_max_k down to 2.
# Points closer than leaf_split_min_radius_factor x stem radius to the axis are left out of the angles: there a few cm
# sideways is a large angle, and a leaf standing up close to the axis would cover almost 360 deg. Afterwards they join
# the part of their nearest outer point. The first k whose parts pass all three checks is kept:
#   1. every part has at least leaf_cluster_min_points points,
#   2. the mean directions of the parts are at least 0.6 x leaf_split_min_angle_deg apart around the stem,
#   3. every part has its own base at the stem (_leaf_base) and the bases are at least leaf_split_min_base_sep apart.
# One leaf cut in two has one base, two leaves stuck together have two. If no k passes, the cluster stays whole.
def _split_cluster_by_stem_angle(
    cluster: np.ndarray, stem_axis: np.ndarray, stem_radius: float, cfg: PipelineConfig,
) -> list[np.ndarray]:
    min_pts = cfg.leaf_cluster_min_points
    if len(cluster) < max(cfg.leaf_split_min_cluster_size, min_pts * 2):
        return [cluster]
    rel = _offset_from_axis(cluster, stem_axis)
    outer = np.hypot(rel[:, 0], rel[:, 1]) >= cfg.leaf_split_min_radius_factor * stem_radius
    outer_idx, inner_idx = np.flatnonzero(outer), np.flatnonzero(~outer)
    if len(outer_idx) < min_pts * 2:
        return [cluster]
    angles = np.arctan2(rel[outer_idx, 1], rel[outer_idx, 0])  # direction of each outer point around the stem axis
    if _angular_span_deg(angles) < cfg.leaf_split_min_angle_deg:
        return [cluster]
    feat = np.column_stack([np.cos(angles), np.sin(angles)])  # angle as (cos, sin) so that 359 deg and 1 deg are close
    # Nearest outer point of every inner point (the same for every k, so it is looked up once).
    if len(inner_idx):
        nearest_outer = cKDTree(cluster[outer_idx]).query(cluster[inner_idx], k=1)[1]
    else:
        nearest_outer = np.empty(0, dtype=int)
    attach = cfg.leaf_stem_attach_factor * stem_radius
    max_k = min(cfg.leaf_split_max_k, len(outer_idx) // min_pts)
    for k in range(max_k, 1, -1):  # most parts first, so that three stuck leaves can come out as three
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(feat)
        labels = np.empty(len(cluster), dtype=int)
        labels[outer_idx] = km.labels_
        labels[inner_idx] = km.labels_[nearest_outer]
        parts = [cluster[labels == i] for i in range(k)]
        if not all(len(p) >= min_pts for p in parts):
            continue
        part_angles = np.arctan2(km.cluster_centers_[:, 1], km.cluster_centers_[:, 0])  # mean direction of each part
        if _min_pairwise_angle_sep_deg(part_angles) < cfg.leaf_split_min_angle_deg * 0.6:
            continue
        bases = [_leaf_base(p, stem_axis, attach) for p in parts]
        if any(b is None for b in bases):
            continue  # a part without a base of its own is a piece of a leaf, not a leaf
        base_sep = min(float(np.linalg.norm(a - b)) for i, a in enumerate(bases) for b in bases[i + 1:])
        if base_sep < cfg.leaf_split_min_base_sep:
            continue
        return parts
    return [cluster]


# Apply the angular split to every cluster, then drop pieces that are too small.
# The parts of a cluster that was split are split once more: KMeans on the whole block may cut off one leaf and leave
# two others stuck together in the other part.
def _split_nearby_leaf_clusters(
    clusters: list[np.ndarray], stem_axis: np.ndarray, stem_radius: float, cfg: PipelineConfig,
) -> list[np.ndarray]:
    if not cfg.split_nearby_leaves:
        return clusters
    split: list[np.ndarray] = []
    for block in clusters:
        parts = _split_cluster_by_stem_angle(block, stem_axis, stem_radius, cfg)
        if len(parts) > 1:
            parts = [p for part in parts for p in _split_cluster_by_stem_angle(part, stem_axis, stem_radius, cfg)]
        split.extend(parts)
    return [c for c in split if len(c) >= cfg.leaf_cluster_min_points]


# One leaf piece during the merge, with what the merge tests need.
@dataclass
class _LeafPiece:
    points: np.ndarray  # (N, 3)
    tree: cKDTree  # nearest-point search in this piece
    lo: np.ndarray  # lower and upper corner of its bounding box, to skip pieces that are far apart cheaply
    hi: np.ndarray
    base: np.ndarray | None  # see _leaf_base; None = the piece does not touch the stem
    stem_dist: float  # horizontal distance of its nearest point to the stem axis


def _make_leaf_piece(points: np.ndarray, stem_axis: np.ndarray, attach: float) -> _LeafPiece:
    return _LeafPiece(
        points, cKDTree(points), points.min(axis=0), points.max(axis=0), _leaf_base(points, stem_axis, attach),
        float(np.linalg.norm(_offset_from_axis(points, stem_axis), axis=1).min()),
    )


# The closest points of two pieces: (distance, point of a, point of b), or (inf, None, None) if they are
# more than max_dist apart.
def _closest_points(
    a: _LeafPiece, b: _LeafPiece, max_dist: float,
) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    if np.linalg.norm(np.maximum(0.0, np.maximum(a.lo - b.hi, b.lo - a.hi))) > max_dist:
        return np.inf, None, None  # even the bounding boxes are too far apart
    small, big = (a, b) if len(a.points) <= len(b.points) else (b, a)
    dist, idx = big.tree.query(small.points, k=1, distance_upper_bound=max_dist)  # inf where nothing is within max_dist
    i = int(np.argmin(dist))
    if not np.isfinite(dist[i]):
        return np.inf, None, None
    p_small, p_big = small.points[i], big.points[idx[i]]
    return (float(dist[i]), p_small, p_big) if small is a else (float(dist[i]), p_big, p_small)


# Direction of a piece next to the point `at`: the main axis (PCA) of its points within `radius` of `at`.
# Returns (unit direction, centre of those points), or None if there are too few of them or they are not clearly
# long and narrow (variance along / across the main axis < min_elongation), because then the direction means little.
def _piece_direction_near(
    piece: _LeafPiece, at: np.ndarray, radius: float, min_elongation: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    patch = piece.points[piece.tree.query_ball_point(at, radius)]
    if len(patch) < 10:
        return None
    centre = patch.mean(axis=0)
    _, s, vt = np.linalg.svd(patch - centre, full_matrices=False)
    if s[0] ** 2 < min_elongation * s[1] ** 2:
        return None
    return vt[0], centre


# Score for joining two pieces (smaller = better), or None if they must stay apart.
# - Two pieces that both touch the stem, with bases at least leaf_split_min_base_sep apart, are two leaves: never joined.
# - Direction rule: the gap between the pieces is at most leaf_merge_max_gap, their directions where they face each
#   other differ by at most leaf_merge_max_angle_deg, and they lie end to end: the line between the centres of their
#   facing ends is at most leaf_merge_max_offset sideways from their common direction (side by side it would be about
#   a leaf width). Score = gap, angle and offset each divided by its limit, summed (0..3).
#   If both directions are known but fail this test, the pieces stay apart (e.g. two leaves side by side).
# - Far-from-stem rule, only if the direction of one of the two pieces is not known (e.g. a small, roundish piece):
#   a piece whose nearest point is at least leaf_orphan_min_dist from the stem axis and that has fewer than
#   leaf_orphan_max_frac x the points of the largest piece joins a piece that touches the stem within
#   leaf_merge_max_gap. (A far piece as big as a whole leaf is more likely a leaf whose base is hidden; a piece just
#   outside the stem may be the base of a leaf of its own.) Score = 3 + gap / limit, so every pair that passes the
#   direction rule goes first, and among the rest the nearest leaf wins.
def _merge_score(a: _LeafPiece, b: _LeafPiece, largest_piece_size: int, cfg: PipelineConfig) -> float | None:
    if a.base is not None and b.base is not None and np.linalg.norm(a.base - b.base) >= cfg.leaf_split_min_base_sep:
        return None
    gap, pa, pb = _closest_points(a, b, cfg.leaf_merge_max_gap)
    if not np.isfinite(gap):
        return None
    # Direction rule.
    end_a = _piece_direction_near(a, pa, cfg.leaf_merge_end_length, cfg.leaf_merge_min_elongation)
    end_b = _piece_direction_near(b, pb, cfg.leaf_merge_end_length, cfg.leaf_merge_min_elongation)
    if end_a is not None and end_b is not None:
        (dir_a, centre_a), (dir_b, centre_b) = end_a, end_b
        if np.dot(dir_a, dir_b) < 0.0:
            dir_b = -dir_b  # a PCA axis has no sign
        angle = math.degrees(math.acos(min(1.0, float(np.dot(dir_a, dir_b)))))
        common = (dir_a + dir_b) / np.linalg.norm(dir_a + dir_b)
        between = centre_b - centre_a
        offset = float(np.linalg.norm(between - np.dot(between, common) * common))
        if angle <= cfg.leaf_merge_max_angle_deg and offset <= cfg.leaf_merge_max_offset:
            return (gap / cfg.leaf_merge_max_gap + angle / cfg.leaf_merge_max_angle_deg
                    + offset / cfg.leaf_merge_max_offset)
        return None  # both directions are known and the pieces do not continue each other: e.g. side by side
    # Far-from-stem rule (only when the direction of one of the pieces is not known).
    for piece, other in ((a, b), (b, a)):
        far = piece.base is None and piece.stem_dist >= cfg.leaf_orphan_min_dist
        small = len(piece.points) < cfg.leaf_orphan_max_frac * largest_piece_size
        if far and small and other.base is not None:
            return 3.0 + gap / cfg.leaf_merge_max_gap
    return None


# Join the pieces of one leaf, the best-scoring pair (see _merge_score) first. After every merge the joined piece is
# scored again against all others, so a chain of pieces can grow into one leaf. Two leaves that each touch the stem
# are never joined, not even through a piece between them, because the joined piece keeps its base.
def _merge_leaf_pieces(
    clusters: list[np.ndarray], stem_axis: np.ndarray, stem_radius: float, cfg: PipelineConfig,
) -> list[np.ndarray]:
    if not cfg.merge_leaf_pieces or len(clusters) < 2:
        return clusters
    attach = cfg.leaf_stem_attach_factor * stem_radius
    pieces = {i: _make_leaf_piece(c, stem_axis, attach) for i, c in enumerate(clusters)}
    largest_piece_size = max(len(c) for c in clusters)  # before merging

    scores: dict[tuple[int, int], float] = {}  # (id, id) -> score, for every pair that may be joined
    ids = list(pieces)
    for n, i in enumerate(ids):
        for j in ids[n + 1:]:
            s = _merge_score(pieces[i], pieces[j], largest_piece_size, cfg)
            if s is not None:
                scores[(i, j)] = s

    next_id = len(clusters)
    while scores:
        i, j = min(scores, key=lambda key: (scores[key], key))  # best pair; a tie goes to the lower ids
        merged = _make_leaf_piece(np.vstack([pieces[i].points, pieces[j].points]), stem_axis, attach)
        del pieces[i], pieces[j]
        scores = {key: s for key, s in scores.items() if i not in key and j not in key}
        for k, piece in pieces.items():
            s = _merge_score(piece, merged, largest_piece_size, cfg)
            if s is not None:
                scores[(k, next_id)] = s
        pieces[next_id] = merged
        next_id += 1
    return [p.points for p in pieces.values()]


# Small clusters next to the stem (fewer than leaf_small_piece_points points, nearest point within
# leaf_small_piece_dist of the axis) that touch a bigger cluster (within leaf_small_piece_gap) are bits of the stem or
# of a leaf base, not leaves: each of their points joins the cluster with the nearest point, if that is within
# leaf_merge_max_gap (points farther away are left out). A small piece that touches no bigger cluster stays a leaf.
def _absorb_small_stem_pieces(
    clusters: list[np.ndarray], stem_axis: np.ndarray, cfg: PipelineConfig,
) -> list[np.ndarray]:
    if cfg.leaf_small_piece_points <= 0 or len(clusters) < 2:
        return clusters
    small = [len(c) < cfg.leaf_small_piece_points
             and float(np.linalg.norm(_offset_from_axis(c, stem_axis), axis=1).min()) <= cfg.leaf_small_piece_dist
             for c in clusters]
    if all(small) or not any(small):
        return clusters
    touch = cfg.leaf_small_piece_gap if cfg.leaf_small_piece_gap > 0 else cfg.leaf_merge_max_gap
    big_tree = cKDTree(np.vstack([c for c, sm in zip(clusters, small) if not sm]))
    absorb = [sm and float(big_tree.query(c, k=1)[0].min()) <= touch for c, sm in zip(clusters, small)]
    if not any(absorb):
        return clusters
    keep = [c for c, ab in zip(clusters, absorb) if not ab]
    loose = np.vstack([c for c, ab in zip(clusters, absorb) if ab])
    owner = np.concatenate([np.full(len(c), i) for i, c in enumerate(keep)])
    dist, idx = cKDTree(np.vstack(keep)).query(loose, k=1)
    take = dist <= cfg.leaf_merge_max_gap
    return [np.vstack([c, loose[take][owner[idx[take]] == i]]) for i, c in enumerate(keep)]


# Step 5 main function: DBSCAN on leaf points -> one cluster per leaf. Then clusters that hold several touching
# leaves are split by their direction around the stem, and pieces that belong to one leaf are merged.
def detect_leaf_clusters(seg: SegmentationResult, cfg: PipelineConfig) -> LeafClusterResult:
    leaf = seg.leaf_points
    if len(leaf) < cfg.leaf_cluster_min_points:
        return LeafClusterResult(clusters=[], labels=np.array([], dtype=int))
    eps, min_samples = _adaptive_dbscan_params(leaf, cfg)
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(leaf)  # -1 = noise
    clusters: list[np.ndarray] = []
    for lab in sorted(set(labels.tolist())):
        if lab < 0:
            continue
        block = leaf[labels == lab]
        if len(block) >= cfg.leaf_cluster_min_points:
            clusters.append(block)
    clusters.sort(key=len, reverse=True)
    n_dbscan = len(clusters)
    stem_radius = seg.stem_radius if seg.stem_radius > 0 else cfg.stem_radial_max
    if cfg.leaf_stem_zone > 0:  # leaf bases reach further out than the thin stem itself
        stem_radius = cfg.leaf_stem_zone
    stem_axis = seg.stem_axis
    if stem_axis is None:  # vertical axis through stem_xy
        stem_axis = np.array([[seg.stem_xy[0], seg.stem_xy[1], 0.0], [seg.stem_xy[0], seg.stem_xy[1], 1.0]])
    clusters = _split_nearby_leaf_clusters(clusters, stem_axis, stem_radius, cfg)
    n_split = len(clusters)
    clusters = _merge_leaf_pieces(clusters, stem_axis, stem_radius, cfg)
    clusters = _absorb_small_stem_pieces(clusters, stem_axis, cfg)
    clusters.sort(key=len, reverse=True)  # largest first; only the leaf_max_clusters largest are kept
    return LeafClusterResult(
        clusters=clusters[: cfg.leaf_max_clusters], labels=labels, n_dbscan=n_dbscan, n_split=n_split,
    )


def cluster_colors(n: int) -> np.ndarray:
    """Return ``n`` leaf colors from the 50-color palette (cycles if n > 50)."""
    if n <= 0:
        return np.empty((0, 3))
    return _LEAF_PALETTE[np.arange(n) % len(_LEAF_PALETTE)]


# Open3D view: each leaf cluster in its own colour.
def visualize_leaf_clusters(clusters: list[np.ndarray]) -> None:
    geoms: list[o3d.geometry.Geometry] = []
    cols = cluster_colors(len(clusters))
    for i, c in enumerate(clusters):
        p = o3d.geometry.PointCloud()
        p.points = o3d.utility.Vector3dVector(c)
        p.paint_uniform_color(cols[i].tolist())
        geoms.append(p)
    o3d.visualization.draw_geometries(geoms, window_name="Leaf clusters", width=1280, height=800)


# =============================================================================
# Step 6 – Stem–leaf junction detection
# =============================================================================


# Junction = the point of each leaf cluster that is closest to the stem centerline.
# Also returns the index of the centerline point it is closest to.
def find_leaf_junctions(
    stem: StemSkeletonResult, clusters: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    if not clusters or len(stem.points) == 0:
        return np.empty((0, 3)), np.empty(0, dtype=int)
    stem_tree = cKDTree(stem.points)
    junctions = np.zeros((len(clusters), 3), dtype=np.float64)
    stem_indices = np.zeros(len(clusters), dtype=int)
    for i, cluster in enumerate(clusters):
        dists, _ = stem_tree.query(cluster, k=1)  # distance of every leaf point to the stem centerline
        j_local = int(np.argmin(dists))  # the leaf point nearest to the stem
        junctions[i] = cluster[j_local]
        _, j_stem = stem_tree.query(junctions[i].reshape(1, 3), k=1)
        stem_indices[i] = int(j_stem[0])
    return junctions, stem_indices


# =============================================================================
# Step 7 – Leaf skeleton (geodesic midrib)
# =============================================================================


# Link the parts of a leaf graph that are not connected (e.g. pieces joined by the merge step across a gap):
# the shortest edge between two parts is added first, then the next shortest between parts that are still apart
# (Kruskal), as long as the edge is not longer than max_edge. Without this the midrib could not cross the gap.
def _bridge_graph_gaps(graph: csr_matrix, points: np.ndarray, max_edge: float) -> csr_matrix:
    n_parts, part = connected_components(graph, directed=False)
    if n_parts < 2:
        return graph
    members = [np.flatnonzero(part == c) for c in range(n_parts)]
    trees = [cKDTree(points[m]) for m in members]
    lo = np.array([points[m].min(axis=0) for m in members])
    hi = np.array([points[m].max(axis=0) for m in members])
    links: list[tuple[float, int, int, int, int]] = []  # (length, part a, part b, point in a, point in b)
    for a in range(n_parts):
        for b in range(a + 1, n_parts):
            if np.linalg.norm(np.maximum(0.0, np.maximum(lo[a] - hi[b], lo[b] - hi[a]))) > max_edge:
                continue  # even the bounding boxes are too far apart
            dist, idx = trees[b].query(points[members[a]], k=1, distance_upper_bound=max_edge)
            i = int(np.argmin(dist))
            if np.isfinite(dist[i]):
                links.append((float(dist[i]), a, b, int(members[a][i]), int(members[b][idx[i]])))

    root = list(range(n_parts))  # union-find: parts that are already linked share a root

    def _find(x: int) -> int:
        while root[x] != x:
            x = root[x]
        return x

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for length, a, b, i, j in sorted(links):
        ra, rb = _find(a), _find(b)
        if ra == rb:
            continue
        root[ra] = rb
        rows += [i, j]
        cols += [j, i]
        data += [length, length]
    if not rows:
        return graph
    return (graph + csr_matrix((data, (rows, cols)), shape=graph.shape)).tocsr()


# Symmetric k-NN graph of one leaf as a sparse matrix (edges longer than max_edge removed).
# Parts that the k-NN edges leave unconnected are linked by _bridge_graph_gaps.
def _leaf_knn_graph(points: np.ndarray, k: int, max_edge: float) -> tuple[csr_matrix, np.ndarray]:
    k = min(k + 1, len(points))
    adj = kneighbors_graph(points, n_neighbors=k, mode="distance", include_self=False)
    adj = adj.maximum(adj.T)
    cx = adj.tocoo()
    mask = cx.data <= max_edge
    rows, cols, data = cx.row[mask], cx.col[mask], cx.data[mask]
    graph = csr_matrix((data, (rows, cols)), shape=adj.shape)
    return _bridge_graph_gaps(graph, points, max_edge), points


# Midrib of one leaf: start at the point nearest the junction, take the point with the
# largest graph (geodesic) distance from it as the leaf tip, and return the shortest path between them.
def extract_leaf_midrib_path(
    cluster: np.ndarray, junction: np.ndarray, cfg: PipelineConfig,
) -> np.ndarray | None:
    if len(cluster) < 5:
        return None
    csr, pts = _leaf_knn_graph(cluster, cfg.leaf_graph_k, cfg.leaf_graph_max_edge)
    tree = cKDTree(pts)
    _, start = tree.query(junction.reshape(1, 3), k=1)
    start = int(start[0])

    dist = shortest_path(csr, directed=False, indices=start, unweighted=False)  # geodesic distance from the junction to every leaf point
    finite = np.isfinite(dist)  # points reachable through the graph
    if not np.any(finite):
        return None
    tip = int(np.argmax(np.where(finite, dist, -1.0)))  # farthest reachable point = leaf tip

    _, pred = shortest_path(csr, directed=False, indices=start, return_predecessors=True)  # predecessors let us walk back from the tip
    # Walk backwards from the tip to the start.
    path_rev: list[int] = [tip]
    while path_rev[-1] != start:
        p = int(pred[path_rev[-1]])
        if p < 0:
            return None
        path_rev.append(p)
    return pts[path_rev[::-1]]  # reversed -> junction to tip


# Run extract_leaf_midrib_path for every cluster; keep only leaves that got a valid path.
def extract_all_leaf_skeletons(
    clusters: list[np.ndarray], junctions: np.ndarray,
    junction_stem_indices: np.ndarray, cfg: PipelineConfig,
) -> LeafSkeletonResult:
    paths: list[np.ndarray] = []
    tips: list[np.ndarray] = []
    kept_j: list[np.ndarray] = []
    kept_si: list[int] = []
    kept_ci: list[int] = []

    for i, cluster in enumerate(clusters):
        if i >= len(junctions):
            break
        junc = junctions[i]
        path = extract_leaf_midrib_path(cluster, junc, cfg)
        if path is None or len(path) < 2:
            continue
        paths.append(path)
        tips.append(path[-1])
        kept_j.append(junc)
        kept_si.append(int(junction_stem_indices[i]))
        kept_ci.append(i)

    return LeafSkeletonResult(
        junctions=np.asarray(kept_j) if kept_j else np.empty((0, 3)),
        junction_stem_indices=np.asarray(kept_si, dtype=int),
        paths=paths,
        tips=np.asarray(tips) if tips else np.empty((0, 3)),
        cluster_indices=kept_ci,
    )


# =============================================================================
# Step 8 – Skeleton smoothing
# =============================================================================


# Smooth a 3D path with a Savitzky-Golay filter (x, y and z separately).
# The window is made odd and no longer than the path; very short paths are returned unchanged.
def smooth_path(path: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    if len(path) < window:
        return path.copy()
    if window % 2 == 0:
        window += 1
    window = min(window, len(path) if len(path) % 2 == 1 else len(path) - 1)
    if window < polyorder + 2:
        return path.copy()
    out = np.zeros_like(path)
    for d in range(3):
        out[:, d] = savgol_filter(path[:, d], window_length=window, polyorder=polyorder)
    return out


# Smooth the stem centerline and every leaf midrib.
def smooth_skeletons(
    stem: np.ndarray, leaf_paths: list[np.ndarray], cfg: PipelineConfig,
) -> tuple[np.ndarray, list[np.ndarray]]:
    sm_stem = smooth_path(stem, cfg.smooth_window, cfg.smooth_polyorder)
    sm_leaves = [smooth_path(p, cfg.smooth_window, cfg.smooth_polyorder) for p in leaf_paths]
    return sm_stem, sm_leaves


# =============================================================================
# Step 9 – Final plant skeleton graph (tree)
# =============================================================================


# Build one tree graph: stem points chained bottom to top, each leaf path attached to
# the stem node nearest its junction. Node ids: stem nodes first, then leaf nodes.
def build_plant_skeleton_graph(
    stem: np.ndarray, leaf_sk: LeafSkeletonResult,
) -> PlantSkeletonGraph:
    g = nx.Graph()
    positions: list[np.ndarray] = []
    roles: list[str] = []
    stem_edges: list[tuple[int, int]] = []
    leaf_edges: list[tuple[int, int]] = []

    # Stem nodes and edges.
    for i, p in enumerate(stem):
        nid = len(positions)
        positions.append(p)
        roles.append("stem_base" if i == 0 else ("stem_top" if i == len(stem) - 1 else "stem"))
        g.add_node(nid, role=roles[-1], z=float(p[2]))
        if i > 0:
            g.add_edge(nid - 1, nid, edge_type="stem", weight=float(np.linalg.norm(p - stem[i - 1])))
            stem_edges.append((nid - 1, nid))

    root = 0  # stem base node
    # Leaf nodes. The first path point is the junction itself, so start at index 1 and link it to the stem node.
    for li, path in enumerate(leaf_sk.paths):
        if len(path) < 2:
            continue
        j_stem = int(leaf_sk.junction_stem_indices[li]) if li < len(leaf_sk.junction_stem_indices) else 0
        j_stem = min(j_stem, len(stem) - 1)
        parent = j_stem
        prev = parent
        for k_idx, pt in enumerate(path):
            if k_idx == 0:
                continue
            nid = len(positions)
            positions.append(pt)
            role = "leaf_tip" if k_idx == len(path) - 1 else "leaf_midrib"
            roles.append(role)
            g.add_node(nid, role=role, leaf_id=li)
            w = float(np.linalg.norm(pt - positions[prev]))
            g.add_edge(prev, nid, edge_type="leaf", weight=w, leaf_id=li)
            leaf_edges.append((prev, nid))
            prev = nid

    # Safety net: if the graph is in pieces, connect each extra piece to the stem base.
    if not nx.is_tree(g) and len(g) > 0:
        components = list(nx.connected_components(g))
        if len(components) > 1:
            main = max(components, key=len)
            for comp in components:
                if comp == main:
                    continue
                g.add_edge(root, min(comp), edge_type="bridge", weight=0.0)

    return PlantSkeletonGraph(
        graph=g,
        node_positions=np.asarray(positions, dtype=np.float64),
        node_roles=roles,
        stem_edge_indices=stem_edges,
        leaf_edge_indices=leaf_edges,
    )


# =============================================================================
# Step 10 – Measurements
# =============================================================================


# Length of a polyline = sum of its segment lengths.
def _path_length(path: np.ndarray) -> float:
    if len(path) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


# Unit direction of the stem at centerline point idx (central difference; one-sided at the ends).
def _stem_tangent_at(stem: np.ndarray, idx: int) -> np.ndarray:
    if len(stem) < 2:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    idx = int(np.clip(idx, 0, len(stem) - 1))
    if idx == 0:
        tangent = stem[1] - stem[0]
    elif idx == len(stem) - 1:
        tangent = stem[-1] - stem[-2]
    else:
        tangent = stem[idx + 1] - stem[idx - 1]
    norm = float(np.linalg.norm(tangent))
    if norm < 1e-9:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return tangent / norm


# Unit direction in which the leaf leaves the stem: from the first path point to the n_points-th point.
def _leaf_direction_at_junction(
    path: np.ndarray, junction: np.ndarray, n_points: int = 4,
) -> np.ndarray:
    if len(path) < 2:
        return np.zeros(3, dtype=np.float64)
    end = min(n_points, len(path))
    direction = path[end - 1] - path[0]
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        direction = path[-1] - junction
        norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        return np.zeros(3, dtype=np.float64)
    return direction / norm


# Stem-leaf angle (deg) = angle between the upward stem direction and the leaf start direction.
# 0 deg = leaf along the stem pointing up, 90 deg = horizontal, > 90 deg = pointing down.
def _stem_leaf_angle_deg(
    stem: np.ndarray, stem_idx: int, leaf_path: np.ndarray, junction: np.ndarray,
) -> float:
    stem_dir = _stem_tangent_at(stem, stem_idx)
    leaf_dir = _leaf_direction_at_junction(leaf_path, junction)
    if float(np.linalg.norm(leaf_dir)) < 1e-9:
        return 0.0
    cos_a = float(np.dot(stem_dir, leaf_dir))
    cos_a = max(-1.0, min(1.0, cos_a))
    return math.degrees(math.acos(cos_a))


# Resample a polyline at a fixed spacing so every leaf point has a nearby midrib point.
def _resample_path(path: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])  # arc length at each path point
    if s[-1] < 1e-9:
        return path[:1].copy(), np.zeros(1)
    s_new = np.linspace(0.0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1))
    pts = np.column_stack([np.interp(s_new, s, path[:, d]) for d in range(3)])
    return pts, s_new


# Width and area of one leaf from its points and its midrib.
# 1. Every leaf point is assigned to its nearest midrib point -> position s along the midrib.
# 2. Its offset from the midrib, minus the part along the midrib direction, is its sideways offset.
# 3. The leaf is cut into slices of cfg.leaf_width_slice along s. In each slice the main direction of the
#    sideways offsets (PCA) is the across-leaf direction; width = spread of the offsets along it.
# 4. Leaf width = widest slice; leaf area = sum(slice width x slice length).
# The width is measured edge to edge, so it does not matter if the midrib runs off-centre.
# Curled leaves are measured as a straight chord across the slice, so their width/area is underestimated.
def leaf_width_and_area(
    cluster: np.ndarray, midrib: np.ndarray, cfg: PipelineConfig,
) -> tuple[float, float, float]:
    """Return (max_width_m, mean_width_m, area_m2) for one leaf."""
    if len(cluster) < cfg.leaf_width_min_slice_points or len(midrib) < 2:
        return 0.0, 0.0, 0.0
    step = cfg.leaf_width_slice
    rib, s_rib = _resample_path(np.asarray(midrib, dtype=np.float64), step / 5.0)
    length = float(s_rib[-1])
    if length < 1e-9:
        return 0.0, 0.0, 0.0

    tangents = np.gradient(rib, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)

    _, nearest = cKDTree(rib).query(cluster, k=1)
    s_pts = s_rib[nearest]  # position of each point along the midrib
    rel = cluster - rib[nearest]
    t = tangents[nearest]
    side = rel - np.sum(rel * t, axis=1, keepdims=True) * t  # offset perpendicular to the midrib

    n_slices = max(1, int(np.ceil(length / step)))
    slice_id = np.minimum((s_pts / step).astype(int), n_slices - 1)
    lo_pct, hi_pct = cfg.leaf_width_percentile, 100.0 - cfg.leaf_width_percentile

    widths = np.zeros(n_slices)
    for k in range(n_slices):
        d = side[slice_id == k]
        if len(d) < cfg.leaf_width_min_slice_points:
            continue
        # Across-leaf direction = main axis of the sideways offsets in this slice.
        _, _, vt = np.linalg.svd(d - d.mean(axis=0), full_matrices=False)
        proj = d @ vt[0]
        widths[k] = float(np.percentile(proj, hi_pct) - np.percentile(proj, lo_pct))

    slice_lengths = np.full(n_slices, step)
    slice_lengths[-1] = length - step * (n_slices - 1)  # last slice may be shorter
    area = float(np.sum(widths * slice_lengths))
    valid = widths > 0
    mean_w = float(np.sum(widths[valid] * slice_lengths[valid]) / np.sum(slice_lengths[valid])) if np.any(valid) else 0.0
    return float(widths.max()), mean_w, area


# Step 10: compute plant traits from the smoothed skeletons.
# leaf_clusters: the leaf point clusters that leaf_sk.cluster_indices point into (needed for width / area).
def compute_measurements(
    stem: np.ndarray, leaf_sk: LeafSkeletonResult,
    skel_graph: PlantSkeletonGraph,
    leaf_paths: list[np.ndarray] | None = None,
    plant_xyz: np.ndarray | None = None,
    leaf_clusters: list[np.ndarray] | None = None,
    cfg: PipelineConfig | None = None,
) -> Measurements:
    stem_len = _path_length(stem)
    leaf_lengths = [_path_length(p) for p in leaf_sk.paths]

    # Leaf width and area per leaf (0 if the clusters are not given).
    cfg = cfg or PipelineConfig()
    paths_for_width = leaf_paths if leaf_paths is not None else leaf_sk.paths
    widths, mean_widths, areas = [], [], []
    for path, ci in zip(paths_for_width, leaf_sk.cluster_indices):
        if leaf_clusters is not None and ci < len(leaf_clusters):
            w_max, w_mean, a = leaf_width_and_area(leaf_clusters[ci], path, cfg)
        else:
            w_max, w_mean, a = 0.0, 0.0, 0.0
        widths.append(w_max)
        mean_widths.append(w_mean)
        areas.append(a)

    # Height reference: lowest and highest point of the cleaned cloud (or of the skeleton if no cloud is given).
    if plant_xyz is not None and len(plant_xyz) > 0:
        z_bottom = float(np.min(plant_xyz[:, 2]))
        z_top = float(np.max(plant_xyz[:, 2]))
    elif len(stem) > 0:
        z_bottom = float(np.min(stem[:, 2]))
        z_top = float(np.max(stem[:, 2]))
        if len(leaf_sk.junctions) > 0:
            z_bottom = min(z_bottom, float(np.min(leaf_sk.junctions[:, 2])))
            z_top = max(z_top, float(np.max(leaf_sk.junctions[:, 2])))
    else:
        z_bottom = 0.0
        z_top = 0.0

    heights = [float(j[2] - z_bottom) for j in leaf_sk.junctions]  # insertion height = junction z - plant bottom
    paths_for_angle = leaf_paths if leaf_paths is not None else leaf_sk.paths  # use the smoothed leaf paths for angles when given
    angles = [
        _stem_leaf_angle_deg(stem, int(si), path, j)
        for path, j, si in zip(
            paths_for_angle, leaf_sk.junctions, leaf_sk.junction_stem_indices
        )
    ]
    total = stem_len + sum(leaf_lengths)  # total skeleton length
    return Measurements(
        stem_length_m=stem_len, leaf_lengths_m=leaf_lengths,
        n_leaves=len(leaf_sk.paths), insertion_heights_m=heights,
        leaf_angles_deg=angles, total_skeleton_length_m=total,
        plant_bottom_z_m=z_bottom, plant_height_m=float(z_top - z_bottom),
        leaf_widths_m=widths, leaf_mean_widths_m=mean_widths, leaf_areas_m2=areas,
    )


# Name of a leaf in labels and files. Ids from 100 up are predicted leaves without a match in the ground truth.
def _leaf_name(leaf_id: int) -> str:
    return f"pred_{leaf_id - 100}" if leaf_id >= 100 else f"leaf_{leaf_id}"


# CSV with one row per leaf: insertion height (cm), angle (deg), length (m), width (cm), area (cm^2).
# leaf_ids: ground-truth id of each leaf; without it the leaves are numbered 1, 2, 3, ...
def export_leaf_measurements_csv(measurements: Measurements, path: Path, leaf_ids: list[int] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    leaf_ids = leaf_ids or list(range(1, measurements.n_leaves + 1))
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "leaf_id", "insertion_height_from_bottom_cm", "leaf_angle_deg", "geodesic_length_m",
            "max_width_cm", "mean_width_cm", "leaf_area_cm2",
        ])
        for i, height, angle, length, width, mean_w, area in zip(
            leaf_ids, measurements.insertion_heights_m, measurements.leaf_angles_deg, measurements.leaf_lengths_m,
            measurements.leaf_widths_m, measurements.leaf_mean_widths_m, measurements.leaf_areas_m2,
        ):
            w.writerow([
                i if i < 100 else _leaf_name(i), f"{height*100:.2f}", f"{angle:.2f}", f"{length:.6f}",
                f"{width*100:.2f}", f"{mean_w*100:.2f}", f"{area*1e4:.2f}",
            ])


# CSV with all metrics in long format: metric, value, unit.
def export_measurements_csv(measurements: Measurements, path: Path, leaf_ids: list[int] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    leaf_ids = leaf_ids or list(range(1, measurements.n_leaves + 1))
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "unit"])
        w.writerow(["stem_length", f"{measurements.stem_length_m:.6f}", "m"])
        w.writerow(["n_leaves", measurements.n_leaves, "count"])
        w.writerow(["total_skeleton_length", f"{measurements.total_skeleton_length_m:.6f}", "m"])
        w.writerow(["plant_bottom_z", f"{measurements.plant_bottom_z_m:.6f}", "m"])
        w.writerow(["plant_height", f"{measurements.plant_height_m:.6f}", "m"])
        w.writerow(["total_leaf_area", f"{sum(measurements.leaf_areas_m2)*1e4:.2f}", "cm2"])
        for i, L, h, a, wd, ar in zip(
            leaf_ids, measurements.leaf_lengths_m, measurements.insertion_heights_m, measurements.leaf_angles_deg,
            measurements.leaf_widths_m, measurements.leaf_areas_m2,
        ):
            name = _leaf_name(i)
            w.writerow([f"{name}_length", f"{L:.6f}", "m"])
            w.writerow([f"{name}_insertion_height_from_bottom", f"{h*100:.2f}", "cm"])
            w.writerow([f"{name}_angle_from_stem", f"{a:.2f}", "deg"])
            w.writerow([f"{name}_max_width", f"{wd*100:.2f}", "cm"])
            w.writerow([f"{name}_area", f"{ar*1e4:.2f}", "cm2"])


# Write all structure outputs: stem/leaf/skeleton PLYs, graph edge CSV, GEXF graph, measurement CSVs.
# leaf_ids: ground-truth id of each leaf, if known.
def save_outputs(result: PipelineResult, out_dir: Path, leaf_ids: list[int] | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    def _ply(name: str, pts: np.ndarray, color: list[float]) -> None:  # helper: save points as a single-colour .ply
        p = o3d.geometry.PointCloud()
        p.points = o3d.utility.Vector3dVector(pts)
        p.paint_uniform_color(color)
        o3d.io.write_point_cloud(str(out_dir / name), p)

    _ply("stem_points.ply", result.segmentation.stem_points, [0.1, 0.85, 0.2])
    _ply("leaf_points.ply", result.segmentation.leaf_points, [0.9, 0.15, 0.15])
    _ply("stem_skeleton.ply", result.smoothed_stem, [0.1, 0.35, 0.95])

    with (out_dir / "skeleton_graph_edges.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node_a", "node_b", "edge_type", "weight"])
        for u, v, data in result.skeleton_graph.graph.edges(data=True):
            w.writerow([u, v, data.get("edge_type", ""), data.get("weight", 0.0)])

    nx.write_gexf(result.skeleton_graph.graph, out_dir / "plant_skeleton_graph.gexf")  # graph file for Gephi / networkx
    export_leaf_measurements_csv(result.measurements, out_dir / "leaf_measurements.csv", leaf_ids)
    export_measurements_csv(result.measurements, out_dir / "measurements.csv", leaf_ids)
    print(f"Outputs saved to {out_dir}")


# =============================================================================
# Step 11 – PyVista interactive viewer
# =============================================================================


# Add all structure layers to a PyVista plotter and return them by name (so they can be toggled).
# leaf_display_ids optionally renames the leaves to match ground-truth ids.
def _populate_structure_scene(
    plotter: pv.Plotter, result: PipelineResult, prep: PreprocessResult,
    leaf_display_ids: list[int] | None = None,
) -> dict[str, Any]:
    actors: dict[str, Any] = {}

    def _add_pts(key: str, pts: np.ndarray, color: str, size: float = 3.0) -> None:  # single-colour points
        if len(pts) == 0:
            return
        cloud = pv.PolyData(pts)
        actors[key] = plotter.add_points(cloud, color=color, point_size=size, render_points_as_spheres=True)

    def _add_colored_leaf_clusters(key: str, clusters: list[np.ndarray], size: float = 3.0) -> None:  # each leaf cluster in its own palette colour
        if not clusters:
            return
        colors = cluster_colors(len(clusters))
        pts_list: list[np.ndarray] = []
        rgb_list: list[np.ndarray] = []
        for i, cluster in enumerate(clusters):
            if len(cluster) == 0:
                continue
            pts_list.append(cluster)
            rgb_list.append(np.tile(colors[i], (len(cluster), 1)))
        if not pts_list:
            return
        cloud = pv.PolyData(np.vstack(pts_list))
        cloud["rgb"] = (np.vstack(rgb_list) * 255).astype(np.uint8)
        actors[key] = plotter.add_points(cloud, scalars="rgb", rgb=True, point_size=size, render_points_as_spheres=True)

    def _add_colored_leaf_skeletons(key: str, paths: list[np.ndarray], line_width: float = 5.0) -> None:  # each leaf midrib as a coloured line
        if not paths:
            return
        colors = cluster_colors(len(paths))
        line_actors: list[Any] = []
        for i, path in enumerate(paths):
            if len(path) < 2:
                continue
            segments = [pv.Line(path[j], path[j + 1]) for j in range(len(path) - 1)]
            merged = segments[0]
            for seg in segments[1:]:
                merged = merged.merge(seg)
            line_actors.append(plotter.add_mesh(merged, color=tuple(colors[i]), line_width=line_width))
        if line_actors:
            actors[key] = line_actors

    def _add_leaf_number_labels(key: str, paths: list[np.ndarray]) -> None:  # 'Leaf N' label slightly outside and above each midrib
        if not paths:
            return
        stem_xy = result.segmentation.stem_xy
        label_pts: list[np.ndarray] = []
        label_text: list[str] = []
        for i, path in enumerate(paths):
            if len(path) == 0:
                continue
            mid_idx = max(0, int(len(path) * 0.55))  # label sits at 55% along the midrib
            pt = path[mid_idx].copy()
            radial = pt[:2] - stem_xy
            radial_norm = float(np.linalg.norm(radial))
            if radial_norm > 1e-9:
                pt[:2] += (radial / radial_norm) * 0.012  # push 1.2 cm away from the stem
            pt[2] += 0.010  # and 1 cm up
            label_pts.append(pt)
            if leaf_display_ids is not None and i < len(leaf_display_ids):
                label_text.append(_leaf_name(leaf_display_ids[i]))
            else:
                label_text.append(_leaf_name(i + 1))
        if not label_pts:
            return
        actors[key] = plotter.add_point_labels(
            np.asarray(label_pts), label_text,
            font_size=14, point_size=0, show_points=False,
            shape="rounded_rect", shape_opacity=0.85, margin=4,
            bold=True, text_color="white", shape_color="black",
            always_visible=True,
        )

    # Layers: grey cloud, green stem, coloured leaves.
    _add_pts("cloud", prep.xyz_clean, "lightgray", size=2.0)
    _add_pts("stem_pts", result.segmentation.stem_points, "green", size=4.0)
    _add_colored_leaf_clusters("leaf_pts", result.leaf_clusters.clusters, size=3.0)

    # Stem centerline as a blue line.
    stem = result.smoothed_stem
    if len(stem) >= 2:
        stem_lines = [pv.Line(stem[i], stem[i + 1]) for i in range(len(stem) - 1)]
        merged = stem_lines[0]
        for seg in stem_lines[1:]:
            merged = merged.merge(seg)
        actors["stem_skel"] = plotter.add_mesh(merged, color="blue", line_width=5)

    # Leaf midribs, junctions (magenta), tips (cyan), leaf numbers.
    _add_colored_leaf_skeletons("leaf_skel", result.smoothed_leaf_paths)
    _add_pts("junctions", result.leaf_skeleton.junctions, "magenta", size=8.0)
    _add_pts("tips", result.leaf_skeleton.tips, "cyan", size=8.0)
    _add_leaf_number_labels("leaf_labels", result.smoothed_leaf_paths)

    # Bottom and top point markers
    all_z = prep.xyz_clean[:, 2]
    bottom_idx = int(np.argmin(all_z))
    top_idx = int(np.argmax(all_z))
    bottom_pt = prep.xyz_clean[bottom_idx]
    top_pt = prep.xyz_clean[top_idx]

    for tag, pt, color in [("bottom_pt", bottom_pt, "red"), ("top_pt", top_pt, "lime")]:
        sphere = pv.Sphere(radius=0.004, center=pt)
        actors[tag] = plotter.add_mesh(sphere, color=color)

    actors["bottom_label"] = plotter.add_point_labels(
        bottom_pt.reshape(1, 3), ["Bottom (0 cm)"],
        font_size=12, point_size=0, show_points=False,
        shape="rounded_rect", shape_opacity=0.85, margin=3,
        bold=True, text_color="white", shape_color="red", always_visible=True,
    )
    actors["top_label"] = plotter.add_point_labels(
        top_pt.reshape(1, 3),
        [f"Top ({result.measurements.plant_height_m * 100:.1f} cm)"],
        font_size=12, point_size=0, show_points=False,
        shape="rounded_rect", shape_opacity=0.85, margin=3,
        bold=True, text_color="white", shape_color="green", always_visible=True,
    )

    # Junction labels with measurements
    junctions = result.leaf_skeleton.junctions
    if len(junctions) > 0:
        m = result.measurements
        hover_texts: list[str] = []
        for i in range(len(junctions)):
            lid = leaf_display_ids[i] if (leaf_display_ids and i < len(leaf_display_ids)) else i + 1
            h_cm = m.insertion_heights_m[i] * 100 if i < len(m.insertion_heights_m) else 0.0
            a_deg = m.leaf_angles_deg[i] if i < len(m.leaf_angles_deg) else 0.0
            w_cm = m.leaf_widths_m[i] * 100 if i < len(m.leaf_widths_m) else 0.0
            a_cm2 = m.leaf_areas_m2[i] * 1e4 if i < len(m.leaf_areas_m2) else 0.0
            hover_texts.append(
                f"{_leaf_name(lid)}\n"
                f"Insertion height: {h_cm:.2f} cm\n"
                f"Stem-leaf angle: {a_deg:.1f} deg\n"
                f"Width: {w_cm:.2f} cm\n"
                f"Area: {a_cm2:.1f} cm^2"
            )
        actors["junction_hover"] = plotter.add_point_labels(
            junctions, hover_texts,
            font_size=11, point_size=0, show_points=False,
            shape="rounded_rect", shape_opacity=0.9, margin=4,
            bold=False, text_color="white", shape_color="purple",
            always_visible=True,
        )

    return actors


VIEWER_OPEN_TEXT = "The 3D view is open."  # printed when a 3D view opens; the shoot selection window waits for it
PARENT_WINDOW_VARIABLE = "PLANT_VIEW_WINDOW"  # environment variable with the id of the window that the 3D view is drawn in
VIEW_FILE = "view.pkl"  # saved 3D view in the results folder of a shoot (pickle: only open files from people you trust)
VIEW_REQUESTS: queue.Queue[str] = queue.Queue()  # files to show next; only used by show_saved_views


# Id of the window to draw the 3D view in (set by the shoot selection window), or 0 if the view opens in its own window.
def _parent_window() -> int:
    return int(os.environ.get(PARENT_WINDOW_VARIABLE, "0"))


# Current size (width, height) of a window, or None if it has been closed. Windows only.
def _window_size(window: int) -> tuple[int, int] | None:
    area = ctypes.wintypes.RECT()
    if not ctypes.windll.user32.GetClientRect(ctypes.wintypes.HWND(window), ctypes.byref(area)):
        return None
    return max(area.right, 1), max(area.bottom, 1)


# Start with the plant as large as its panel allows. PyVista itself fits a sphere around it, which leaves wide margins.
def _zoom_to_plant(plotter: pv.Plotter, plant: np.ndarray) -> None:
    plotter.view_isometric(render=False)  # the start direction of PyVista
    width, height = np.maximum(plotter.renderer.GetSize(), 1)  # 0 if the 3D area has been dragged shut
    to_screen = pv.array_from_vtkmatrix(plotter.camera.GetCompositeProjectionTransformMatrix(width / height, -1, 1))
    points = np.column_stack([plant, np.ones(len(plant))]) @ to_screen.T
    share = np.abs(points[:, :2] / points[:, 3:]).max()  # 1 = the plant touches the edge of its panel
    plotter.camera.zoom(0.8 / share)  # leaves some room for the labels


# Show a finished scene, either in its own window or inside the shoot selection window. plant: points of the plant.
def _show_view(plotter: pv.Plotter, plant: np.ndarray) -> None:
    parent = _parent_window()
    if not parent or plotter.off_screen:
        print(f"\n{VIEWER_OPEN_TEXT} Close its window to finish.\n")
        plotter.show()
        return

    size = _window_size(parent)
    if size is None or not VIEW_REQUESTS.empty():  # the selection window was closed, or another view is wanted by now
        plotter.close()
        return
    plotter.window_size = size
    plotter.render_window.SetParentInfo(str(parent))
    _zoom_to_plant(plotter, plant)
    plotter.show(interactive_update=True, auto_close=False)  # returns at once; mouse and keys are handled in the loop below
    print(f"\n{VIEWER_OPEN_TEXT}\n")
    interactor = plotter.iren.interactor
    while not interactor.GetDone() and VIEW_REQUESTS.empty():
        new_size = _window_size(parent)
        if new_size is None:
            break
        if new_size != size:
            size = new_size
            plotter.window_size = size  # keep filling the selection window
        interactor.ProcessEvents()
        ctypes.windll.user32.MsgWaitForMultipleObjects(0, None, False, 50, 0x04FF)  # sleep until there is input, at most 50 ms
    plotter.close()


# Save a 3D view, so that the shoot selection window can show it later without computing the shoot again.
# show: one of the viewer functions with all its arguments (a partial). text: what the window prints below the view.
def save_view(output_dir: Path, text: str, show: partial) -> None:
    (output_dir / VIEW_FILE).write_bytes(pickle.dumps(text) + pickle.dumps(show))


# Show saved 3D views, one at a time. This runs in its own process, which the shoot selection window starts with --viewer.
# The window sends the file to show on stdin. A new file replaces the current view, an empty line only closes it.
def show_saved_views() -> None:
    def _read_requests() -> None:
        for line in sys.stdin:
            VIEW_REQUESTS.put(line.rstrip("\n"))
        os._exit(0)  # the window has been closed

    threading.Thread(target=_read_requests, daemon=True).start()
    while True:
        file = VIEW_REQUESTS.get()
        if not file or not VIEW_REQUESTS.empty():  # nothing to show, or already outdated
            continue
        with open(file, "rb") as f:
            pickle.load(f)  # the text; the window shows it itself
            show = pickle.load(f)
        show()  # returns when the next request arrives


# The parts of the structure result that the 3D views need. The rest is large and is not saved.
def _structure_for_view(result: PipelineResult) -> tuple[PipelineResult, PreprocessResult]:
    prep = replace(
        result.preprocess, xyz_clean=result.preprocess.xyz_clean.astype(np.float32), xyz_raw=None, xyz_work=None,
        normals=None, pcd_clean=None, pcd_work=None, rgb_raw=None, rgb_work=None,
    )
    return replace(result, preprocess=None, plant_graph=None, skeleton_graph=None), prep


# Stand-alone structure viewer. Number keys 1-8 show/hide each layer.
def pyvista_viewer(result: PipelineResult, prep: PreprocessResult) -> None:
    plotter = pv.Plotter(window_size=(1400, 900), title="Plant skeleton")
    actors = _populate_structure_scene(plotter, result, prep)
    visible = {k: True for k in actors}

    def _set_visibility(actor: Any, show: bool) -> None:  # works for one actor or a list of actors
        if isinstance(actor, list):
            for a in actor:
                a.SetVisibility(show)
        else:
            actor.SetVisibility(show)

    def _toggle(name: str) -> None:  # flip one layer's visibility
        if name not in actors:
            return
        visible[name] = not visible[name]
        _set_visibility(actors[name], visible[name])
        plotter.render()

    plotter.add_key_event("1", lambda: _toggle("cloud"))
    plotter.add_key_event("2", lambda: _toggle("stem_pts"))
    plotter.add_key_event("3", lambda: _toggle("leaf_pts"))
    plotter.add_key_event("4", lambda: _toggle("stem_skel"))
    plotter.add_key_event("5", lambda: _toggle("leaf_skel"))
    plotter.add_key_event("6", lambda: _toggle("junctions"))
    plotter.add_key_event("7", lambda: _toggle("tips"))
    plotter.add_key_event("8", lambda: _toggle("leaf_labels"))

    plotter.add_text(
        "Keys: 1=cloud 2=stem 3=leaves 4=stem skel 5=leaf skels 6=junctions 7=tips 8=labels",
        font_size=10,
    )
    _show_view(plotter, prep.xyz_clean)


# =============================================================================
# Full pipeline (structure)
# =============================================================================


# Run steps 1-10 (and optionally the viewer) on a point array.
def run_structure_from_xyz(
    xyz: np.ndarray, cfg: PipelineConfig, *,
    rgb: np.ndarray | None = None,
    show_o3d_steps: bool = False, show_pyvista: bool = True,
) -> PipelineResult:
    xyz = np.asarray(xyz, dtype=np.float64)
    xyz = xyz - xyz.mean(axis=0)  # centre at the origin
    print(f"[Structure 1] Preprocessing ({len(xyz):,} points)")
    prep = preprocess_point_cloud(xyz, cfg, rgb=rgb)
    print(f"    Clean: {len(prep.xyz_clean):,} | Work: {len(prep.xyz_work):,}")
    if show_o3d_steps:
        visualize_preprocessed(prep)

    print("[Structure 2] Stem / leaf segmentation")
    seg = segment_stem_and_leaf(prep, cfg)
    print(f"    Stem: {len(seg.stem_points):,} | Leaf: {len(seg.leaf_points):,}")
    if show_o3d_steps:
        visualize_segmentation(prep, seg)

    print("[Structure 3] k-NN graph")
    plant_graph = build_plant_graph(prep.xyz_work, cfg)
    print(f"    Nodes: {plant_graph.number_of_nodes():,} | Edges: {plant_graph.number_of_edges():,}")
    if show_o3d_steps:
        visualize_graph_overlay(prep.xyz_work, plant_graph)

    print("[Structure 4] Stem centerline (Laplacian contraction)")
    stem_sk = extract_stem_centerline(seg, cfg)
    print(f"    Stem skeleton points: {len(stem_sk.points)}")
    if show_o3d_steps:
        visualize_stem_skeleton(stem_sk)

    print("[Structure 5] Leaf cluster detection")
    leaf_clusters = detect_leaf_clusters(seg, cfg)
    print(f"    Clusters: {len(leaf_clusters.clusters)} (DBSCAN {leaf_clusters.n_dbscan} -> "
          f"after split {leaf_clusters.n_split} -> after merge {len(leaf_clusters.clusters)})")
    if show_o3d_steps and leaf_clusters.clusters:
        visualize_leaf_clusters(leaf_clusters.clusters)

    print("[Structure 6] Stem-leaf junctions")
    junctions, j_stem_idx = find_leaf_junctions(stem_sk, leaf_clusters.clusters)
    print(f"    Junctions: {len(junctions)}")

    print("[Structure 7] Leaf midrib skeletons (geodesic paths)")
    leaf_sk = extract_all_leaf_skeletons(leaf_clusters.clusters, junctions, j_stem_idx, cfg)
    print(f"    Leaf skeletons: {len(leaf_sk.paths)}")

    print("[Structure 8] Smoothing skeletons")
    sm_stem, sm_leaves = smooth_skeletons(stem_sk.points, leaf_sk.paths, cfg)

    print("[Structure 9] Plant skeleton graph")
    skel_graph = build_plant_skeleton_graph(sm_stem, leaf_sk)
    print(f"    Graph nodes: {skel_graph.graph.number_of_nodes()} | edges: {skel_graph.graph.number_of_edges()}")
    print(f"    Is tree: {nx.is_tree(skel_graph.graph)}")

    print("[Structure 10] Measurements")
    measurements = compute_measurements(
        sm_stem, leaf_sk, skel_graph, sm_leaves, plant_xyz=prep.xyz_clean,
        leaf_clusters=leaf_clusters.clusters, cfg=cfg,
    )
    print(f"    Stem length: {measurements.stem_length_m:.3f} m")
    print(f"    Leaves: {measurements.n_leaves} | Total skeleton: {measurements.total_skeleton_length_m:.3f} m")
    for i, (wd, ar) in enumerate(zip(measurements.leaf_widths_m, measurements.leaf_areas_m2), start=1):
        print(f"    Leaf {i}: max width = {wd*100:.2f} cm | area = {ar*1e4:.2f} cm^2")
    print(f"    Total leaf area: {sum(measurements.leaf_areas_m2)*1e4:.2f} cm^2")

    result = PipelineResult(
        preprocess=prep, segmentation=seg, plant_graph=plant_graph,
        stem_skeleton=stem_sk, leaf_clusters=leaf_clusters,
        leaf_skeleton=leaf_sk, smoothed_stem=sm_stem,
        smoothed_leaf_paths=sm_leaves, skeleton_graph=skel_graph,
        measurements=measurements,
    )

    save_outputs(result, cfg.output_dir)  # write PLY / CSV / GEXF files

    if show_pyvista:
        print("[Structure 11] Opening PyVista structure viewer (keys 1-8)")
        pyvista_viewer(result, prep)

    return result


# Load a point-cloud file and run the structure pipeline on it.
def run_pipeline(
    input_path: Path, cfg: PipelineConfig,
    show_o3d_steps: bool = False, show_pyvista: bool = True,
) -> PipelineResult:
    print(f"[1] Loading & preprocessing: {input_path}")
    xyz, rgb = load_point_cloud(input_path)
    print(f"    Raw points: {len(xyz):,}")
    return run_structure_from_xyz(xyz, cfg, rgb=rgb, show_o3d_steps=show_o3d_steps, show_pyvista=show_pyvista)


# =============================================================================
# Shoots: read directly from the CloudCompare .bin
# =============================================================================

PLANT_FOLDER = "Plant"  # only clouds inside this folder are used (not Residual or Soil)
PLANT_CLASS_ID = 1  # class_id of plant points
LEAF_ID_FIELDS = ("leaf_id", "lead_id")  # 'lead_id' is a typo in older copies of GT_230705.bin


# One point cloud (a leaf or a stem) in the .bin: its place in the folder tree and where its data is in the file.
@dataclass
class BinCloud:
    path: tuple[str, ...]  # folder names from the top down, then the name of the cloud itself
    n_points: int
    xyz_offset: int  # byte position of the x, y, z values (float32)
    shift: tuple[float, float, float]  # CloudCompare's global shift: original = stored / scale - shift
    scale: float
    fields: dict[str, tuple[int, float]]  # scalar field name -> (byte position of its values (float32), shift); value = stored + shift


# Reader for CloudCompare's own .bin format. The file holds one tree of folders and clouds, written one after the other.
# It is memory-mapped: opening it only walks through the tree, and points are loaded only for the shoot that is used.
class CloudCompareBin:
    FOLDER, CLOUD = 0x1, 0x101  # CloudCompare's type codes
    VERSIONS = range(34, 55)  # file layouts this reader knows. CloudCompare uses the lowest one that fits the content.

    def __init__(self, path: Path) -> None:
        self.clouds: list[BinCloud] = []
        try:
            with Path(path).open("rb") as f:
                self.buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            if self.buf[:4] != b"CCB2":  # 'CCB2' = 32-bit coordinates and scalar fields
                raise ValueError("it is not a CloudCompare .bin with 32-bit values")
            self.pos = 4  # current byte position
            self.version = self._number("<I")
            if self.version not in self.VERSIONS:
                raise ValueError(f"file layout version {self.version} is not supported")
            self._read_object(())
        except (ValueError, IndexError, struct.error) as exc:
            raise ValueError(f"Cannot read {path}: {exc}") from exc

    # ---- Basic values ----
    def _number(self, fmt: str) -> Any:  # one or more numbers in struct notation
        values = struct.unpack_from(fmt, self.buf, self.pos)
        self.pos += struct.calcsize(fmt)
        return values[0] if len(values) == 1 else values

    def _flag(self) -> bool:  # a yes/no byte; any other value means the position in the file is wrong
        value = self._number("B")
        if value > 1:
            raise ValueError(f"unexpected data at byte {self.pos - 1}")
        return bool(value)

    def _text(self) -> str:  # text: length in bytes, then UTF-16
        length = self._number(">I")
        if length == 0xFFFFFFFF:  # marks an empty text
            return ""
        self.pos += length
        return self.buf[self.pos - length:self.pos].decode("utf-16-be")

    def _skip_metadata_value(self) -> None:
        kind = self._number(">I")
        self.pos += 1  # 'is empty' byte
        sizes = {1: 1, 2: 4, 3: 4, 4: 8, 5: 8, 6: 8}  # Qt type -> bytes: bool, int, unsigned int, 64-bit ints, double
        if kind in sizes:
            self.pos += sizes[kind]
        elif kind == 10:
            self._text()
        elif kind == 12:  # raw bytes
            length = self._number(">I")
            self.pos += 0 if length == 0xFFFFFFFF else length
        elif kind >= 1024:  # record of a CloudCompare plugin: name, then its data
            length = self._number(">I")
            self.pos += length
            name = self.buf[self.pos - length:self.pos].rstrip(b"\0")
            n_records, n_extra_fields = self._number(">2Q") if name == b"LasVlr" else (1, 0)
            if n_records:
                raise ValueError(f"unknown metadata record {name!r}")
            self.pos += n_extra_fields * 272
        else:
            raise ValueError(f"unknown metadata type {kind}")

    def _skip_array(self, value_size: int) -> tuple[int, int]:  # returns (byte position of the values, number of elements)
        n_components, n = self._number("<BI")
        start = self.pos
        self.pos += n_components * n * value_size
        if self.pos > len(self.buf):
            raise ValueError("the file ends too early")
        return start, n

    # ---- Objects ----
    def _read_header(self) -> tuple[int, str]:  # returns (type code, name)
        kind = self._number("<Q")
        self.pos += 4  # unique id
        name = self._text()
        self.pos += 4  # on/off flags
        for _ in range(self._number("<I")):
            self._text()
            self._skip_metadata_value()
        return kind, name

    def _read_object(self, parents: tuple[str, ...]) -> None:  # a folder or a cloud, including everything inside it
        kind, name = self._read_header()
        path = (*parents, name)
        if kind not in (self.FOLDER, self.CLOUD):
            raise ValueError(f"'{'/'.join(path)}' is neither a folder nor a point cloud")
        for _ in range(5):  # visible, locked, colours, normals, scalar field
            self._flag()
        if self._flag():  # fixed display colour
            self.pos += 3
        if self._flag():  # display transformation
            self.pos += 64
        self._flag()  # name shown in 3D
        if kind == self.CLOUD:
            self._read_cloud(path)
        self._read_children(path)

    def _read_children(self, path: tuple[str, ...]) -> None:
        for _ in range(self._number("<I")):
            self._read_object(path)
        self.pos += 4  # selection behaviour
        if self.version >= 45:
            self.pos += 64  # record of the transformations applied so far (the points already include them)

    def _read_cloud(self, path: tuple[str, ...]) -> None:
        *shift, scale = self._number("<4d")
        if self._flag():  # table of hidden points
            self._skip_array(1)
        self.pos += 1  # point size
        xyz_offset, n_points = self._skip_array(4)
        for value_size in (1, 4):  # optional colours, then optional normals
            if self._flag():
                self._read_header()
                self._skip_array(value_size)
                self._read_children(path)
        fields: dict[str, tuple[int, float]] = {}
        for _ in range(self._number("<I")):
            name = self.buf[self.pos:self.pos + 256].split(b"\0")[0].decode("utf-8", "replace")
            self.pos += 256
            values_offset, _ = self._skip_array(4)
            self.pos += 48  # display and saturation ranges
            for _ in range(4):  # display options
                self._flag()
            if self._flag():
                self._skip_color_scale()
            self.pos += 4  # colour steps
            fields[name] = (values_offset, self._number("<d") if self.version >= 42 else 0.0)
        self.pos += 5  # colour scale shown, index of the displayed field
        if self.version >= 41:
            for _ in range(self._number("<I")):  # scan grids
                width, height = self._number("<2I")
                self.pos += 128 + width * height * 4  # sensor position, point indices
                if self._flag():  # grid colours
                    self.pos += width * height * 3
        if self.version >= 44 and self._flag():
            raise ValueError(f"'{'/'.join(path)}' has full-waveform data, which is not supported")
        self.clouds.append(BinCloud(path, n_points, xyz_offset, tuple(shift), scale, fields))

    def _skip_color_scale(self) -> None:
        self._text()  # name
        self._text()  # id
        self.pos += 18  # relative, minimum, range, locked
        n_steps = self._number("<I")
        self.pos += n_steps * 19
        if self.version >= 40:
            for _ in range(self._number("<I")):  # custom labels
                self.pos += 8
                if self.version >= 54:
                    self._text()

    # ---- Data of one cloud ----
    def xyz(self, cloud: BinCloud) -> np.ndarray:  # points in the original coordinates, shape (N, 3)
        stored = np.frombuffer(self.buf, "<f4", cloud.n_points * 3, cloud.xyz_offset).reshape(-1, 3)
        return stored.astype(np.float64) / cloud.scale - np.asarray(cloud.shift)

    def cloud_id(self, cloud: BinCloud, *field_names: str) -> int:  # id in the first of these fields that the cloud has
        for name in field_names:
            if name in cloud.fields:
                offset, shift = cloud.fields[name]
                values = np.frombuffer(self.buf, "<f4", cloud.n_points, offset)
                if values.min() != values.max():
                    raise ValueError(f"Cloud '{cloud.path[-1]}' contains more than one {field_names[0]}")
                return round(float(values[0]) + shift)
        raise ValueError(f"Cloud '{cloud.path[-1]}' has no {field_names[0]}")


# One shoot = all clouds with the same plant_id and shoot_id. Each shoot is one input plant of the pipeline.
@dataclass
class Shoot:
    plant_id: int
    shoot_id: int
    name: str  # folder name in the .bin, e.g. 'P01-L-main'
    source: CloudCompareBin
    clouds: list[tuple[int, BinCloud]] = field(default_factory=list)  # (leaf_id, cloud); leaf_id 0 = stem

    @property
    def n_points(self) -> int:
        return sum(cloud.n_points for _, cloud in self.clouds)

    @property
    def n_leaves(self) -> int:  # labelled leaves
        return len({leaf_id for leaf_id, _ in self.clouds if leaf_id > 0})

    @property
    def has_stem(self) -> bool:  # False if the stem was not labelled
        return any(leaf_id == 0 for leaf_id, _ in self.clouds)

    def load(self) -> tuple[np.ndarray, np.ndarray]:  # all points, and the leaf_id of each point (ground truth)
        xyz = np.vstack([self.source.xyz(cloud) for _, cloud in self.clouds])
        labels = np.concatenate([np.full(cloud.n_points, leaf_id, dtype=np.int32) for leaf_id, cloud in self.clouds])
        return xyz, labels


# List all shoots of the Plant folder, sorted by plant_id and shoot_id. Clouds with an invalid id (-1) are left out.
def read_shoots(bin_path: Path) -> list[Shoot]:
    source = CloudCompareBin(bin_path)
    shoots: dict[tuple[int, int], Shoot] = {}
    for cloud in source.clouds:
        if PLANT_FOLDER not in cloud.path[:-1] or cloud.n_points == 0:
            continue
        class_id = source.cloud_id(cloud, "class_id")
        plant_id = source.cloud_id(cloud, "plant_id")
        shoot_id = source.cloud_id(cloud, "shoot_id")
        leaf_id = source.cloud_id(cloud, *LEAF_ID_FIELDS)
        if class_id != PLANT_CLASS_ID or min(plant_id, shoot_id, leaf_id) < 0:
            print(f"    Skipped '{cloud.path[-1]}': class_id {class_id}, plant_id {plant_id}, "
                  f"shoot_id {shoot_id}, leaf_id {leaf_id}")
            continue
        key = (plant_id, shoot_id)
        if key not in shoots:
            shoots[key] = Shoot(plant_id, shoot_id, cloud.path[-2].strip(), source)
        shoots[key].clouds.append((leaf_id, cloud))
    if not shoots:
        raise ValueError(f"No shoots found in the '{PLANT_FOLDER}' folder of {bin_path}")
    return [shoots[key] for key in sorted(shoots)]


# The shoot given by --plant and --shoot.
def find_shoot(shoots: list[Shoot], plant_id: int | None, shoot_id: int | None) -> Shoot:
    for shoot in shoots:
        if (shoot.plant_id, shoot.shoot_id) == (plant_id, shoot_id):
            return shoot
    available = ", ".join(f"{s.plant_id}/{s.shoot_id}" for s in shoots)
    raise ValueError(f"No shoot with --plant {plant_id} --shoot {shoot_id}. Available plant/shoot ids: {available}")


# =============================================================================
# IoU evaluation vs CloudCompare .bin
# =============================================================================


# One row of the IoU table: a ground-truth class matched to a predicted class.
@dataclass
class MatchRow:
    gt_id: int  # ground-truth class (0 = stem, > 0 = leaf, -1 = prediction with no GT match)
    pred_id: int | None  # predicted class (None = GT leaf with no prediction)
    name: str  # label shown in the table
    iou: float  # intersection / union of the two point sets (NaN = not in the ground truth, shown as n/a)
    intersection: int  # points in both
    union: int  # points in either
    gt_count: int  # points in the GT class
    pred_count: int  # points in the predicted class


# Expected file name pattern: ..._<index>_<date>..., e.g. plant_3_230621.asc -> index 3
# (index <= 50 and the next part starts with 4 digits). If several files share an index, the newest is kept.
def _indexed_asc_files(files: list[Path]) -> dict[int, Path]:
    """Shared helper to index ASC files by their numeric cloud index."""
    by_idx: dict[int, Path] = {}
    for asc in files:
        parts = asc.stem.split("_")
        idx = None
        for i, part in enumerate(parts):
            if (
                part.isdigit()
                and int(part) <= 50
                and i + 1 < len(parts)
                and len(parts[i + 1]) >= 4
                and parts[i + 1][:4].isdigit()
            ):
                idx = int(part)
                break
        if idx is None:
            continue
        prev = by_idx.get(idx)
        if prev is None or asc.stat().st_mtime >= prev.stat().st_mtime:
            by_idx[idx] = asc
    return by_idx


# Export every cloud inside a CloudCompare .bin to its own ASC file using the CloudCompare CLI.
# Re-uses the ASC files in export_dir if there are already at least two (cache).
def export_bin_clouds_to_asc(bin_path: Path, export_dir: Path) -> list[Path]:
    export_dir.mkdir(parents=True, exist_ok=True)

    existing = _indexed_asc_files(list(export_dir.glob("*.asc")))
    if len(existing) >= 2:
        return [existing[i] for i in sorted(existing)]

    cc_exe = CLOUDCOMPARE_EXE or find_cloudcompare_exe()
    if cc_exe is None or not cc_exe.is_file():
        raise FileNotFoundError(
            "CloudCompare is required to read multi-cloud .bin GT labels, "
            "but it was not found on this machine.\n"
            "Install options:\n"
            "  macOS:   brew install --cask cloudcompare\n"
            "  Windows: install from https://www.danielgm.net/cc/\n"
            "Or set CLOUDCOMPARE_EXE to the CloudCompare binary path,\n"
            f"or manually export each .bin cloud to ASC into:\n  {export_dir}"
        )

    for old in export_dir.glob("*.asc"):  # remove stale exports before a fresh export
        old.unlink()

    print(f"    Exporting CloudCompare .bin via CLI ({cc_exe}) -> {export_dir}")
    proc = subprocess.run(  # CloudCompare: open .bin, save all clouds as ASC with header, 6 decimals
        [str(cc_exe), "-SILENT", "-O", str(bin_path.resolve()),
         "-C_EXPORT_FMT", "ASC", "-PREC", "6", "-ADD_HEADER",
         "-AUTO_SAVE", "OFF", "-SAVE_CLOUDS"],
        cwd=str(export_dir), capture_output=True, text=True, check=False,
    )
    stem = bin_path.stem
    produced = list(bin_path.parent.glob(f"{stem}_*.asc")) + list(export_dir.glob("*.asc"))  # CloudCompare may write next to the .bin or into the working folder
    unique = {p.name: p for p in produced}
    if not unique:
        raise RuntimeError(
            "CloudCompare export produced no ASC files.\n"
            f"stdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-2000:]}"
        )

    # Move all exported files into export_dir.
    for name, src in sorted(unique.items()):
        dst = export_dir / name
        if src.resolve() != dst.resolve():
            if dst.exists():
                dst.unlink()
            src.replace(dst)

    existing = _indexed_asc_files(list(export_dir.glob("*.asc")))
    if len(existing) < 2:
        raise RuntimeError(f"Expected multiple bin clouds, found {len(existing)} in {export_dir}")
    return [existing[i] for i in sorted(existing)]


# Read x, y, z and, if the header has a 'Classification' column, the class (last column) from an ASC file.
def _read_asc_xyz_and_class(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    rows: list[list[float]] = []
    classes: list[float] = []
    has_class = False
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        header = ""
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("//") or s.startswith("#"):
                header = s.lower()
                has_class = "classification" in header
                continue
            parts = s.replace(",", " ").split()
            if len(parts) < 3:
                continue
            try:
                rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
                if has_class and len(parts) >= 4:
                    classes.append(float(parts[-1]))
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"No XYZ points in ASC: {path}")
    xyz = np.asarray(rows, dtype=np.float64)
    cls_arr = (
        np.asarray(classes, dtype=np.float64)
        if classes and len(classes) == len(rows) else None
    )
    return xyz, cls_arr


# Load the ground-truth plant: one cloud per class from the .bin (via ASC export).
# Returns all points stacked together and the class label of each point.
def load_plant_from_bin(
    bin_path: Path, *, cache_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    cache = cache_dir or (bin_path.parent / "iou_evaluation" / f"{bin_path.stem}_asc")
    asc_files = export_bin_clouds_to_asc(bin_path, cache)

    by_idx = _indexed_asc_files(asc_files)
    asc_files = [by_idx[i] for i in sorted(by_idx)]

    all_pts: list[np.ndarray] = []
    all_cls: list[np.ndarray] = []
    print(f"    Bin clouds used: {len(asc_files)}")
    for cloud_idx, asc in enumerate(asc_files):
        pts, cls_col = _read_asc_xyz_and_class(asc)
        n = len(pts)
        if cls_col is not None and len(np.unique(cls_col)) == 1:  # whole cloud has one class -> use it
            cid = int(np.unique(cls_col)[0])
        elif cls_col is not None:  # cloud contains several classes -> keep the per-point classes
            all_pts.append(pts)
            all_cls.append(cls_col.astype(np.int32))
            print(f"    mixed classes in {asc.name}: n={n:,}")
            continue
        else:  # no class column -> use the cloud's position in the file as its class
            cid = cloud_idx
            print(f"    Warning: no Classification in {asc.name}; using index {cid}")
        all_pts.append(pts)
        all_cls.append(np.full(n, cid, dtype=np.int32))
        print(f"    class {cid}: {n:,} pts from {asc.name}")

    xyz = np.vstack(all_pts)
    labels = np.concatenate(all_cls).astype(np.int32)
    print(
        f"    Loaded {len(xyz):,} points from .bin; "
        f"classes={sorted(int(i) for i in np.unique(labels))}"
    )
    return xyz, labels


# Classification for IoU: run steps 1, 2 and 5 and label each work point 0 = stem, 1..n = leaf cluster.
# No ground-truth labels are used here.
def classify_plant_for_iou(
    xyz: np.ndarray, cfg: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray]:
    center = xyz.mean(axis=0)
    xyz_c = xyz - center
    prep = preprocess_point_cloud(xyz_c, cfg, rgb=None)
    seg = segment_stem_and_leaf(prep, cfg)
    leaf = detect_leaf_clusters(seg, cfg)

    n = len(prep.xyz_work)
    pred_work = np.full(n, -1, dtype=np.int32)  # -1 = not labelled yet
    pred_work[seg.stem_mask] = 0  # stem = class 0
    leaf_idx = np.where(seg.leaf_mask)[0]
    if leaf_idx.size and leaf.clusters:
        leaf_pts = prep.xyz_work[leaf_idx]
        labs = np.full(len(leaf_idx), -1, dtype=np.int32)
        assigned = np.zeros(len(leaf_idx), dtype=bool)
        match_eps = max(cfg.leaf_cluster_eps, cfg.voxel_size * 2.5)  # how close a leaf point must be to a cluster to take its id
        # Leaf points near a cluster get that cluster's id (first cluster wins).
        for cid, cluster in enumerate(leaf.clusters):
            d, _ = cKDTree(cluster).query(leaf_pts, k=1, workers=-1)
            take = (d <= match_eps) & (~assigned)
            labs[take] = cid + 1
            assigned[take] = True
        # Remaining leaf points: id of the nearest cluster.
        if not np.all(assigned):
            rem = np.where(~assigned)[0]
            trees = [cKDTree(c) for c in leaf.clusters]
            for i in rem:
                dists = [t.query(leaf_pts[i], k=1)[0] for t in trees]
                labs[i] = int(np.argmin(dists)) + 1
        pred_work[leaf_idx] = labs

    # Points still unlabelled (neither stem nor leaf): copy the label of the nearest labelled point.
    unlabeled = pred_work < 0
    if np.any(unlabeled) and np.any(pred_work >= 0):
        known = prep.xyz_work[~unlabeled]
        known_l = pred_work[~unlabeled]
        _, nn = cKDTree(known).query(prep.xyz_work[unlabeled], k=1, workers=-1)
        pred_work[unlabeled] = known_l[nn]
    elif np.any(unlabeled):
        pred_work[unlabeled] = 0

    return prep.xyz_work + center, pred_work  # move back to the original coordinates


# Copy labels from the downsampled work cloud to every full-resolution point (nearest neighbour).
def propagate_labels(
    xyz_work: np.ndarray, pred_work: np.ndarray, xyz_full: np.ndarray,
) -> np.ndarray:
    _, nn = cKDTree(xyz_work).query(xyz_full, k=1, workers=-1)
    return pred_work[nn].astype(np.int32)


# IoU between one predicted class and one GT class, plus the point counts.
def _pair_iou(
    pred: np.ndarray, gt: np.ndarray, pred_id: int, gt_id: int,
) -> tuple[float, int, int, int, int]:
    p = pred == pred_id
    g = gt == gt_id
    inter = int(np.count_nonzero(p & g))
    union = int(np.count_nonzero(p | g))
    iou = float(inter / union) if union else 0.0
    return iou, inter, union, int(np.count_nonzero(g)), int(np.count_nonzero(p))


# Build the IoU table.
# Stem: pred 0 vs GT 0. Leaves: Hungarian matching (linear_sum_assignment) to maximise the total IoU;
# pairs below min_match_iou count as unmatched. Unmatched GT leaves and predicted leaves get IoU 0.
# If the shoot has no labelled stem (or no labelled leaves), that IoU is NaN and is not part of the mean.
def compute_matched_mapping(
    pred: np.ndarray, gt: np.ndarray, *, min_match_iou: float = 0.05,
) -> tuple[list[MatchRow], dict[str, float], float]:
    rows: list[MatchRow] = []
    iou, inter, union, gt_n, pred_n = _pair_iou(pred, gt, 0, 0)
    if gt_n == 0:  # no labelled stem: nothing to compare with
        iou = float("nan")
    rows.append(MatchRow(0, 0, "stem", iou, inter, union, gt_n, pred_n))

    pred_leaf_ids = sorted(int(i) for i in np.unique(pred) if i > 0)
    gt_leaf_ids = sorted(int(i) for i in np.unique(gt) if i > 0)
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()

    if pred_leaf_ids and gt_leaf_ids:
        cost = np.zeros((len(pred_leaf_ids), len(gt_leaf_ids)), dtype=np.float64)  # negative IoU, because the solver minimises cost
        for i, pid in enumerate(pred_leaf_ids):
            for j, gid in enumerate(gt_leaf_ids):
                cost[i, j] = -_pair_iou(pred, gt, pid, gid)[0]
        for i, j in zip(*linear_sum_assignment(cost)):
            pid, gid = pred_leaf_ids[i], gt_leaf_ids[j]
            iou_ij, inter, union, gt_n, pred_n = _pair_iou(pred, gt, pid, gid)
            if iou_ij < min_match_iou:
                continue
            rows.append(MatchRow(gid, pid, f"leaf_{gid}", iou_ij, inter, union, gt_n, pred_n))
            matched_gt.add(gid)
            matched_pred.add(pid)

    for gid in gt_leaf_ids:
        if gid not in matched_gt:
            n = int(np.count_nonzero(gt == gid))
            rows.append(MatchRow(gid, None, f"leaf_{gid}", 0.0, 0, n, n, 0))
    for pid in pred_leaf_ids:
        if pid not in matched_pred:
            n = int(np.count_nonzero(pred == pid))
            rows.append(MatchRow(-1, pid, f"pred_leaf_{pid}_unmatched", 0.0, 0, n, 0, n))

    rows.sort(key=lambda r: (  # order: stem, GT leaves by id, then unmatched predictions
        0 if r.gt_id == 0 else 1 if r.gt_id > 0 else 2,
        r.gt_id if r.gt_id >= 0 else 999,
        r.pred_id if r.pred_id is not None else 999,
    ))

    def _bin_iou(a: np.ndarray, b: np.ndarray) -> float:  # b = ground truth
        if not np.any(b):
            return float("nan")
        return float(np.count_nonzero(a & b) / np.count_nonzero(a | b))

    binary = {  # stem-vs-rest and leaf-vs-rest IoU
        "stem_iou": _bin_iou(pred == 0, gt == 0),
        "leaf_iou": _bin_iou(pred > 0, gt > 0),
    }
    scored = [r.iou for r in rows if r.gt_id >= 0 and not math.isnan(r.iou)]  # mean IoU over GT classes (unmatched predictions are not counted)
    mean_iou = float(np.mean(scored)) if scored else float("nan")
    return rows, binary, mean_iou


def _format_iou(iou: float, digits: int = 4) -> str:
    return "n/a" if math.isnan(iou) else f"{iou:.{digits}f}"


# Print the IoU table to the terminal and return it as text (also shown in the viewer).
# leaf_areas_cm2: GT leaf id -> leaf area (cm^2) from the structure part; rows without an area show "-".
def print_mapping_table(
    rows: list[MatchRow], binary: dict[str, float], mean_iou: float, *, title: str,
    leaf_areas_cm2: dict[int, float] | None = None,
) -> str:
    areas = leaf_areas_cm2 or {}
    lines = [
        title, "-" * 79,
        f"{'GT':>4} {'Pred':>6}  {'Name':<26} {'IoU':>8} {'GT pts':>9} {'Pred pts':>9} {'Area cm2':>11}",
        "-" * 79,
    ]
    for r in rows:
        pred_s = "-" if r.pred_id is None else str(r.pred_id)
        area_s = f"{areas[r.gt_id]:.2f}" if (r.gt_id > 0 and r.gt_id in areas) else "-"
        lines.append(
            f"{r.gt_id:>4} {pred_s:>6}  {r.name:<26} {_format_iou(r.iou):>8} "
            f"{r.gt_count:>9,} {r.pred_count:>9,} {area_s:>11}"
        )
    lines.append("-" * 79)
    lines.append(
        f"Binary stem IoU={_format_iou(binary['stem_iou'])}  |  "
        f"Binary leaf IoU={_format_iou(binary['leaf_iou'])}  |  Mean IoU={_format_iou(mean_iou)}"
    )
    if areas:
        lines.append(f"Total leaf area = {sum(areas.values()):.2f} cm2")
    text = "\n".join(lines)
    print(text)
    return text


# Save the IoU table and the summary IoUs to CSV.
def write_iou_report(
    path: Path, rows: list[MatchRow], binary: dict[str, float], mean_iou: float,
    leaf_areas_cm2: dict[int, float] | None = None,
) -> None:
    areas = leaf_areas_cm2 or {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gt_id", "pred_id", "name", "iou", "intersection", "union", "gt_count", "pred_count",
                    "leaf_area_cm2"])
        for r in rows:
            area_s = f"{areas[r.gt_id]:.2f}" if (r.gt_id > 0 and r.gt_id in areas) else ""
            w.writerow([
                r.gt_id, "" if r.pred_id is None else r.pred_id,
                r.name, _format_iou(r.iou, 6), r.intersection, r.union, r.gt_count, r.pred_count, area_s,
            ])
        w.writerow([])
        w.writerow(["binary_stem_iou", _format_iou(binary["stem_iou"], 6)])
        w.writerow(["binary_leaf_iou", _format_iou(binary["leaf_iou"], 6)])
        w.writerow(["mean_iou", _format_iou(mean_iou, 6)])


def labels_to_rgb(labels: np.ndarray) -> np.ndarray:
    """
    Vectorised label → RGB.

    - Class 0..50: stem / leaf palette
    - Class >= 100: unmatched Python predictions (encoded as 100 + pred_id)
      each get their own color from the 50-leaf palette (no shared grey)
    - Negative / other: unmatched grey
    """
    lab = labels.astype(int, copy=False)
    rgb = np.broadcast_to(
        np.asarray(UNMATCHED_COLOR, dtype=np.float64), (len(lab), 3)
    ).copy()

    known = (lab >= 0) & (lab <= max(CLASS_COLORS))
    if np.any(known):
        rgb[known] = _COLOR_LUT[lab[known]]

    # Unmatched predictions: 100 + pred_id → distinct leaf colors
    extra = lab >= 100
    if np.any(extra):
        rgb[extra] = _LEAF_PALETTE[(lab[extra] - 100) % len(_LEAF_PALETTE)]

    return rgb


# Random subset of at most max_pts points (same subset for all arrays) to keep the viewer fast.
def _subsample(xyz: np.ndarray, *arrays: np.ndarray, max_pts: int = 100_000):
    if len(xyz) <= max_pts:
        return (xyz, *arrays)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(xyz), max_pts, replace=False)
    return (xyz[idx], *(a[idx] for a in arrays))


# The points that the classification views need: the random subset they show, centred like the structure.
def _points_for_view(xyz: np.ndarray, pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _subsample((xyz - xyz.mean(axis=0)).astype(np.float32), pred, gt)


# Label position for each class: its point farthest from the stem (and fairly high),
# moved a little outward and upward so the text does not cover the points.
def _class_label_anchors(
    pts: np.ndarray, labels: np.ndarray, *, name_of,
) -> tuple[np.ndarray, list[str]]:
    stem_mask = labels == 0
    stem_xy = pts[stem_mask, :2].mean(axis=0) if np.any(stem_mask) else pts[:, :2].mean(axis=0)
    anchors: list[np.ndarray] = []
    texts: list[str] = []
    for cid in sorted(int(i) for i in np.unique(labels) if i >= 0):
        mask = labels == cid
        if not np.any(mask):
            continue
        seg = pts[mask]
        radial = np.linalg.norm(seg[:, :2] - stem_xy, axis=1)
        tip_score = 0.65 * radial + 0.35 * (seg[:, 2] - seg[:, 2].min())  # 65% distance from the stem + 35% height above the class bottom
        tip = seg[int(np.argmax(tip_score))].copy()
        rvec = tip[:2] - stem_xy
        rn = float(np.linalg.norm(rvec))
        if rn > 1e-9:
            tip[:2] += (rvec / rn) * 0.018
        tip[2] += 0.012
        anchors.append(tip)
        texts.append(name_of(cid))
    if not anchors:
        return np.zeros((0, 3), dtype=np.float64), []
    return np.asarray(anchors, dtype=np.float64), texts


# Renumber predictions to the GT ids they were matched to, so both views use the same colours.
# Stem stays 0; unmatched predictions become 100 + pred_id.
def _remap_pred_to_gt_ids(pred: np.ndarray, match_rows: list[MatchRow]) -> np.ndarray:
    remapped = np.full_like(pred, -1)
    remapped[pred == 0] = 0
    for r in match_rows:
        if r.gt_id > 0 and r.pred_id is not None:
            remapped[pred == r.pred_id] = r.gt_id
    for pid in np.unique(pred):
        pid = int(pid)
        if pid <= 0:
            continue
        if not any(r.pred_id == pid and r.gt_id > 0 for r in match_rows):
            remapped[pred == pid] = 100 + pid
    return remapped


# Two PyVista clouds of the same points: one coloured by GT, one by the remapped prediction.
def _classification_clouds(
    xyz: np.ndarray, pred: np.ndarray, gt: np.ndarray, match_rows: list[MatchRow],
) -> tuple[np.ndarray, pv.PolyData, pv.PolyData]:
    origin = xyz.mean(axis=0)  # centre for display
    remapped = _remap_pred_to_gt_ids(pred, match_rows)
    xyz_v, gt_v, rem_v = _subsample(xyz, gt, remapped, max_pts=100_000)
    pts = xyz_v - origin
    cloud_g = pv.PolyData(pts)
    cloud_g["rgb"] = (labels_to_rgb(gt_v) * 255).astype(np.uint8)
    cloud_p = pv.PolyData(pts)
    cloud_p["rgb"] = (labels_to_rgb(rem_v) * 255).astype(np.uint8)
    return pts, cloud_g, cloud_p


def _add_pyvista_class_labels(
    plotter: pv.Plotter, anchors: np.ndarray, texts: list[str], font_size: int = 13,
) -> None:
    """Shared helper for adding class labels to a PyVista subplot."""
    if not texts:
        return
    plotter.add_point_labels(
        anchors, texts, font_size=font_size, point_size=0, show_points=False,
        shape="rounded_rect", shape_opacity=0.85, margin=3,
        bold=True, text_color="white", shape_color="black", always_visible=True,
    )


# Three-panel viewer: GT | Python classification (+ IoU table) | plant structure. Cameras are linked.
def visualize_combined_viewer(
    xyz: np.ndarray, pred: np.ndarray, gt: np.ndarray,
    match_rows: list[MatchRow], table_text: str,
    result: PipelineResult, prep: PreprocessResult,
    leaf_display_ids: list[int] | None = None, title: str = "Plant classification + structure",
) -> None:
    pts, cloud_g, cloud_p = _classification_clouds(xyz, pred, gt, match_rows)

    def _gt_name(cid: int) -> str:
        return "stem" if cid == 0 else f"leaf_{cid}"

    def _pred_name(cid: int) -> str:
        if cid == 0:
            return "stem"
        if cid >= 100:
            return f"pred_{cid - 100}"
        return f"leaf_{cid}"

    _, gt_v, rem_v = _subsample(xyz, gt, _remap_pred_to_gt_ids(pred, match_rows), max_pts=100_000)  # same random subset as in _classification_clouds (fixed seed)
    gt_anchors, gt_texts = _class_label_anchors(pts, gt_v, name_of=_gt_name)
    pred_anchors, pred_texts = _class_label_anchors(pts, rem_v, name_of=_pred_name)

    plotter = pv.Plotter(shape=(1, 3), window_size=(2200, 900), title=title)
    plotter.set_background("white")

    plotter.subplot(0, 0)
    plotter.add_text("CloudCompare .bin GT", font_size=13, color="black")
    plotter.add_mesh(cloud_g, scalars="rgb", rgb=True, point_size=3.0)
    _add_pyvista_class_labels(plotter, gt_anchors, gt_texts)

    plotter.subplot(0, 1)
    plotter.add_text("Python classification", font_size=13, color="black")
    plotter.add_mesh(cloud_p, scalars="rgb", rgb=True, point_size=3.0)
    _add_pyvista_class_labels(plotter, pred_anchors, pred_texts)
    if not _parent_window():  # the selection window shows the table below the 3D view
        short = table_text.splitlines()[:16]  # first 16 lines of the IoU table
        plotter.add_text("\n".join(short), position=IOU_TABLE_POSITION, font_size=9, color="black")

    plotter.subplot(0, 2)
    plotter.add_text("Plant structure", font_size=13, color="black")
    _populate_structure_scene(plotter, result, prep, leaf_display_ids=leaf_display_ids)

    plotter.link_views()  # rotate / zoom all panels together
    _show_view(plotter, pts)


# Two-panel viewer: GT | Python classification with the IoU table.
def visualize_gt_vs_prediction(
    xyz: np.ndarray, pred: np.ndarray, gt: np.ndarray,
    match_rows: list[MatchRow], table_text: str, title: str = "CloudCompare .bin GT | Python prediction",
) -> None:
    pts, cloud_g, cloud_p = _classification_clouds(xyz, pred, gt, match_rows)
    remapped = _remap_pred_to_gt_ids(pred, match_rows)

    def _gt_name(cid: int) -> str:
        return "stem" if cid == 0 else f"leaf_{cid}"

    def _pred_name(cid: int) -> str:
        if cid == 0:
            return "stem"
        if cid >= 100:
            return f"pred_{cid - 100}"
        return f"leaf_{cid}"

    _, gt_v, rem_v = _subsample(xyz, gt, remapped, max_pts=100_000)
    gt_anchors, gt_texts = _class_label_anchors(pts, gt_v, name_of=_gt_name)
    pred_anchors, pred_texts = _class_label_anchors(pts, rem_v, name_of=_pred_name)

    plotter = pv.Plotter(shape=(1, 2), window_size=(1700, 900), title=title)
    plotter.set_background("white")

    plotter.subplot(0, 0)
    plotter.add_text("CloudCompare .bin GT", font_size=14, color="black")
    plotter.add_mesh(cloud_g, scalars="rgb", rgb=True, point_size=3.0)
    _add_pyvista_class_labels(plotter, gt_anchors, gt_texts, font_size=14)

    plotter.subplot(0, 1)
    plotter.add_text("Python classification", font_size=14, color="black")
    plotter.add_mesh(cloud_p, scalars="rgb", rgb=True, point_size=3.0)
    _add_pyvista_class_labels(plotter, pred_anchors, pred_texts, font_size=14)

    if not _parent_window():  # the selection window shows the table below the 3D view
        plotter.subplot(0, 1)  # right panel again, to add the IoU table
        short = table_text.splitlines()[:16]
        plotter.add_text("\n".join(short), position=IOU_TABLE_POSITION, font_size=9, color="black")
    plotter.link_views()  # rotate / zoom both panels together
    _show_view(plotter, pts)


# Part A: load one shoot (or, without a shoot, the whole .bin as one plant), classify it without GT,
# compute IoU, save CSV, optionally show it.
def run_iou_evaluation(
    bin_path: Path, cfg: PipelineConfig, output_dir: Path, *,
    shoot: Shoot | None = None, visualize: bool = True, min_match_iou: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[MatchRow], str]:
    if shoot is not None:
        print(f"[1] Shoot {shoot.name} (plant_id {shoot.plant_id}, shoot_id {shoot.shoot_id}) from {bin_path}")
        xyz, gt = shoot.load()
    else:
        print(f"[1] Plant .bin (geometry + GT): {bin_path}")
        xyz, gt = load_plant_from_bin(bin_path)
    print(f"    Points: {len(xyz):,}")
    print(
        f"    GT class counts: "
        + ", ".join(
            f"{c}:{int(np.count_nonzero(gt == c)):,}"
            for c in sorted(int(i) for i in np.unique(gt) if i >= 0)
        )
    )
    if not np.any(gt == 0):
        print("    Note: this shoot has no labelled stem. The stem IoU is n/a and not part of the mean;")
        print("          stem length, insertion heights and angles rely on what the method takes for the stem.")
    if not np.any(gt > 0):
        print("    Note: this shoot has no labelled leaves. The leaf IoU is n/a and not part of the mean.")

    print("[2] Geometric classification (stem + leaf clusters) -- no GT labels used")
    xyz_work, pred_work = classify_plant_for_iou(xyz, cfg)
    pred = propagate_labels(xyz_work, pred_work, xyz)
    print(
        f"    Work points: {len(xyz_work):,} | "
        f"Pred classes: {sorted(int(i) for i in np.unique(pred))}"
    )

    print("[3] IoU: Python prediction  vs  CloudCompare .bin GT")
    rows, binary, mean_iou = compute_matched_mapping(pred, gt, min_match_iou=min_match_iou)
    table = print_mapping_table(rows, binary, mean_iou, title="Python prediction  vs  CloudCompare .bin GT")

    output_dir.mkdir(parents=True, exist_ok=True)
    write_iou_report(output_dir / "iou_python_vs_bin.csv", rows, binary, mean_iou)
    print(f"[4] Wrote IoU CSV -> {output_dir / 'iou_python_vs_bin.csv'}")

    if visualize:
        print("[5] Viewer: CloudCompare .bin GT | Python prediction")
        visualize_gt_vs_prediction(xyz, pred, gt, rows, table)

    return xyz, pred, gt, rows, table, binary, mean_iou


# Make the structure leaf numbering match the classification / GT numbering.
# Part A and Part B find the same leaf clusters in the same order, so structure cluster i is predicted leaf i + 1.
# Each leaf gets the id of its matched GT leaf, or 100 + predicted id if it has no match (so that it cannot take
# the number of a real leaf). Then the leaves are sorted by id and the measurements are recomputed.
def _match_structure_leaves_to_classification(
    result: PipelineResult, match_rows: list[MatchRow], cfg: PipelineConfig | None = None,
) -> tuple[PipelineResult, list[int]]:
    if len(result.leaf_skeleton.paths) == 0:
        return result, []

    # pred id -> GT id from the IoU matching.
    pred_to_gt: dict[int, int] = {}
    for row in match_rows:
        if row.pred_id is not None and row.gt_id > 0:
            pred_to_gt[row.pred_id] = row.gt_id

    # Id for every leaf skeleton.
    skel_gt_ids = [pred_to_gt.get(ci + 1, 100 + ci + 1) for ci in result.leaf_skeleton.cluster_indices]

    # Use the same ids in the skeleton graph (until here it counts the leaves 0, 1, 2, ...).
    graph = result.skeleton_graph.graph
    for data in [d for _, d in graph.nodes(data=True)] + [d for *_, d in graph.edges(data=True)]:
        if "leaf_id" in data:
            data["leaf_id"] = skel_gt_ids[data["leaf_id"]]

    # Sort the leaves by id.
    final_indices = sorted(range(len(skel_gt_ids)), key=lambda i: skel_gt_ids[i])
    gt_ids_sorted = [skel_gt_ids[i] for i in final_indices]

    # Rebuild leaf skeleton, smoothed paths and clusters in the new order.
    ls = result.leaf_skeleton
    new_paths = [ls.paths[i] for i in final_indices]
    new_junctions = ls.junctions[final_indices] if len(ls.junctions) > 0 else ls.junctions
    new_jsi = ls.junction_stem_indices[final_indices] if len(ls.junction_stem_indices) > 0 else ls.junction_stem_indices
    new_tips = ls.tips[final_indices] if len(ls.tips) > 0 else ls.tips
    new_ci = [ls.cluster_indices[i] for i in final_indices]

    new_leaf_sk = LeafSkeletonResult(
        junctions=new_junctions, junction_stem_indices=new_jsi,
        paths=new_paths, tips=new_tips, cluster_indices=new_ci,
    )

    new_sm_leaves = [result.smoothed_leaf_paths[i] for i in final_indices]

    new_clusters = [result.leaf_clusters.clusters[ci] for ci in new_ci
                    if ci < len(result.leaf_clusters.clusters)]

    # Measurements again, now in GT order. new_leaf_sk.cluster_indices still point into the original cluster list.
    new_measurements = compute_measurements(
        result.smoothed_stem, new_leaf_sk, result.skeleton_graph,
        new_sm_leaves, plant_xyz=result.preprocess.xyz_clean,
        leaf_clusters=result.leaf_clusters.clusters, cfg=cfg,
    )

    new_result = PipelineResult(
        preprocess=result.preprocess, segmentation=result.segmentation,
        plant_graph=result.plant_graph, stem_skeleton=result.stem_skeleton,
        leaf_clusters=LeafClusterResult(
            clusters=new_clusters, labels=result.leaf_clusters.labels,
            n_dbscan=result.leaf_clusters.n_dbscan, n_split=result.leaf_clusters.n_split,
        ),
        leaf_skeleton=new_leaf_sk, smoothed_stem=result.smoothed_stem,
        smoothed_leaf_paths=new_sm_leaves, skeleton_graph=result.skeleton_graph,
        measurements=new_measurements,
    )

    m = new_measurements
    print(f"\n    === Corrected per-leaf measurements (classification numbering) ===")
    print(f"    Plant bottom (reference): 0.00 cm")
    print(f"    Plant height:   {m.plant_height_m*100:.2f} cm")
    print(f"    Insertion height = junction Z - plant bottom Z")
    for i, (gid, h, a, L, wd, ar) in enumerate(zip(
        gt_ids_sorted, m.insertion_heights_m, m.leaf_angles_deg, m.leaf_lengths_m,
        m.leaf_widths_m, m.leaf_areas_m2,
    )):
        print(
            f"    {_leaf_name(gid)}: insertion_height={h*100:.2f} cm, "
            f"stem_leaf_angle={a:.1f} deg, geodesic_length={L:.4f} m, "
            f"max_width={wd*100:.2f} cm, area={ar*1e4:.2f} cm^2"
        )
    print(f"    Total leaf area: {sum(m.leaf_areas_m2)*1e4:.2f} cm^2")

    return new_result, gt_ids_sorted


# Full run: Part A (classification + IoU), then Part B (structure), then the combined viewer.
def run_classification_and_structure(
    bin_path: Path, cfg: PipelineConfig, output_dir: Path, *,
    shoot: Shoot | None = None, visualize: bool = True, min_match_iou: float = 0.05,
    show_o3d_steps: bool = False, run_structure: bool = True,
) -> tuple[PipelineResult | None, dict[str, float], float]:  # structure result, stem and leaf IoU, mean IoU
    name = shoot.name if shoot is not None else bin_path.stem  # shown in the title of the 3D view
    print("=" * 72)
    print("PART A -- Plant classification + IoU vs CloudCompare GT")
    print("=" * 72)
    xyz, pred, gt, rows, table, binary, mean_iou = run_iou_evaluation(
        bin_path, cfg, output_dir, shoot=shoot, visualize=False, min_match_iou=min_match_iou,
    )

    if not run_structure:
        show = partial(
            visualize_gt_vs_prediction, *_points_for_view(xyz, pred, gt), rows, table,
            title=f"{name}: ground truth | classification",
        )
        save_view(output_dir, table, show)
        if visualize:
            show()
        return None, binary, mean_iou

    print()
    print("=" * 72)
    print("PART B -- Plant structure")
    print("=" * 72)
    structure_dir = output_dir / "skeleton_output"
    cfg.output_dir = structure_dir  # structure outputs go to <output_dir>/skeleton_output
    result = run_structure_from_xyz(xyz, cfg, show_o3d_steps=show_o3d_steps, show_pyvista=False)  # viewer off here; the combined viewer is shown at the end

    print("[Structure <-> Classification] Matching leaf numbering ...")
    result, gt_leaf_ids = _match_structure_leaves_to_classification(result, rows, cfg=cfg)
    save_outputs(result, structure_dir, gt_leaf_ids)  # again, now with the ground-truth leaf ids

    # Same IoU table again, now with the leaf area (cm^2) of each GT leaf from the structure part.
    leaf_areas_cm2 = {
        int(gid): a * 1e4 for gid, a in zip(gt_leaf_ids, result.measurements.leaf_areas_m2) if gid > 0
    }
    print()
    table = print_mapping_table(
        rows, binary, mean_iou, title="Python prediction  vs  CloudCompare .bin GT  (with leaf area)",
        leaf_areas_cm2=leaf_areas_cm2,
    )
    write_iou_report(output_dir / "iou_python_vs_bin.csv", rows, binary, mean_iou, leaf_areas_cm2)
    print(f"    Updated IoU CSV with leaf areas -> {output_dir / 'iou_python_vs_bin.csv'}")

    show = partial(
        visualize_combined_viewer, *_points_for_view(xyz, pred, gt), rows, table, *_structure_for_view(result),
        leaf_display_ids=gt_leaf_ids, title=f"{name}: ground truth | classification | structure",
    )
    save_view(output_dir, table, show)
    if visualize:
        print("[Combined viewer] GT | classification | structure")
        show()

    return result, binary, mean_iou


# Part B for one shoot without Part A (--skeleton_only).
def run_structure_only(shoot: Shoot, cfg: PipelineConfig, output_dir: Path, **viewer_options: bool) -> PipelineResult:
    cfg.output_dir = output_dir / "skeleton_output"
    result = run_structure_from_xyz(shoot.load()[0], cfg, **viewer_options)
    text = (cfg.output_dir / "leaf_measurements.csv").read_text()
    save_view(output_dir, text, partial(pyvista_viewer, *_structure_for_view(result)))
    return result


ALL_SHOOTS_FILE = "all_shoots.csv"  # table with the results of all shoots, next to their results folders
RUN_ALL_TEXT = "Running all"  # printed when this file has been created; the shoot selection window waits for it


# Run every shoot, one after the other and without 3D views. The results of each shoot are saved in its own folder,
# exactly like in a single run. Prints a table with one line per shoot and the average IoUs, and saves it as
# all_shoots.csv. If a shoot fails, its line shows the reason and the next shoot is run.
def run_all_shoots(
    bin_path: Path, shoots: list[Shoot], cfg: PipelineConfig, output_dir: Path, *,
    min_match_iou: float = 0.05, skeleton_only: bool = False, classification_only: bool = False,
) -> None:
    table_path = output_dir / ALL_SHOOTS_FILE
    table_line = "{:>7}  {:<12} {:>10} {:>10} {:>10} {:>10} {:>10} {:>13} {:>11} {:>9} {:>14}".format
    scores: list[tuple[float, float, float]] = []  # stem, leaf and mean IoU of each shoot
    failed: list[str] = []

    output_dir.mkdir(parents=True, exist_ok=True)
    with table_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)

        def _add_row(text: str, *cells: Any) -> None:  # save, then print: the window reads the file when a line arrives
            w.writerow(cells)
            f.flush()  # if the run is stopped, the finished shoots are in the file
            print(text)

        _add_row(
            f"{RUN_ALL_TEXT} {len(shoots)} shoots of {bin_path}\n",
            "shoot", "plant_id", "shoot_id", "points", "binary_stem_iou", "binary_leaf_iou", "mean_iou",
            "gt_leaves", "found_leaves", "plant_height_cm", "stem_length_cm", "total_leaf_area_cm2", "error",
        )
        print(table_line("", "Shoot", "Points", "Stem IoU", "Leaf IoU", "Mean IoU",
                         "GT leaves", "Found leaves", "Height cm", "Stem cm", "Leaf area cm2"))
        for number, shoot in enumerate(shoots, start=1):
            count = f"{number}/{len(shoots)}"
            ids = (shoot.name, shoot.plant_id, shoot.shoot_id, shoot.n_points)
            shoot_dir = output_dir / shoot.name
            ious = ["n/a"] * 3
            traits = ["n/a"] * 4
            try:
                with contextlib.redirect_stdout(io.StringIO()):  # leave out the long text of a single run
                    if skeleton_only:
                        result = run_structure_only(shoot, cfg, shoot_dir, show_pyvista=False)
                    else:
                        result, binary, mean_iou = run_classification_and_structure(
                            bin_path, cfg, shoot_dir, shoot=shoot, visualize=False,
                            min_match_iou=min_match_iou, run_structure=not classification_only,
                        )
                        scores.append((binary["stem_iou"], binary["leaf_iou"], mean_iou))
                        ious = [_format_iou(iou) for iou in scores[-1]]
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}".splitlines()[0]
                failed.append(shoot.name)
                _add_row(f"{count:>7}  {shoot.name:<12} failed: {reason}", *ids, *[""] * 8, reason)
                continue
            if result is not None:
                m = result.measurements
                traits = [m.n_leaves, f"{m.plant_height_m*100:.2f}", f"{m.stem_length_m*100:.2f}",
                          f"{sum(m.leaf_areas_m2)*1e4:.2f}"]
            _add_row(
                table_line(count, shoot.name, f"{shoot.n_points:,}", *ious, shoot.n_leaves, *traits),
                *ids, *ious, shoot.n_leaves, *traits, "",
            )

        if scores:
            averages = []
            for column in zip(*scores):  # a missing stem or missing leaves (n/a) do not count
                known = [iou for iou in column if not math.isnan(iou)]
                averages.append(_format_iou(float(np.mean(known)) if known else float("nan")))
            _add_row(
                "\n" + table_line("", "Average", "", *averages, *[""] * 5).rstrip(),
                "average", "", "", "", *averages, *[""] * 6,
            )

    print()
    if failed:
        print(f"{len(failed)} of {len(shoots)} shoots failed: {', '.join(failed)}. A single run shows the details.\n")
    print(f"This table:            {table_path}")
    print(f"Results of each shoot: {output_dir / '<shoot>'}")


# =============================================================================
# Shoot selection window
# =============================================================================

WINDOW_TITLE = "Plant structure"


VIEW_INSIDE_WINDOW = sys.platform == "win32"  # other systems cannot draw in the window of another process: own window there
VIEW_HINT = "The 3D view appears here."

# Table of all shoots: column in all_shoots.csv -> heading and width in pixels
TABLE_COLUMNS = {
    "shoot": ("Shoot", 74), "points": ("Points", 60),
    "binary_stem_iou": ("Stem IoU", 60), "binary_leaf_iou": ("Leaf IoU", 56), "mean_iou": ("Mean IoU", 64),
    "gt_leaves": ("GT leaves", 62), "found_leaves": ("Found leaves", 82),
    "plant_height_cm": ("Height cm", 68), "stem_length_cm": ("Stem cm", 60), "total_leaf_area_cm2": ("Leaf area cm²", 84),
}


# Window to choose a plant and a shoot, run it and see the result: the 3D view and, below it, the printed output.
# "Run all" runs every shoot and lists the results in a table on the left. Selecting a shoot in this table shows its
# saved 3D view and its IoU table on the right, without computing it again.
# The work is done by other processes (this script with other options), so the window keeps responding: one process for
# every run, and one that shows all 3D views.
class ShootPicker:
    def __init__(self, bin_path: Path, shoots: list[Shoot], script_args: list[str], out_dir: Path) -> None:
        import tkinter as tk  # only needed for this window
        from tkinter import ttk
        from tkinter.scrolledtext import ScrolledText

        self.bin_path = bin_path
        self.script_args = script_args  # other command-line options, passed on to every run
        self.out_dir = out_dir  # holds one results folder per shoot and the table of all shoots
        self.table_path = out_dir / ALL_SHOOTS_FILE
        self.shoots_by_name = {shoot.name: shoot for shoot in shoots}
        self.shoots_by_plant: dict[int, list[Shoot]] = {}
        for shoot in shoots:
            self.shoots_by_plant.setdefault(shoot.plant_id, []).append(shoot)

        self.process: subprocess.Popen | None = None  # the latest run
        self.running: Shoot | None = None  # the shoot it runs (None = all plants)
        self.run_name = ""
        self.run_text = ""  # everything it has printed so far
        self.follow_run = False  # True while the text area shows what the run prints
        self.computing = False  # True until the run has ended
        self.started = 0.0
        self.viewer: subprocess.Popen | None = None  # the process that shows the 3D views
        self.viewed = ""  # name of the shoot in the 3D view
        self.errors: dict[str, str] = {}  # shoots in the table that failed, with the reason
        self.lines: queue.Queue[tuple[subprocess.Popen, str | None]] = queue.Queue()  # output lines (None = process has ended)

        self.root = tk.Tk()
        self.root.title(WINDOW_TITLE)
        self.root.geometry("1100x750")
        if VIEW_INSIDE_WINDOW:
            self.root.state("zoomed")  # start maximised, so that the 3D view gets as much space as possible
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        bar = ttk.Frame(self.root, padding=(10, 10, 10, 4))
        bar.pack(fill="x")
        ttk.Label(bar, text="Plant:").pack(side="left")
        self.plant_box = ttk.Combobox(bar, state="readonly", width=6, values=[f"P{p:02d}" for p in self.shoots_by_plant])
        self.plant_box.pack(side="left", padx=(4, 16))
        self.plant_box.bind("<<ComboboxSelected>>", lambda _event: self._plant_changed())
        ttk.Label(bar, text="Shoot:").pack(side="left")
        self.shoot_box = ttk.Combobox(bar, state="readonly", width=24)
        self.shoot_box.pack(side="left", padx=(4, 16))
        self.shoot_box.bind("<<ComboboxSelected>>", lambda _event: self._shoot_changed())
        self.run_button = ttk.Button(bar, text="Run", command=self.run_selected)
        self.run_button.pack(side="left")
        self.run_all_button = ttk.Button(bar, text="Run all", command=self.run_all)
        self.run_all_button.pack(side="left", padx=6)
        self.stop_button = ttk.Button(bar, text="Stop", command=self.stop, state="disabled")
        self.stop_button.pack(side="left")
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=120)

        self.info = tk.StringVar()  # what is known about the selected shoot
        ttk.Label(self.root, textvariable=self.info, padding=(10, 0)).pack(fill="x")
        self.status = tk.StringVar(value="Choose a shoot and click Run, or click Run all to run every shoot of every plant.")
        ttk.Label(self.root, textvariable=self.status, padding=(10, 0, 10, 8)).pack(side="bottom", fill="x")

        # Left: table of all shoots (from the first Run all on). Right: 3D view above the text. The borders can be dragged.
        self.sides = ttk.PanedWindow(self.root, orient="horizontal")
        self.sides.pack(fill="both", expand=True, padx=10, pady=6)
        panes = ttk.PanedWindow(self.sides, orient="vertical")
        self.sides.add(panes, weight=1)
        if VIEW_INSIDE_WINDOW:
            self.view = tk.Canvas(panes, background="white", highlightthickness=0, height=600)  # the 3D view is drawn in here
            self.hint = self.view.create_text(12, 10, anchor="nw", fill="gray", text=VIEW_HINT)  # covered by the view
            panes.add(self.view, weight=2)
        self.output = ScrolledText(panes, font=("Consolas", 10), wrap="word", state="disabled", height=17)
        panes.add(self.output, weight=1)

        self.table_frame = ttk.Frame(self.sides)
        ttk.Style(self.root).configure("Treeview", rowheight=18)
        self.table = ttk.Treeview(self.table_frame, columns=list(TABLE_COLUMNS), show="headings", selectmode="browse")
        for column, (heading, width) in TABLE_COLUMNS.items():
            self.table.heading(column, text=heading)
            self.table.column(column, width=width, stretch=False, anchor="w" if column == "shoot" else "e")
        self.table.tag_configure("average", background="#e6e6e6")
        self.table.tag_configure("failed", foreground="#c00000")
        self.table.bind("<<TreeviewSelect>>", lambda _event: self._row_selected())
        scrollbar = ttk.Scrollbar(self.table_frame, command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.table.pack(side="left", fill="both", expand=True)

        self.plant_box.current(0)
        self._plant_changed()
        self._update_table()
        if self.table.get_children():
            self._show_table()
            when = time.strftime("%d.%m.%Y %H:%M", time.localtime(self.table_path.stat().st_mtime))
            self.status.set(f"The table shows the last Run all ({when}). Select a shoot in it to see its 3D view.")
        self._start_viewer()  # already now, so that it is ready when it is needed

    # ---- Selection ----
    def _plant_changed(self) -> None:
        self.shoots = list(self.shoots_by_plant.values())[self.plant_box.current()]
        self.shoot_box["values"] = [f"shoot_id {s.shoot_id}  ({s.name})" for s in self.shoots]
        self.shoot_box.current(0)
        self._shoot_changed()

    def _shoot_changed(self) -> None:
        shoot = self.shoots[self.shoot_box.current()]
        leaves = f"{shoot.n_leaves} labelled leaves" if shoot.n_leaves else "no labelled leaves"
        stem = "labelled stem" if shoot.has_stem else "no labelled stem"
        self.info.set(f"{shoot.n_points:,} points, {leaves}, {stem}")

    # ---- Table of all shoots ----
    def _show_table(self) -> None:
        if not self.table_frame.winfo_manager():
            self.sides.insert(0, self.table_frame)

    def _update_table(self) -> None:  # add the shoots that are new in all_shoots.csv
        if not self.table_path.is_file():
            return
        with self.table_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f, restval=""):
                if not {*TABLE_COLUMNS, "error"} <= row.keys():  # changed by another program, e.g. saved with semicolons
                    return
                name = row["shoot"]
                if self.table.exists(name):
                    continue
                if row["points"]:  # empty for the averages
                    row["points"] = f"{int(row['points']):,}"
                if row["error"]:
                    self.errors[name] = row["error"]
                    row["binary_stem_iou"] = "failed"
                values = [row[column] for column in TABLE_COLUMNS]
                self.table.insert("", "end", iid=name, values=values, tags="failed" if row["error"] else name)
                if not self.table.selection():
                    self.table.see(name)

    def _row_selected(self) -> None:  # show the saved results of the selected shoot
        name = "".join(self.table.selection())
        if name not in self.shoots_by_name:  # nothing selected, or the averages
            return
        shoot = self.shoots_by_name[name]
        self.plant_box.current(list(self.shoots_by_plant).index(shoot.plant_id))
        self._plant_changed()
        self.shoot_box.current(self.shoots.index(shoot))
        self._shoot_changed()

        self.follow_run = False
        self.status.set("")
        file = self.out_dir / name / VIEW_FILE
        if name in self.errors:
            self._set_text(f"{name} failed: {self.errors[name]}")
            self._open_view("")
        elif not file.is_file():
            self._set_text(f"No 3D view of {name} has been saved yet. Click Run to compute this shoot, or Run all for every shoot.")
            self._open_view("")
        else:
            with file.open("rb") as f:
                self._set_text(pickle.load(f))
            self._open_view(name)

    # ---- Running ----
    def run_selected(self) -> None:
        shoot = self.shoots[self.shoot_box.current()]
        self._start_run(shoot, shoot.name, "--plant", str(shoot.plant_id), "--shoot", str(shoot.shoot_id))
        self.table.selection_set()  # nothing selected: the right side shows this run now
        self._set_text("")
        self.follow_run = True

    def run_all(self) -> None:
        self._start_run(None, "all plants", "--all")
        self.table.delete(*self.table.get_children())
        self.errors.clear()
        self._show_table()
        self._set_text("Select a finished shoot in the table to see its 3D view and its IoU table.")
        self.follow_run = False

    def _start_run(self, shoot: Shoot | None, name: str, *options: str) -> None:
        self._open_view("")
        self.process = self._start_process(*self.script_args, "--bin", str(self.bin_path), "--no_viewer", *options)
        self.running = shoot
        self.run_name = name
        self.run_text = ""
        self.computing = True
        self.started = time.time()
        self.run_button.state(["disabled"])
        self.run_all_button.state(["disabled"])
        self.stop_button.state(["!disabled"])
        self.progress.pack(side="left", padx=12)
        self.progress.start()

    def stop(self) -> None:
        self.process.terminate()
        self.process = None  # what it still prints is not shown
        self._run_ended(f"The run of {self.run_name} was stopped.")

    def _run_ended(self, message: str) -> None:
        self.computing = False
        self.status.set(message)
        self.progress.stop()
        self.progress.pack_forget()
        self.run_button.state(["!disabled"])
        self.run_all_button.state(["!disabled"])
        self.stop_button.state(["disabled"])
        if self.running is None:
            self._update_table()  # after Stop or an error: what is in the file now

    # ---- 3D view ----
    def _start_viewer(self) -> None:
        if "--no_viewer" not in self.script_args:
            env = {PARENT_WINDOW_VARIABLE: str(self.view.winfo_id())} if VIEW_INSIDE_WINDOW else {}
            self.viewer = self._start_process("--viewer", **env)

    def _open_view(self, name: str) -> None:  # show the saved 3D view of this shoot; "" only closes the current view
        self.viewed = name
        if self.viewer is None or self.viewer.poll() is not None:  # not started yet, or ended after an error
            self._start_viewer()
        if self.viewer is None:  # --no_viewer
            return
        self.viewer.stdin.write(f"{self.out_dir / name / VIEW_FILE if name else ''}\n")
        self.viewer.stdin.flush()
        if VIEW_INSIDE_WINDOW:
            self.view.itemconfigure(self.hint, text=f"Loading the 3D view of {name} ..." if name else VIEW_HINT)

    # ---- Processes and their output ----
    def _start_process(self, *options: str, **env: str) -> subprocess.Popen:
        process = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), *options],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8", **env},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),  # Windows: no extra console window
        )
        threading.Thread(target=self._read_output, args=(process,), daemon=True).start()
        return process

    def _read_output(self, process: subprocess.Popen) -> None:  # runs in its own thread; must not touch the window
        for line in process.stdout:
            self.lines.put((process, line))
        process.wait()
        self.lines.put((process, None))

    def _poll(self) -> None:  # 10 times per second: show new output and update the status line
        self.root.after(100, self._poll)
        while not self.lines.empty():
            process, line = self.lines.get()
            if process is self.process:  # not an earlier run that was stopped
                self._run_output(line)
            elif process is self.viewer:
                self._viewer_output(line)
        if self.computing:
            note = "" if self.running else "  Finished shoots can already be selected in the table."
            self.status.set(f"Running {self.run_name} ... {time.time() - self.started:.0f} s{note}")

    def _run_output(self, line: str | None) -> None:
        if line is not None:
            self.run_text += line
            if self.follow_run:
                self._add_text(line)
            if self.running is None and RUN_ALL_TEXT in self.run_text:
                self._update_table()
        elif self.process.returncode != 0:
            self._run_ended(f"The run of {self.run_name} failed. The reason is at the end of the text.")
            self._set_text(self.run_text)
            self.output.see("end")
        elif self.running is None:
            self._run_ended(f"All plants are done. The table is saved in {self.table_path}. Select a shoot in it to see its 3D view.")
        else:
            self._run_ended(f"{self.run_name} is done.")
            self._set_text(self.run_text)
            table = self.output.search("Python prediction", "end", backwards=True)  # the last IoU table
            if table:
                self.output.yview(table)  # show it from its first line
            self.table.selection_set()
            self._open_view(self.run_name)

    def _viewer_output(self, line: str | None) -> None:
        if line is None:  # it has ended by itself, after an error
            self.viewer = None
            self.status.set("The 3D view could not be shown. The reason is at the end of the text.")
        elif VIEWER_OPEN_TEXT in line:
            if self.viewed:  # otherwise it has already been closed again
                self.status.set(f"{self.viewed}: left mouse button = turn, wheel = zoom, Shift + left button = move.")
                if VIEW_INSIDE_WINDOW:
                    self.view.itemconfigure(self.hint, text=VIEW_HINT)
        elif line.strip():  # an error message
            self._add_text(line)

    def _set_text(self, text: str) -> None:
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("end", text)
        self.output.configure(state="disabled")

    def _add_text(self, text: str) -> None:
        self.output.configure(state="normal")
        self.output.insert("end", text)
        self.output.configure(state="disabled")
        self.output.see("end")

    def close(self) -> None:
        for process in (self.process, self.viewer):
            if process is not None:
                process.terminate()
        self.root.destroy()

    def show(self) -> None:
        self._poll()
        self.root.mainloop()


# =============================================================================
# CLI
# =============================================================================


# Command-line options. Most mirror PipelineConfig fields; flags starting with --no_ turn a feature off.
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Combined plant classification (IoU vs CloudCompare .bin) "
            "followed by plant structure extraction. "
            "Without --plant and --shoot (or --all), a window opens to choose the shoot."
        )
    )
    p.add_argument("--bin", type=Path, default=DEFAULT_BIN)  # GT plants (.bin); their points are also the input geometry
    p.add_argument("--plant", type=int, default=None)  # plant_id of the shoot to run
    p.add_argument("--shoot", type=int, default=None)  # shoot_id of the shoot to run
    p.add_argument("--all", action="store_true")  # run every shoot, without 3D views
    p.add_argument("--single_plant", action="store_true")  # older .bin without ids: the whole file is one plant
    p.add_argument("--input", type=Path, default=None)  # only with --skeleton_only: run on a .las/.ply/.pcd file instead
    p.add_argument("--output_dir", type=Path, default=None)  # where to write results
    p.add_argument("--voxel_size", type=float, default=0.004)
    p.add_argument("--sor_neighbors", type=int, default=20)
    p.add_argument("--sor_std_ratio", type=float, default=2.0)
    p.add_argument("--ror_radius", type=float, default=0.012)
    p.add_argument("--ror_min_neighbors", type=int, default=8)
    p.add_argument("--graph_k", type=int, default=12)
    p.add_argument("--leaf_cluster_eps", type=float, default=0.028)
    p.add_argument("--leaf_cluster_min_points", type=int, default=25)
    p.add_argument("--dbscan_eps_nn_factor", type=float, default=2.5)
    p.add_argument("--dbscan_eps_voxel_factor", type=float, default=4.0)
    p.add_argument("--leaf_graph_k", type=int, default=18)
    p.add_argument("--leaf_graph_max_edge", type=float, default=0.075)
    p.add_argument("--leaf_planarity_min", type=float, default=0.18)
    p.add_argument("--leaf_split_min_cluster_size", type=int, default=None)  # None = keep the config default (3000)
    p.add_argument("--leaf_split_min_angle_deg", type=float, default=None)  # None = keep the config default (30)
    p.add_argument("--no_split_nearby_leaves", action="store_true")
    p.add_argument("--no_merge_leaf_pieces", action="store_true")  # leave the pieces of one leaf apart (to compare)
    p.add_argument("--stem_axis", choices=("path", "vertical"), default=None)  # None = config default (path); vertical = as before
    p.add_argument("--laplacian_iterations", type=int, default=35)
    p.add_argument("--feature_k", type=int, default=48)
    p.add_argument("--stem_score_threshold", type=float, default=None)  # None = keep the config default (0.5)
    p.add_argument("--min_leaf_component_size", type=int, default=50)
    p.add_argument("--no_region_growing", action="store_true")
    p.add_argument("--no_adaptive_dbscan", action="store_true")
    p.add_argument("--show_o3d_steps", action="store_true")  # open an Open3D window after each structure step
    p.add_argument("--skeleton_only", action="store_true")  # structure only, no classification / IoU
    p.add_argument("--classification_only", action="store_true")  # classification + IoU only, no structure
    p.add_argument("--no_viewer", action="store_true")  # no PyVista windows
    p.add_argument("--viewer", action="store_true")  # only used by the window: shows saved 3D views (see show_saved_views)
    p.add_argument("--min_match_iou", type=float, default=0.05)  # leaf pairs below this IoU count as unmatched
    args = p.parse_args()
    if (args.plant is None) != (args.shoot is None):
        p.error("--plant and --shoot must be given together")
    if args.single_plant and args.plant is not None:
        p.error("--single_plant cannot be combined with --plant and --shoot")
    if args.all and (args.plant is not None or args.single_plant or args.input is not None):
        p.error("--all cannot be combined with --plant, --shoot, --single_plant or --input")
    return args


# Entry point: parse arguments, build the config, run the chosen mode.
def main() -> None:
    args = parse_args()
    if args.viewer:
        show_saved_views()
        return

    # Copy the command-line values into the config.
    cfg_kwargs: dict[str, Any] = dict(
        sor_neighbors=args.sor_neighbors, sor_std_ratio=args.sor_std_ratio,
        ror_radius=args.ror_radius, ror_min_neighbors=args.ror_min_neighbors,
        voxel_size=args.voxel_size, graph_k=args.graph_k,
        leaf_cluster_eps=args.leaf_cluster_eps,
        leaf_cluster_min_points=args.leaf_cluster_min_points,
        dbscan_eps_voxel_factor=args.dbscan_eps_voxel_factor,
        dbscan_eps_nn_factor=args.dbscan_eps_nn_factor,
        leaf_graph_k=args.leaf_graph_k, leaf_graph_max_edge=args.leaf_graph_max_edge,
        leaf_planarity_min=args.leaf_planarity_min,
        split_nearby_leaves=not args.no_split_nearby_leaves,
        merge_leaf_pieces=not args.no_merge_leaf_pieces,
        laplacian_iterations=args.laplacian_iterations,
        feature_k=args.feature_k,
        min_leaf_component_size=args.min_leaf_component_size,
        use_region_growing=not args.no_region_growing,
        use_adaptive_dbscan=not args.no_adaptive_dbscan,
    )
    # Options whose default here is None keep the value in PipelineConfig unless they are given.
    for name in ("stem_score_threshold", "leaf_split_min_angle_deg", "leaf_split_min_cluster_size"):
        if getattr(args, name) is not None:
            cfg_kwargs[name] = getattr(args, name)
    if args.stem_axis is not None:
        cfg_kwargs["stem_axis_method"] = args.stem_axis
    cfg = PipelineConfig(**cfg_kwargs)
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir

    # Structure only, from a .las/.ply/.pcd file.
    if args.skeleton_only and args.input is not None:
        if not args.input.is_file():
            raise FileNotFoundError(f"Input not found: {args.input}")
        run_pipeline(args.input, cfg, show_o3d_steps=args.show_o3d_steps, show_pyvista=not args.no_viewer)
        return

    args.bin = resolve_bin_path(args.bin)
    if not args.bin.is_file():
        raise FileNotFoundError(f"Plant .bin not found: {args.bin}")
    out_dir = args.output_dir or (args.bin.parent / "iou_evaluation" / args.bin.stem)  # default: <bin folder>/iou_evaluation/<bin name>

    # Input = one shoot. If none is given, open the window to choose one.
    shoot = None
    if not args.single_plant:
        shoots = read_shoots(args.bin)
        if args.all:
            run_all_shoots(
                args.bin, shoots, cfg, out_dir, min_match_iou=args.min_match_iou,
                skeleton_only=args.skeleton_only, classification_only=args.classification_only,
            )
            return
        if args.plant is None:
            ShootPicker(args.bin, shoots, sys.argv[1:], out_dir).show()
            return
        shoot = find_shoot(shoots, args.plant, args.shoot)
        out_dir = out_dir / shoot.name  # every shoot gets its own results folder

    # Mode 1: structure only.
    if args.skeleton_only:
        viewer_options = dict(show_o3d_steps=args.show_o3d_steps, show_pyvista=not args.no_viewer)
        if shoot is not None:
            run_structure_only(shoot, cfg, out_dir, **viewer_options)
        else:
            xyz, _ = load_plant_from_bin(args.bin)
            run_structure_from_xyz(xyz, cfg, **viewer_options)
        return

    # Mode 2 (default): classification + IoU, then structure unless --classification_only.
    run_classification_and_structure(
        args.bin, cfg, out_dir, shoot=shoot,
        visualize=not args.no_viewer, min_match_iou=args.min_match_iou,
        show_o3d_steps=args.show_o3d_steps,
        run_structure=not args.classification_only,
    )


if __name__ == "__main__":
    main()
