#!/usr/bin/env python3
"""
Plant classification + plant structure pipeline (version of 2026-12-21).

Takes one .las point cloud that holds a whole row of plants, finds the single plants,
separates each into stem and individual leaves, and extracts its skeleton to measure
traits. No ids or labels are used for any of this. The ids in the file (plant_id,
shoot_id, leaf_id) are read only afterwards, to compute the IoU against the ground truth.

Input
-----
data/plant.las (or --las): x, y, z of all plants. Only x, y, z are used to run the method.

Finding the plants (no ids)
---------------------------
Ground plane through the lowest points; stem bases = density peaks of the lower 25 cm;
every point goes to the base it is connected to by the shortest path through the cloud.
The unit is the whole plant: the shoots of one plant start only a few cm apart and are not
separated. A very small plant next to a big one can be merged into it.

Changes against plant_structure.py
----------------------------------
- The stem axis is not assumed to be vertical; it is followed slice by slice (_track_stem_axis).
- Input is the .las file; the CloudCompare .bin reader and all .bin code are removed.
- Plants are found from the geometry; the ids are used only in the IoU.

Part A -- Classification + IoU
------------------------------
Preprocessing, stem / leaf segmentation and leaf clustering as before. The prediction is then
compared with the ground-truth plant that overlaps the found plant most: its stem (all shoots)
against the predicted stem, and its leaves (one class per shoot and leaf) by Hungarian matching.
Points of other plants in the found plant count as wrong, points of the plant that were not
found count as missed. The plant IoU (found points vs labelled points) is reported as well.

Part B -- Plant structure
-------------------------
Stem centerline, leaf junctions, midribs, skeleton graph and measurements, as before.

Outputs (<las folder>/iou_evaluation/<las name>_axis_fit/<plant>/, or <output_dir>/<plant>/)
--------------------------------------------------------------------------------------------
    iou_python_vs_gt.csv, skeleton_output/..., view.pkl
    plant_separation.npz and, after Run all, all_plants.csv next to the plant folders.

Modes
-----
    no options              window to choose a found plant and run it, or Run all
    --plant 3               runs the 3rd plant along the row
    --all                   runs every found plant and prints one table
    --classification_only   Part A only
    --skeleton_only         Part B only (no IoU, no ids read at all)

Example
-------
    python plant_structure_2026-12-21.py
    python plant_structure_2026-12-21.py --plant 3
    python plant_structure_2026-12-21.py --all
"""

from __future__ import annotations

# ---- Standard library ----
import argparse  # command-line arguments
import contextlib  # leaving out the printed details of each plant when all plants are run
import csv  # writing measurement / IoU tables
import ctypes.wintypes  # Windows functions, used to draw the 3D view inside the selection window
import io  # text buffer for those printed details
import math  # acos / degrees for leaf angles
import os  # environment variables
import pickle  # saving the data of a 3D view
import queue  # passing output lines to the plant selection window, and its requests to the 3D viewer
import subprocess  # one process per run in the plant selection window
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
from scipy.ndimage import gaussian_filter, maximum_filter  # density map of the plant bases
from scipy.sparse.csgraph import connected_components, dijkstra, shortest_path  # connected blobs + geodesic (graph) distances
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

# Default input: the whole row of plants. Its ids are read only for the IoU.
DEFAULT_LAS = _PROJECT_ROOT / "data" / "plant.las"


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
    stem_radial_max: float = 0.0345 # 3.45cm Nominal max stem radius. Points farther than this are unlikely stem.
    stem_radial_cap_factor: float = 1.5  # Adaptive stem radius may not exceed 1.5 x stem_radial_max (about 5.2 cm).
    stem_radial_floor_factor: float = 0.85  # Adaptive stem radius may not drop below 0.85 x stem_radial_max (about 2.9 cm).
    use_adaptive_stem_radius: bool = True # Estimate radius from this plant instead of always using 3.45 cm.
    adaptive_stem_radius_sigma: float = 1.0  # Adaptive radius = median + 1.0 x std of the distances of the innermost 30% of lower-plant points.
    # PCA eigenvalues : https://mathformachines.com/posts/eigenvalues-and-singular-values/ 
    stem_verticality_min: float = 0.55 # Surface should be more vertical than horizontal. Filters flat leaf blades.
    stem_linearity_min: float = 0.35 # Neighborhood should be at least somewhat line-like. Soft gate; seeds later use a stricter 0.60.
    stem_curvature_max: float = 0.25 # Stem neighborhoods should not be too “3D.” Higher curvature → junction or leaf.
    leaf_planarity_min: float = 0.18 # Enough planar structure to call a point leaf-like.
    root_xy_cell: float = 0.01 # XY bin size. Count points per 1 cm × 1 cm cell.
    root_density_z_frac: float = 0.55 # Only use the bottom 55% of the height range.
    # Finding the plants in the whole cloud (no ids), see _separate_plants.
    sep_voxel: float = 0.01  # Voxel size (1 cm) of the cloud used to find the plants.
    sep_ground_cell: float = 0.2  # Cell size for the lowest points that define the ground plane.
    sep_band: float = 0.25  # Stem bases are searched in the lowest 25 cm above the ground.
    sep_cell: float = 0.02  # Cell size of the density map of that band.
    sep_min_distance: float = 0.15  # Two stem bases are at least 15 cm apart.
    sep_min_peak: float = 0.15  # A base needs at least 15% of the density of the densest base.
    sep_seed_radius: float = 0.03  # Points within 3 cm of a base (in x, y) are its seeds ...
    sep_seed_height: float = 0.4  # ... up to 40 cm above the lowest of them.
    sep_graph_k: int = 10  # Neighbours per point in the graph that connects the points to the bases.
    sep_max_edge: float = 0.05  # Longer edges (5 cm) are removed from that graph.
    sep_min_size: float = 0.08  # Plants with fewer points than 8% of the largest are merged into their neighbour.
    # Stem axis tracking: starting at the base, the axis is followed upward slice by slice.
    stem_track_step: float = 0.02  # Height of one slice (2 cm).
    stem_track_search: float = 0.03  # In each slice, only points within 3 cm of the predicted axis position are used.
    stem_track_max_tilt_deg: float = 45.0  # The axis may move sideways by at most tan(45 deg) x slice height per slice.
    stem_track_min_points: int = 10  # A slice with fewer points nearby keeps the predicted position.

    # Stem score = weighted sum of four cues, each scaled to 0..1. Weights are divided by their sum, so they need not add up to 1.
    stem_score_weight_radial: float = 0.40  # Weight of 'close to the stem axis' (most important cue).
    stem_score_weight_linearity: float = 0.30  # Weight of 'neighbourhood is line-like' (stems are long thin cylinders).
    stem_score_weight_curvature: float = 0.20  # Weight of 'low curvature' (smooth surface, not a junction).
    stem_score_weight_verticality: float = 0.10  # Weight of 'normal is horizontal', i.e. the surface itself is vertical.
    stem_score_threshold: float = 0.58  # Points with stem score >= 0.58 are the initial stem candidates.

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

    # Step 5: splitting leaf points into individual leaves (DBSCAN + optional angular split).
    leaf_cluster_eps: float = 0.028  # DBSCAN radius (2.8 cm) when adaptive DBSCAN is off. In adaptive mode eps is at least half of this.
    leaf_cluster_min_points: int = 25  # DBSCAN min_samples (non-adaptive) and the minimum size for a cluster to be kept.
    leaf_max_clusters: int = 50  # Keep at most the 50 largest clusters (the palette has 50 colours).
    use_adaptive_dbscan: bool = True  # Derive eps / min_samples from this cloud's point spacing instead of the fixed values.
    dbscan_eps_nn_factor: float = 2.5  # Adaptive eps candidate = 2.5 x median nearest-neighbour distance.
    dbscan_eps_voxel_factor: float = 4.0  # Adaptive eps candidate = 4 x voxel_size (16 mm). The largest candidate is used.
    split_nearby_leaves: bool = True  # Split clusters that contain several touching leaves, using their direction around the stem.
    leaf_split_min_cluster_size: int = 3000  # Only clusters with >= 3000 points are considered for splitting.
    leaf_split_min_angle_deg: float = 40.0  # Only split if the cluster spans >= 40 deg around the stem.
    leaf_split_max_k: int = 3  # Try splitting into at most 3 parts (KMeans with k = 2..3).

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
    verticality_deg: np.ndarray | None = None  # angle between the normal and the stem direction (deg)
    stem_axis: np.ndarray | None = None  # fitted stem axis, (M, 3) from bottom to top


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


# Load a .las/.laz/.ply/.pcd file -> (xyz, rgb). Points are shifted so that their mean is at the origin.
def load_point_cloud(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    path = Path(path)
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

STEM_DIRECTION = np.array([0.0, 0.0, 1.0], dtype=np.float64)  # +Z; used only where no fitted axis is available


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


# Follow the stem axis upward, slice by slice. Start: the densest cell at the base (_stem_xy_from_density).
# In each slice of stem_track_step, the points within stem_track_search of the predicted position are taken, and the
# new axis point is the mean of the densest root_xy_cell cell among them. The prediction continues the last direction.
# Returns the axis as (M, 3) points from bottom to top (x, y smoothed).
def _track_stem_axis(xyz: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    start = _stem_xy_from_density(xyz, cfg)
    z0, z1 = float(xyz[:, 2].min()), float(xyz[:, 2].max())
    step = cfg.stem_track_step
    max_shift = step * math.tan(math.radians(cfg.stem_track_max_tilt_deg))
    edges = np.arange(z0, z1 + step, step)
    centers: list[np.ndarray] = []
    xy, velocity = start.copy(), np.zeros(2)
    for lo, hi in zip(edges[:-1], edges[1:]):
        predicted = xy + velocity
        band = xyz[(xyz[:, 2] >= lo) & (xyz[:, 2] < hi)]
        near = band[np.linalg.norm(band[:, :2] - predicted, axis=1) <= cfg.stem_track_search]
        if len(near) >= cfg.stem_track_min_points:
            keys = np.floor(near[:, :2] / cfg.root_xy_cell).astype(np.int64)
            _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
            found = near[inv.ravel() == int(np.argmax(counts)), :2].mean(axis=0)
            shift = found - xy
            norm = float(np.linalg.norm(shift))
            if norm > max_shift:  # too sharp a bend: probably a leaf, move only part of the way
                shift *= max_shift / norm
            new_xy = xy + shift
            velocity = 0.5 * velocity + 0.5 * (new_xy - xy)  # damped, so one bad slice does not steer the rest
            xy = new_xy
        else:
            xy = predicted
        centers.append(np.array([xy[0], xy[1], 0.5 * (lo + hi)]))
    axis = np.asarray(centers) if centers else np.array([[*start, z0], [*start, z1]])
    if len(axis) == 1:
        axis = np.vstack([axis, axis + [0.0, 0.0, step]])
    w = min(5, len(axis) if len(axis) % 2 else len(axis) - 1)
    if w >= 3:
        for d in (0, 1):
            axis[:, d] = savgol_filter(axis[:, d], w, 1)
    return axis


# Axis (x, y) and unit direction at the height of each point (linear between the axis points, constant beyond the ends).
def _axis_at(axis: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xy = np.column_stack([np.interp(z, axis[:, 2], axis[:, d]) for d in (0, 1)])
    tangents = np.gradient(axis, axis=0) if len(axis) > 1 else np.array([[0.0, 0.0, 1.0]])
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
    direction = np.column_stack([np.interp(z, axis[:, 2], tangents[:, d]) for d in range(3)])
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
    return xy, direction


# Distance of each point to the stem axis, measured horizontally at the point's own height.
def _radial_to_axis(xyz: np.ndarray, axis: np.ndarray) -> np.ndarray:
    xy, _ = _axis_at(axis, xyz[:, 2])
    return np.linalg.norm(xyz[:, :2] - xy, axis=1)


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
        w_r, w_l, w_c, w_v = 0.4, 0.3, 0.2, 0.1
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
    stem_axis = _track_stem_axis(prep.xyz_clean, cfg)  # stem axis followed from the base upward
    stem_xy = stem_axis[0, :2]  # base of the axis
    axis_xy, axis_dir = _axis_at(stem_axis, xyz[:, 2])
    radial = np.linalg.norm(xyz[:, :2] - axis_xy, axis=1)  # distance of every point to the axis at its own height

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
        scattering=pca.scattering, stem_xy=stem_xy, stem_axis=stem_axis,
        stem_score=stem_score_out, radial=radial,
        verticality_deg=verticality_deg,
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


# Biggest gap (deg) between neighbouring angles.
# NOTE: despite its name this returns the LARGEST gap, not the smallest separation.
def _min_pairwise_angle_sep_deg(angles: np.ndarray) -> float:
    if len(angles) < 2:
        return 360.0
    sorted_a = np.sort(angles)
    gaps = np.diff(np.concatenate([sorted_a, sorted_a[:1] + 2.0 * np.pi]))
    return float(np.degrees(gaps.max()))


# Split a big cluster that may hold several touching leaves.
# Each point's direction around the stem (angle in XY) is clustered with KMeans for k = 2..leaf_split_max_k;
# the first k whose parts are all big enough and point in different directions is accepted.
def _split_cluster_by_stem_angle(
    cluster: np.ndarray, stem_axis: np.ndarray, cfg: PipelineConfig,
) -> list[np.ndarray]:
    min_pts = cfg.leaf_cluster_min_points
    if len(cluster) < max(cfg.leaf_split_min_cluster_size, min_pts * 2):
        return [cluster]
    offset = cluster[:, :2] - _axis_at(stem_axis, cluster[:, 2])[0]  # from the axis at each point's height
    angles = np.arctan2(offset[:, 1], offset[:, 0])  # direction of each point around the stem axis
    if _angular_span_deg(angles) < cfg.leaf_split_min_angle_deg:
        return [cluster]
    feat = np.column_stack([np.cos(angles), np.sin(angles)])  # angle as (cos, sin) so that 359 deg and 1 deg are close
    best: list[np.ndarray] = [cluster]
    max_k = min(cfg.leaf_split_max_k, len(cluster) // min_pts)
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        sub_labels = km.fit_predict(feat)
        parts = [cluster[sub_labels == i] for i in range(k)]
        if not all(len(p) >= min_pts for p in parts):
            continue
        cent_angles = np.array([
            np.arctan2(*(p[:, :2] - _axis_at(stem_axis, p[:, 2])[0]).mean(axis=0)[::-1])
            for p in parts
        ])
        if _min_pairwise_angle_sep_deg(cent_angles) >= cfg.leaf_split_min_angle_deg * 0.6:
            best = parts
            break
    return best


# Apply the angular split to every cluster (a second time for big parts),
# drop tiny pieces and keep the leaf_max_clusters largest.
def _split_nearby_leaf_clusters(
    clusters: list[np.ndarray], stem_axis: np.ndarray, cfg: PipelineConfig,
) -> list[np.ndarray]:
    if not cfg.split_nearby_leaves:
        return clusters
    split: list[np.ndarray] = []
    for block in clusters:
        parts = _split_cluster_by_stem_angle(block, stem_axis, cfg)
        for part in parts:
            if len(part) >= cfg.leaf_split_min_cluster_size:
                sub = _split_cluster_by_stem_angle(part, stem_axis, cfg)
                split.extend(sub if len(sub) > 1 else [part])
            else:
                split.append(part)
    split = [c for c in split if len(c) >= cfg.leaf_cluster_min_points]
    split.sort(key=len, reverse=True)
    return split[: cfg.leaf_max_clusters]


# Step 5 main function: DBSCAN on leaf points -> one cluster per leaf (then optional angular split).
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
    clusters = clusters[: cfg.leaf_max_clusters]
    clusters = _split_nearby_leaf_clusters(clusters, seg.stem_axis, cfg)
    return LeafClusterResult(clusters=clusters, labels=labels)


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


# Symmetric k-NN graph of one leaf as a sparse matrix (edges longer than max_edge removed).
def _leaf_knn_graph(points: np.ndarray, k: int, max_edge: float) -> tuple[csr_matrix, np.ndarray]:
    k = min(k + 1, len(points))
    adj = kneighbors_graph(points, n_neighbors=k, mode="distance", include_self=False)
    adj = adj.maximum(adj.T)
    cx = adj.tocoo()
    mask = cx.data <= max_edge
    rows, cols, data = cx.row[mask], cx.col[mask], cx.data[mask]
    return csr_matrix((data, (rows, cols)), shape=adj.shape), points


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


VIEWER_OPEN_TEXT = "The 3D view is open."  # printed when a 3D view opens; the plant selection window waits for it
PARENT_WINDOW_VARIABLE = "PLANT_VIEW_WINDOW"  # environment variable with the id of the window that the 3D view is drawn in
VIEW_FILE = "view.pkl"  # saved 3D view in the results folder of a plant (pickle: only open files from people you trust)
VIEW_REQUESTS: queue.Queue[str] = queue.Queue()  # files to show next; only used by show_saved_views


# Id of the window to draw the 3D view in (set by the plant selection window), or 0 if the view opens in its own window.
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


# Show a finished scene, either in its own window or inside the plant selection window. plant: points of the plant.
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


# Save a 3D view, so that the plant selection window can show it later without computing the plant again.
# show: one of the viewer functions with all its arguments (a partial). text: what the window prints below the view.
def save_view(output_dir: Path, text: str, show: partial) -> None:
    (output_dir / VIEW_FILE).write_bytes(pickle.dumps(text) + pickle.dumps(show))


# Show saved 3D views, one at a time. This runs in its own process, which the plant selection window starts with --viewer.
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
    print(f"    Clusters: {len(leaf_clusters.clusters)}")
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
# Input: one .las with many plants, separated into single plants without any ids
# =============================================================================

GROUND_TRUTH_FIELDS = ("plant_id", "shoot_id", "leaf_id")  # read only by the IoU evaluation, never to run the method
SEPARATION_FILE = "plant_separation.npz"  # found plants, saved in the results folder so that later runs can reuse them


# The whole scanned row of plants. Only x, y and z are read to find and process the plants.
class PlantCloud:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        las = laspy.read(str(self.path))
        self.xyz = np.column_stack((np.asarray(las.x), np.asarray(las.y), np.asarray(las.z))).astype(np.float64)

    # Ground-truth ids of every point, only for the IoU. The file is read again here, so that the method never sees them.
    def ground_truth(self) -> dict[str, np.ndarray]:
        las = laspy.read(str(self.path))
        missing = [name for name in GROUND_TRUTH_FIELDS if name not in set(las.point_format.dimension_names)]
        if missing:
            raise ValueError(f"{self.path.name} has no {', '.join(missing)}, so no IoU can be computed")
        return {name: np.asarray(las[name]).astype(np.int32) for name in GROUND_TRUTH_FIELDS}


# One plant found in the cloud. Its shoots are not separated: their stem bases are only a few cm apart.
@dataclass
class Plant:
    number: int  # 1, 2, ... along the row
    index: np.ndarray  # positions of its points in the cloud (sorted)
    base_xy: np.ndarray  # where its stem base was found
    source: PlantCloud

    @property
    def name(self) -> str:
        return f"plant_{self.number:02d}"

    @property
    def n_points(self) -> int:
        return len(self.index)

    def load(self) -> np.ndarray:
        return self.source.xyz[self.index]


# Split the cloud into plants, using only the geometry:
# 1. Voxel grid of sep_voxel. Ground = plane through the lowest points (lower envelope of sep_ground_cell cells).
# 2. Stem bases = peaks of the point density (in sep_cell cells) of everything up to sep_band above the ground,
#    at least sep_min_distance apart and at least sep_min_peak x the highest peak.
# 3. Seeds = points within sep_seed_radius of a base, up to sep_seed_height above the lowest of them.
# 4. Every voxel goes to the seed it can reach by the shortest path through a k-NN graph (edges <= sep_max_edge),
#    so overlapping leaves of neighbours are given to the plant they are attached to.
# 5. Plants smaller than sep_min_size x the largest are merged into their nearest neighbour (leaf clumps, not plants).
# Returns the plant number (0, 1, ...) of every point and the base (x, y) of every plant.
def _separate_plants(xyz: np.ndarray, cfg: PipelineConfig) -> tuple[np.ndarray, np.ndarray]:
    origin = xyz.min(axis=0)
    pts = xyz - origin
    keys = np.floor(pts / cfg.sep_voxel).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    vox = pts[first]

    cells = np.floor(vox[:, :2] / cfg.sep_ground_cell).astype(np.int64)
    _, cell_of = np.unique(cells, axis=0, return_inverse=True)
    cell_of = cell_of.ravel()
    n_cells = cell_of.max() + 1
    z_low = np.full(n_cells, np.inf)
    np.minimum.at(z_low, cell_of, vox[:, 2])
    cell_xy = np.zeros((n_cells, 2))
    np.add.at(cell_xy, cell_of, vox[:, :2])
    cell_xy /= np.bincount(cell_of)[:, None]
    design = np.column_stack([np.ones(n_cells), cell_xy])
    use = np.ones(n_cells, dtype=bool)
    for _ in range(4):  # refit on the lower half each time, so that leaves above the ground do not lift the plane
        coef, *_ = np.linalg.lstsq(design[use], z_low[use], rcond=None)
        residual = z_low - design @ coef
        use = residual <= np.median(residual[use])
    height = vox[:, 2] - np.column_stack([np.ones(len(vox)), vox[:, :2]]) @ coef
    height -= np.percentile(height, 0.5)

    low = vox[height < cfg.sep_band]
    ij = np.floor(low[:, :2] / cfg.sep_cell).astype(int)
    grid = np.zeros(ij.max(axis=0) + 3)
    np.add.at(grid, (ij[:, 0], ij[:, 1]), 1)
    grid = gaussian_filter(grid, 1.5)
    radius = int(round(cfg.sep_min_distance / cfg.sep_cell))
    peaks = (grid == maximum_filter(grid, size=2 * radius + 1)) & (grid > cfg.sep_min_peak * grid.max())
    bases = (np.argwhere(peaks) + 0.5) * cfg.sep_cell
    if len(bases) == 0:
        raise RuntimeError("No stem bases found in the cloud.")

    seeds: list[np.ndarray] = []
    seed_plant: list[np.ndarray] = []
    for number, base in enumerate(bases):
        column = np.flatnonzero(np.linalg.norm(vox[:, :2] - base, axis=1) < cfg.sep_seed_radius)
        if len(column) == 0:
            continue
        column = column[height[column] < height[column].min() + cfg.sep_seed_height]
        seeds.append(column)
        seed_plant.append(np.full(len(column), number))
    seed_idx, seed_num = np.concatenate(seeds), np.concatenate(seed_plant)

    graph = kneighbors_graph(vox, n_neighbors=min(cfg.sep_graph_k, len(vox) - 1), mode="distance")
    graph = graph.maximum(graph.T).tocsr()
    graph.data[graph.data > cfg.sep_max_edge] = 0
    graph.eliminate_zeros()
    _, _, source = dijkstra(graph, directed=False, indices=seed_idx, min_only=True, return_predecessors=True)
    plant_of_seed = np.full(len(vox), -1)
    plant_of_seed[seed_idx] = seed_num
    label = np.where(source >= 0, plant_of_seed[np.maximum(source, 0)], -1)
    if np.any(label < 0):  # not connected to any base: nearest assigned voxel
        known = label >= 0
        _, nearest = cKDTree(vox[known]).query(vox[~known])
        label[~known] = label[known][nearest]

    sizes = np.bincount(label[inverse], minlength=len(bases))
    small = sizes < cfg.sep_min_size * sizes.max()
    if np.any(small):
        keep = ~small[label]
        _, nearest = cKDTree(vox[keep]).query(vox[~keep])
        label[~keep] = label[keep][nearest]
    kept = np.flatnonzero(~small)
    renumber = np.full(len(bases), -1)
    renumber[kept] = np.arange(len(kept))
    return renumber[label[inverse]].astype(np.int32), bases[kept] + origin[:2]


# The plants of the cloud, numbered along the row. They are saved in cache_dir and reused while the file and settings stay the same.
def separate_plants(cloud: PlantCloud, cfg: PipelineConfig, cache_dir: Path | None = None) -> list[Plant]:
    settings = tuple(getattr(cfg, name) for name in sorted(vars(cfg)) if name.startswith("sep_"))
    stat = cloud.path.stat()
    key = repr((str(cloud.path.resolve()), stat.st_size, stat.st_mtime_ns, settings))
    cache = cache_dir / SEPARATION_FILE if cache_dir is not None else None
    labels = None
    if cache is not None and cache.is_file():
        with np.load(cache) as saved:
            if str(saved["key"]) == key:
                labels, bases = saved["labels"], saved["bases"]
    if labels is None:
        print(f"Finding the plants in {cloud.path.name} ({len(cloud.xyz):,} points) ...")
        labels, bases = _separate_plants(cloud.xyz, cfg)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, key=key, labels=labels, bases=bases)

    # Number the plants along the row (main direction of the bases).
    direction = np.linalg.svd(bases - bases.mean(axis=0))[2][0] if len(bases) > 1 else np.array([0.0, 1.0])
    direction *= np.sign(direction[np.argmax(np.abs(direction))])
    order = np.argsort((bases - bases.mean(axis=0)) @ direction)
    points = np.argsort(labels, kind="stable")
    groups = np.split(points, np.cumsum(np.bincount(labels, minlength=len(bases)))[:-1])
    return [Plant(number, groups[i], bases[i], cloud) for number, i in enumerate(order, start=1)]


# The plant given by --plant.
def find_plant(plants: list[Plant], number: int) -> Plant:
    for plant in plants:
        if plant.number == number:
            return plant
    raise ValueError(f"No plant {number}. The cloud has plants 1 to {len(plants)}.")


# What the IoU of one found plant is computed on: its own points together with the points of the ground-truth
# plant it overlaps most. Points of other plants count as wrong, points of the plant that were not found as missed.
@dataclass
class Evaluation:
    index: np.ndarray  # positions in the cloud of all scored points (sorted)
    plant_rows: np.ndarray  # where the found plant's points are in index
    labels: np.ndarray  # ground-truth class of each scored point: 0 = stem, 1..n = leaf, -1 = another plant
    gt_plant: int  # plant_id of the ground-truth plant
    leaf_names: dict[int, str]  # ground-truth class -> "shoot s, leaf l"
    plant_iou: float  # found plant vs ground-truth plant, as point sets


def evaluation_for(plant: Plant, truth: dict[str, np.ndarray]) -> Evaluation:
    plant_ids = truth["plant_id"]
    ids, counts = np.unique(plant_ids[plant.index], return_counts=True)
    gt_plant = int(ids[np.argmax(counts)])
    gt_index = np.flatnonzero(plant_ids == gt_plant)
    index = np.union1d(plant.index, gt_index)
    own = plant_ids[index] == gt_plant
    shoot, leaf = truth["shoot_id"][index], truth["leaf_id"][index]
    labels = np.full(len(index), -1, dtype=np.int32)
    labels[own & (leaf == 0)] = 0
    leaf_names: dict[int, str] = {}
    is_leaf = own & (leaf > 0)
    for number, (s, l) in enumerate(sorted(set(zip(shoot[is_leaf].tolist(), leaf[is_leaf].tolist()))), start=1):
        labels[is_leaf & (shoot == s) & (leaf == l)] = number
        leaf_names[number] = f"shoot {s}, leaf {l}"
    overlap = np.intersect1d(plant.index, gt_index, assume_unique=True).size
    return Evaluation(index, np.searchsorted(index, plant.index), labels, gt_plant, leaf_names, overlap / len(index))


# Text below the IoU table: which ground-truth plant this is and what the leaf numbers stand for.
def _evaluation_legend(ev: Evaluation) -> str:
    leaves = "; ".join(f"{number} = {name}" for number, name in ev.leaf_names.items()) or "none"
    return (f"Ground-truth plant {ev.gt_plant}, plant IoU {ev.plant_iou:.4f} (found points vs labelled points)\n"
            f"GT leaves: {leaves}")


# =============================================================================
# IoU evaluation against the ground-truth ids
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
def _points_for_view(
    xyz: np.ndarray, pred: np.ndarray, gt: np.ndarray, center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _subsample((xyz - center).astype(np.float32), pred, gt)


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
    origin = np.zeros(3)  # the points are already centred (_points_for_view)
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
    plotter.add_text("Ground truth", font_size=13, color="black")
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
    match_rows: list[MatchRow], table_text: str, title: str = "Ground truth | Python prediction",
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
    plotter.add_text("Ground truth", font_size=14, color="black")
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


# Part A: classify one found plant without ids, then compute the IoU against the ground truth (ids are read only here).
def run_iou_evaluation(
    plant: Plant, cfg: PipelineConfig, output_dir: Path, *,
    truth: dict[str, np.ndarray] | None = None, visualize: bool = True, min_match_iou: float = 0.05,
):
    print(f"[1] {plant.name} of {plant.source.path.name}: {plant.n_points:,} points (found without ids)")
    xyz = plant.load()

    print("[2] Geometric classification (stem + leaf clusters) -- no ids used")
    xyz_work, pred_work = classify_plant_for_iou(xyz, cfg)
    pred_plant = propagate_labels(xyz_work, pred_work, xyz)
    print(f"    Work points: {len(xyz_work):,} | Pred classes: {sorted(int(i) for i in np.unique(pred_plant))}")

    print("[3] Ground truth (the ids are read only now, for the IoU)")
    ev = evaluation_for(plant, truth if truth is not None else plant.source.ground_truth())
    pred = np.full(len(ev.index), -1, dtype=np.int32)  # -1 = point of the ground-truth plant that was not found
    pred[ev.plant_rows] = pred_plant
    gt = ev.labels
    print(f"    {_evaluation_legend(ev)}")
    print(f"    Points of plant {ev.gt_plant} not found: {np.count_nonzero((pred < 0) & (gt >= 0)):,} | "
          f"points of other plants included: {np.count_nonzero(gt[ev.plant_rows] < 0):,}")
    if not np.any(gt == 0):
        print("    Note: this plant has no labelled stem. The stem IoU is n/a and not part of the mean.")
    if not np.any(gt > 0):
        print("    Note: this plant has no labelled leaves. The leaf IoU is n/a and not part of the mean.")

    print("[4] IoU: Python prediction  vs  ground truth")
    rows, binary, mean_iou = compute_matched_mapping(pred, gt, min_match_iou=min_match_iou)
    table = print_mapping_table(rows, binary, mean_iou, title="Python prediction  vs  ground truth")
    table += "\n" + _evaluation_legend(ev)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_iou_report(output_dir / "iou_python_vs_gt.csv", rows, binary, mean_iou)
    print(f"[5] Wrote IoU CSV -> {output_dir / 'iou_python_vs_gt.csv'}")

    xyz_eval = plant.source.xyz[ev.index]
    if visualize:
        visualize_gt_vs_prediction(*_points_for_view(xyz_eval, pred, gt, xyz.mean(axis=0)), rows, table)
    return xyz_eval, pred, gt, rows, table, binary, mean_iou, ev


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
        leaf_clusters=LeafClusterResult(clusters=new_clusters, labels=result.leaf_clusters.labels),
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
    plant: Plant, cfg: PipelineConfig, output_dir: Path, *,
    truth: dict[str, np.ndarray] | None = None, visualize: bool = True, min_match_iou: float = 0.05,
    show_o3d_steps: bool = False, run_structure: bool = True,
) -> tuple[PipelineResult | None, dict[str, float], float, Evaluation]:
    print("=" * 72)
    print("PART A -- Plant classification + IoU vs ground truth")
    print("=" * 72)
    xyz_eval, pred, gt, rows, table, binary, mean_iou, ev = run_iou_evaluation(
        plant, cfg, output_dir, truth=truth, visualize=False, min_match_iou=min_match_iou,
    )
    xyz = plant.load()
    view_points = _points_for_view(xyz_eval, pred, gt, xyz.mean(axis=0))

    if not run_structure:
        show = partial(visualize_gt_vs_prediction, *view_points, rows, table,
                       title=f"{plant.name}: ground truth | classification")
        save_view(output_dir, table, show)
        if visualize:
            show()
        return None, binary, mean_iou, ev

    print()
    print("=" * 72)
    print("PART B -- Plant structure")
    print("=" * 72)
    structure_dir = output_dir / "skeleton_output"
    cfg.output_dir = structure_dir
    result = run_structure_from_xyz(xyz, cfg, show_o3d_steps=show_o3d_steps, show_pyvista=False)

    print("[Structure <-> Classification] Matching leaf numbering ...")
    result, gt_leaf_ids = _match_structure_leaves_to_classification(result, rows, cfg=cfg)
    save_outputs(result, structure_dir, gt_leaf_ids)

    leaf_areas_cm2 = {
        int(gid): a * 1e4 for gid, a in zip(gt_leaf_ids, result.measurements.leaf_areas_m2) if gid > 0
    }
    print()
    table = print_mapping_table(
        rows, binary, mean_iou, title="Python prediction  vs  ground truth  (with leaf area)",
        leaf_areas_cm2=leaf_areas_cm2,
    ) + "\n" + _evaluation_legend(ev)
    write_iou_report(output_dir / "iou_python_vs_gt.csv", rows, binary, mean_iou, leaf_areas_cm2)
    print(f"    Updated IoU CSV with leaf areas -> {output_dir / 'iou_python_vs_gt.csv'}")

    show = partial(
        visualize_combined_viewer, *view_points, rows, table, *_structure_for_view(result),
        leaf_display_ids=gt_leaf_ids, title=f"{plant.name}: ground truth | classification | structure",
    )
    save_view(output_dir, table, show)
    if visualize:
        print("[Combined viewer] GT | classification | structure")
        show()
    return result, binary, mean_iou, ev


# Part B for one plant without Part A (--skeleton_only).
def run_structure_only(plant: Plant, cfg: PipelineConfig, output_dir: Path, **viewer_options: bool) -> PipelineResult:
    cfg.output_dir = output_dir / "skeleton_output"
    result = run_structure_from_xyz(plant.load(), cfg, **viewer_options)
    text = (cfg.output_dir / "leaf_measurements.csv").read_text()
    save_view(output_dir, text, partial(pyvista_viewer, *_structure_for_view(result)))
    return result


ALL_PLANTS_FILE = "all_plants.csv"  # table with the results of all plants, next to their results folders
RUN_ALL_TEXT = "Running all"  # printed when this file has been created; the selection window waits for it


# Run every found plant, one after the other and without 3D views. Each plant's results go to its own folder.
# Prints one line per plant and the averages, and saves them as all_plants.csv. A failing plant does not stop the rest.
def run_all_plants(
    cloud: PlantCloud, plants: list[Plant], cfg: PipelineConfig, output_dir: Path, *,
    min_match_iou: float = 0.05, skeleton_only: bool = False, classification_only: bool = False,
) -> None:
    table_path = output_dir / ALL_PLANTS_FILE
    table_line = "{:>7}  {:<10} {:>10} {:>9} {:>10} {:>10} {:>10} {:>10} {:>10} {:>13} {:>11} {:>9} {:>14}".format
    scores: list[tuple[float, float, float, float]] = []  # plant, stem, leaf and mean IoU
    failed: list[str] = []
    matched: set[int] = set()
    truth = None
    if not skeleton_only:
        print("Reading the ground-truth ids (only for the IoU) ...")
        truth = cloud.ground_truth()

    output_dir.mkdir(parents=True, exist_ok=True)
    with table_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)

        def _add_row(text: str, *cells: Any) -> None:  # save, then print: the window reads the file when a line arrives
            w.writerow(cells)
            f.flush()
            print(text)

        _add_row(
            f"{RUN_ALL_TEXT} {len(plants)} plants of {cloud.path}\n",
            "plant", "points", "gt_plant", "plant_iou", "binary_stem_iou", "binary_leaf_iou", "mean_iou",
            "gt_leaves", "found_leaves", "plant_height_cm", "stem_length_cm", "total_leaf_area_cm2", "error",
        )
        print(table_line("", "Plant", "Points", "GT plant", "Plant IoU", "Stem IoU", "Leaf IoU", "Mean IoU",
                         "GT leaves", "Found leaves", "Height cm", "Stem cm", "Leaf area cm2"))
        for number, plant in enumerate(plants, start=1):
            count = f"{number}/{len(plants)}"
            gt_plant, gt_leaves = "n/a", "n/a"
            ious = ["n/a"] * 4
            traits = ["n/a"] * 4
            try:
                with contextlib.redirect_stdout(io.StringIO()):  # leave out the long text of a single run
                    if skeleton_only:
                        result = run_structure_only(plant, cfg, output_dir / plant.name, show_pyvista=False)
                    else:
                        result, binary, mean_iou, ev = run_classification_and_structure(
                            plant, cfg, output_dir / plant.name, truth=truth, visualize=False,
                            min_match_iou=min_match_iou, run_structure=not classification_only,
                        )
                        scores.append((ev.plant_iou, binary["stem_iou"], binary["leaf_iou"], mean_iou))
                        ious = [_format_iou(iou) for iou in scores[-1]]
                        gt_plant, gt_leaves = ev.gt_plant, len(ev.leaf_names)
                        matched.add(ev.gt_plant)
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}".splitlines()[0]
                failed.append(plant.name)
                _add_row(f"{count:>7}  {plant.name:<10} failed: {reason}", plant.name, plant.n_points, *[""] * 10, reason)
                continue
            if result is not None:
                m = result.measurements
                traits = [m.n_leaves, f"{m.plant_height_m*100:.2f}", f"{m.stem_length_m*100:.2f}",
                          f"{sum(m.leaf_areas_m2)*1e4:.2f}"]
            _add_row(
                table_line(count, plant.name, f"{plant.n_points:,}", gt_plant, *ious, gt_leaves, *traits),
                plant.name, plant.n_points, gt_plant, *ious, gt_leaves, *traits, "",
            )

        if scores:
            averages = []
            for column in zip(*scores):  # a missing stem or missing leaves (n/a) do not count
                known = [iou for iou in column if not math.isnan(iou)]
                averages.append(_format_iou(float(np.mean(known)) if known else float("nan")))
            _add_row(
                "\n" + table_line("", "Average", "", "", *averages, *[""] * 5).rstrip(),
                "average", "", "", *averages, *[""] * 6,
            )

    print()
    if truth is not None:
        missed = sorted(set(np.unique(truth["plant_id"]).tolist()) - matched)
        if missed:
            print(f"Ground-truth plants that no found plant matches (merged into a neighbour): {missed}")
        repeated = len(scores) - len(matched)
        if repeated > 0:
            print(f"{repeated} found plant(s) match a ground-truth plant that another found plant matches better.")
    if failed:
        print(f"{len(failed)} of {len(plants)} plants failed: {', '.join(failed)}. A single run shows the details.\n")
    print(f"This table:            {table_path}")
    print(f"Results of each plant: {output_dir / '<plant>'}")


# =============================================================================
# Plant selection window
# =============================================================================

WINDOW_TITLE = "Plant structure"


VIEW_INSIDE_WINDOW = sys.platform == "win32"  # other systems cannot draw in the window of another process: own window there
VIEW_HINT = "The 3D view appears here."

# Table of all plants: column in all_plants.csv -> heading and width in pixels
TABLE_COLUMNS = {
    "plant": ("Plant", 70), "points": ("Points", 72), "gt_plant": ("GT plant", 60), "plant_iou": ("Plant IoU", 64),
    "binary_stem_iou": ("Stem IoU", 60), "binary_leaf_iou": ("Leaf IoU", 56), "mean_iou": ("Mean IoU", 64),
    "gt_leaves": ("GT leaves", 62), "found_leaves": ("Found leaves", 82),
    "plant_height_cm": ("Height cm", 68), "stem_length_cm": ("Stem cm", 60), "total_leaf_area_cm2": ("Leaf area cm²", 84),
}


# Window to choose a found plant, run it and see the result: the 3D view and, below it, the printed output.
# "Run all" runs every plant and lists the results in a table on the left. Selecting a plant there shows its saved 3D
# view and IoU table without computing it again. The work is done by other processes (this script with other options),
# so the window keeps responding: one process for every run, and one that shows all 3D views.
class PlantPicker:
    def __init__(self, las_path: Path, plants: list[Plant], script_args: list[str], out_dir: Path) -> None:
        import tkinter as tk  # only needed for this window
        from tkinter import ttk
        from tkinter.scrolledtext import ScrolledText

        self.las_path = las_path
        self.script_args = script_args  # other command-line options, passed on to every run
        self.out_dir = out_dir  # holds one results folder per plant and the table of all plants
        self.table_path = out_dir / ALL_PLANTS_FILE
        self.plants = plants
        self.plants_by_name = {plant.name: plant for plant in plants}

        self.process: subprocess.Popen | None = None  # the latest run
        self.running: Plant | None = None  # the plant it runs (None = all plants)
        self.run_name = ""
        self.run_text = ""  # everything it has printed so far
        self.follow_run = False  # True while the text area shows what the run prints
        self.computing = False  # True until the run has ended
        self.started = 0.0
        self.viewer: subprocess.Popen | None = None  # the process that shows the 3D views
        self.viewed = ""  # name of the plant in the 3D view
        self.errors: dict[str, str] = {}  # plants in the table that failed, with the reason
        self.lines: queue.Queue[tuple[subprocess.Popen, str | None]] = queue.Queue()  # output lines (None = process has ended)

        self.root = tk.Tk()
        self.root.title(WINDOW_TITLE)
        self.root.geometry("1100x750")
        if VIEW_INSIDE_WINDOW:
            self.root.state("zoomed")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        bar = ttk.Frame(self.root, padding=(10, 10, 10, 4))
        bar.pack(fill="x")
        ttk.Label(bar, text="Plant:").pack(side="left")
        self.plant_box = ttk.Combobox(bar, state="readonly", width=12, values=[p.name for p in plants])
        self.plant_box.pack(side="left", padx=(4, 16))
        self.plant_box.bind("<<ComboboxSelected>>", lambda _event: self._plant_changed())
        self.run_button = ttk.Button(bar, text="Run", command=self.run_selected)
        self.run_button.pack(side="left")
        self.run_all_button = ttk.Button(bar, text="Run all", command=self.run_all)
        self.run_all_button.pack(side="left", padx=6)
        self.stop_button = ttk.Button(bar, text="Stop", command=self.stop, state="disabled")
        self.stop_button.pack(side="left")
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=120)

        self.info = tk.StringVar()
        ttk.Label(self.root, textvariable=self.info, padding=(10, 0)).pack(fill="x")
        self.status = tk.StringVar(value=f"{len(plants)} plants were found in {las_path.name}. "
                                         "Choose one and click Run, or click Run all.")
        ttk.Label(self.root, textvariable=self.status, padding=(10, 0, 10, 8)).pack(side="bottom", fill="x")

        self.sides = ttk.PanedWindow(self.root, orient="horizontal")
        self.sides.pack(fill="both", expand=True, padx=10, pady=6)
        panes = ttk.PanedWindow(self.sides, orient="vertical")
        self.sides.add(panes, weight=1)
        if VIEW_INSIDE_WINDOW:
            self.view = tk.Canvas(panes, background="white", highlightthickness=0, height=600)
            self.hint = self.view.create_text(12, 10, anchor="nw", fill="gray", text=VIEW_HINT)
            panes.add(self.view, weight=2)
        self.output = ScrolledText(panes, font=("Consolas", 10), wrap="word", state="disabled", height=17)
        panes.add(self.output, weight=1)

        self.table_frame = ttk.Frame(self.sides)
        ttk.Style(self.root).configure("Treeview", rowheight=18)
        self.table = ttk.Treeview(self.table_frame, columns=list(TABLE_COLUMNS), show="headings", selectmode="browse")
        for column, (heading, width) in TABLE_COLUMNS.items():
            self.table.heading(column, text=heading)
            self.table.column(column, width=width, stretch=False, anchor="w" if column == "plant" else "e")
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
            self.status.set(f"The table shows the last Run all ({when}). Select a plant in it to see its 3D view.")
        self._start_viewer()

    # ---- Selection ----
    def _plant_changed(self) -> None:
        plant = self.plants[self.plant_box.current()]
        self.info.set(f"{plant.n_points:,} points, stem base found at x = {plant.base_xy[0]:.3f}, y = {plant.base_xy[1]:.3f}")

    # ---- Table of all plants ----
    def _show_table(self) -> None:
        if not self.table_frame.winfo_manager():
            self.sides.insert(0, self.table_frame)

    def _update_table(self) -> None:  # add the plants that are new in all_plants.csv
        if not self.table_path.is_file():
            return
        with self.table_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f, restval=""):
                if not {*TABLE_COLUMNS, "error"} <= row.keys():  # changed by another program
                    return
                name = row["plant"]
                if self.table.exists(name):
                    continue
                if row["points"]:
                    row["points"] = f"{int(row['points']):,}"
                if row["error"]:
                    self.errors[name] = row["error"]
                    row["binary_stem_iou"] = "failed"
                values = [row[column] for column in TABLE_COLUMNS]
                self.table.insert("", "end", iid=name, values=values, tags="failed" if row["error"] else name)
                if not self.table.selection():
                    self.table.see(name)

    def _row_selected(self) -> None:  # show the saved results of the selected plant
        name = "".join(self.table.selection())
        if name not in self.plants_by_name:  # nothing selected, or the averages
            return
        self.plant_box.current(self.plants.index(self.plants_by_name[name]))
        self._plant_changed()
        self.follow_run = False
        self.status.set("")
        file = self.out_dir / name / VIEW_FILE
        if name in self.errors:
            self._set_text(f"{name} failed: {self.errors[name]}")
            self._open_view("")
        elif not file.is_file():
            self._set_text(f"No 3D view of {name} has been saved yet. Click Run to compute this plant, or Run all.")
            self._open_view("")
        else:
            with file.open("rb") as f:
                self._set_text(pickle.load(f))
            self._open_view(name)

    # ---- Running ----
    def run_selected(self) -> None:
        plant = self.plants[self.plant_box.current()]
        self._start_run(plant, plant.name, "--plant", str(plant.number))
        self.table.selection_set()
        self._set_text("")
        self.follow_run = True

    def run_all(self) -> None:
        self._start_run(None, "all plants", "--all")
        self.table.delete(*self.table.get_children())
        self.errors.clear()
        self._show_table()
        self._set_text("Select a finished plant in the table to see its 3D view and its IoU table.")
        self.follow_run = False

    def _start_run(self, plant: Plant | None, name: str, *options: str) -> None:
        self._open_view("")
        self.process = self._start_process(*self.script_args, "--las", str(self.las_path), "--no_viewer", *options)
        self.running = plant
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
        self.process = None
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
            self._update_table()

    # ---- 3D view ----
    def _start_viewer(self) -> None:
        if "--no_viewer" not in self.script_args:
            env = {PARENT_WINDOW_VARIABLE: str(self.view.winfo_id())} if VIEW_INSIDE_WINDOW else {}
            self.viewer = self._start_process("--viewer", **env)

    def _open_view(self, name: str) -> None:  # show the saved 3D view of this plant; "" only closes the current view
        self.viewed = name
        if self.viewer is None or self.viewer.poll() is not None:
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
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        threading.Thread(target=self._read_output, args=(process,), daemon=True).start()
        return process

    def _read_output(self, process: subprocess.Popen) -> None:  # runs in its own thread; must not touch the window
        for line in process.stdout:
            self.lines.put((process, line))
        process.wait()
        self.lines.put((process, None))

    def _poll(self) -> None:
        self.root.after(100, self._poll)
        while not self.lines.empty():
            process, line = self.lines.get()
            if process is self.process:
                self._run_output(line)
            elif process is self.viewer:
                self._viewer_output(line)
        if self.computing:
            note = "" if self.running else "  Finished plants can already be selected in the table."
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
            self._run_ended(f"All plants are done. The table is saved in {self.table_path}. Select a plant in it to see its 3D view.")
        else:
            self._run_ended(f"{self.run_name} is done.")
            self._set_text(self.run_text)
            table = self.output.search("Python prediction", "end", backwards=True)
            if table:
                self.output.yview(table)
            self.table.selection_set()
            self._open_view(self.run_name)

    def _viewer_output(self, line: str | None) -> None:
        if line is None:
            self.viewer = None
            self.status.set("The 3D view could not be shown. The reason is at the end of the text.")
        elif VIEWER_OPEN_TEXT in line:
            if self.viewed:
                self.status.set(f"{self.viewed}: left mouse button = turn, wheel = zoom, Shift + left button = move.")
                if VIEW_INSIDE_WINDOW:
                    self.view.itemconfigure(self.hint, text=VIEW_HINT)
        elif line.strip():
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
            "Finds the plants in a .las cloud, classifies stem and leaves and extracts the plant structure, "
            "without using any ids; the ids are read only to compute the IoU. "
            "Without --plant (or --all), a window opens to choose the plant."
        )
    )
    p.add_argument("--las", type=Path, default=DEFAULT_LAS)  # cloud of all plants; its ids are only used for the IoU
    p.add_argument("--plant", type=int, default=None)  # number of the found plant to run (1, 2, ... along the row)
    p.add_argument("--all", action="store_true")  # run every found plant, without 3D views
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
    p.add_argument("--leaf_split_min_cluster_size", type=int, default=3000)
    p.add_argument("--leaf_split_min_angle_deg", type=float, default=40.0)
    p.add_argument("--no_split_nearby_leaves", action="store_true")
    p.add_argument("--laplacian_iterations", type=int, default=35)
    p.add_argument("--feature_k", type=int, default=48)
    p.add_argument("--stem_score_threshold", type=float, default=None)  # None = keep the config default (0.58)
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
    if args.all and args.plant is not None:
        p.error("--all cannot be combined with --plant")
    return args


# Entry point: parse arguments, build the config, run the chosen mode.
def main() -> None:
    args = parse_args()
    if args.viewer:
        show_saved_views()
        return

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
        leaf_split_min_angle_deg=args.leaf_split_min_angle_deg,
        leaf_split_min_cluster_size=args.leaf_split_min_cluster_size,
        split_nearby_leaves=not args.no_split_nearby_leaves,
        laplacian_iterations=args.laplacian_iterations,
        feature_k=args.feature_k,
        min_leaf_component_size=args.min_leaf_component_size,
        use_region_growing=not args.no_region_growing,
        use_adaptive_dbscan=not args.no_adaptive_dbscan,
    )
    if args.stem_score_threshold is not None:
        cfg_kwargs["stem_score_threshold"] = args.stem_score_threshold
    cfg = PipelineConfig(**cfg_kwargs)

    las_path = args.las if args.las.is_file() else _PROJECT_ROOT / "data" / args.las
    if not las_path.is_file():
        raise FileNotFoundError(f"Point cloud not found: {args.las}")
    las_path = las_path.resolve()
    out_dir = args.output_dir or (las_path.parent / "iou_evaluation" / f"{las_path.stem}_axis_fit")

    cloud = PlantCloud(las_path)
    plants = separate_plants(cloud, cfg, out_dir)
    print(f"{len(plants)} plants found in {las_path.name} (without ids).")
    if args.all:
        run_all_plants(
            cloud, plants, cfg, out_dir, min_match_iou=args.min_match_iou,
            skeleton_only=args.skeleton_only, classification_only=args.classification_only,
        )
        return
    if args.plant is None:
        PlantPicker(las_path, plants, sys.argv[1:], out_dir).show()
        return
    plant = find_plant(plants, args.plant)
    plant_dir = out_dir / plant.name

    if args.skeleton_only:
        run_structure_only(plant, cfg, plant_dir, show_o3d_steps=args.show_o3d_steps, show_pyvista=not args.no_viewer)
        return
    run_classification_and_structure(
        plant, cfg, plant_dir, visualize=not args.no_viewer, min_match_iou=args.min_match_iou,
        show_o3d_steps=args.show_o3d_steps, run_structure=not args.classification_only,
    )


if __name__ == "__main__":
    main()
