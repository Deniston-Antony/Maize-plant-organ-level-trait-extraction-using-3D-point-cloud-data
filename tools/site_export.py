"""Export example shoots, the code map, the parameter list and all-shoot results for the web guide.

usage: python site_export.py <plant_structure.py> <bin> <out data dir> <results new csv> <results old csv> <shoot> ...
Writes <out>/<shoot>.bin (typed arrays with a JSON header), <out>/shoots.json, <out>/code.json, <out>/results.json and
<out>/plant_structure.py.txt.
"""
import ast
import contextlib
import csv
import importlib.util
import io
import json
import re
import struct
import sys
import tempfile
from dataclasses import fields as dc_fields
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

PS_PATH, BIN, OUT, RES_NEW, RES_OLD = (Path(a) for a in sys.argv[1:6])
SHOOTS = sys.argv[6:]
OUT.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("ps", PS_PATH)
ps = importlib.util.module_from_spec(spec)
sys.modules["ps"] = ps
spec.loader.exec_module(ps)


def write_bundle(path, header, arrays):
    """JSON header + little-endian typed arrays, each aligned to 8 bytes."""
    entries, blobs, offset = [], [], 0
    for name, arr in arrays.items():
        arr = np.ascontiguousarray(arr)
        kind = {np.float32: "f32", np.int8: "i8", np.uint8: "u8", np.int16: "i16", np.uint16: "u16",
                np.int32: "i32", np.uint32: "u32"}[arr.dtype.type]
        data = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
        pad = (-len(data)) % 8
        entries.append({"name": name, "type": kind, "offset": offset, "length": int(arr.size), "shape": list(arr.shape)})
        blobs.append(data + b"\0" * pad)
        offset += len(data) + pad
    header = dict(header, arrays=entries)
    hjson = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hjson += b" " * ((-(len(hjson) + 4)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(hjson)))
        f.write(hjson)
        for b in blobs:
            f.write(b)


def rnd(a, d=5):
    return np.round(np.asarray(a, dtype=float), d).tolist()


def export_shoot(shoot):
    cfg = ps.PipelineConfig()
    xyz, gt = shoot.load()
    center = xyz.mean(axis=0)
    xyz_c = xyz - center

    # Step 1, the same Open3D calls as preprocess_point_cloud, to know which points SOR and ROR remove.
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz_c)
    pcd_sor, ind_sor = pcd.remove_statistical_outlier(nb_neighbors=cfg.sor_neighbors, std_ratio=cfg.sor_std_ratio)
    _, ind_ror = pcd_sor.remove_radius_outlier(nb_points=cfg.ror_min_neighbors, radius=cfg.ror_radius)
    ind_sor = np.asarray(ind_sor)
    flag = np.ones(len(xyz_c), np.uint8)  # 1 = removed by SOR
    flag[ind_sor] = 2  # 2 = removed by ROR
    flag[ind_sor[np.asarray(ind_ror)]] = 0  # 0 = kept

    prep = ps.preprocess_point_cloud(xyz_c, cfg)
    assert len(prep.xyz_clean) == int(np.sum(flag == 0)), "SOR/ROR flags do not match the pipeline"
    work, normals = prep.xyz_work, prep.normals
    pca, _ = ps._compute_multiscale_pca_features(work, cfg.feature_scales)
    ps_pca = ps._compute_multiscale_pca_features
    ps._compute_multiscale_pca_features = lambda x, s, _p=pca: (_p, None)  # same values, computed once
    try:
        seg = ps.segment_stem_and_leaf(prep, cfg)
        # step 5 stage by stage (as in detect_leaf_clusters)
        leaf_idx = np.flatnonzero(seg.leaf_mask)
        leaf = seg.leaf_points
        eps, min_samples = ps._adaptive_dbscan_params(leaf, cfg)
        from sklearn.cluster import DBSCAN
        db = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(leaf)
        clusters = [leaf[db == lab] for lab in sorted(set(db.tolist())) if lab >= 0 and np.sum(db == lab) >= cfg.leaf_cluster_min_points]
        clusters.sort(key=len, reverse=True)
        n_dbscan = len(clusters)
        stem_radius = cfg.leaf_stem_zone if cfg.leaf_stem_zone > 0 else seg.stem_radius
        after_split = ps._split_nearby_leaf_clusters(clusters, seg.stem_axis, stem_radius, cfg)
        after_merge = ps._merge_leaf_pieces(after_split, seg.stem_axis, stem_radius, cfg)
        after_absorb = ps._absorb_small_stem_pieces(after_merge, seg.stem_axis, cfg)
        final = sorted(after_absorb, key=len, reverse=True)[: cfg.leaf_max_clusters]
        check = ps.detect_leaf_clusters(seg, cfg)
        assert len(check.clusters) == len(final) and all(len(a) == len(b) for a, b in zip(check.clusters, final))
    finally:
        ps._compute_multiscale_pca_features = ps_pca

    tree = cKDTree(work)

    def to_labels(cl):  # cluster list -> label per work point (-1 = none)
        lab = np.full(len(work), -1, np.int16)
        for i, c in enumerate(cl):
            d, idx = tree.query(c, k=1)
            assert np.all(d < 1e-9)
            lab[idx] = i
        return lab

    xyz_work_back, pred_work = ps.classify_plant_for_iou(xyz, cfg)
    assert np.allclose(xyz_work_back - center, work)
    pred = ps.propagate_labels(xyz_work_back, pred_work, xyz)
    rows, binary, mean_iou = ps.compute_matched_mapping(pred, gt, min_match_iou=0.05)

    # raw point -> nearest work point, and the GT label counts per work point (exact full-resolution IoU in the browser)
    nn = tree.query(xyz_c, k=1)[1]
    labels_present = np.unique(gt)
    key = nn.astype(np.int64) * 1000 + (gt.astype(np.int64) + 1)
    uk, cnt = np.unique(key, return_counts=True)
    hw = (uk // 1000).astype(np.int64)
    hg = (uk % 1000 - 1).astype(np.int64)
    # self-check: IoU from the counts equals the propagated IoU
    pw = pred_work[hw]
    stem_inter = cnt[(pw == 0) & (hg == 0)].sum()
    stem_union = cnt[(pw == 0) | (hg == 0)].sum()
    if np.any(gt == 0):
        assert abs(stem_inter / stem_union - binary["stem_iou"]) < 1e-9
    # majority GT label per work point
    order = np.lexsort((-cnt, hw))
    first = np.ones(len(order), bool)
    first[1:] = hw[order][1:] != hw[order][:-1]
    gt_work = np.full(len(work), -1, np.int16)
    gt_work[hw[order][first]] = hg[order][first]
    missing = gt_work < -0.5
    if np.any(missing):
        gt_work[missing] = gt[cKDTree(xyz_c).query(work[missing], k=1)[1]]
    n_per_work = np.bincount(nn, minlength=len(work))

    # raw points for the step 1 view: every removed point (up to 20 000) and 40 000 kept ones
    rng = np.random.default_rng(0)
    removed = np.flatnonzero(flag > 0)
    kept = np.flatnonzero(flag == 0)
    if len(removed) > 20000:
        removed = rng.choice(removed, 20000, replace=False)
    kept = rng.choice(kept, min(40000, len(kept)), replace=False)
    raw_idx = np.sort(np.concatenate([kept, removed]))

    # Part B (structure) with the pipeline itself
    with tempfile.TemporaryDirectory() as tmp:
        cfg_b = ps.PipelineConfig()
        cfg_b.output_dir = Path(tmp)
        with contextlib.redirect_stdout(io.StringIO()):
            result = ps.run_structure_from_xyz(xyz, cfg_b, show_pyvista=False)
            result, gt_leaf_ids = ps._match_structure_leaves_to_classification(result, rows, cfg=cfg_b)
    m = result.measurements
    contracted = ps.laplacian_contract(seg.stem_points, k=cfg.laplacian_k, iterations=cfg.laplacian_iterations,
                                       contract_weight=cfg.laplacian_contract, volume_weight=cfg.laplacian_volume)
    structure = dict(
        stem_centerline=rnd(result.stem_skeleton.points), stem_smoothed=rnd(result.smoothed_stem),
        junctions=rnd(result.leaf_skeleton.junctions), tips=rnd(result.leaf_skeleton.tips),
        leaf_paths=[rnd(p) for p in result.leaf_skeleton.paths], leaf_paths_smoothed=[rnd(p) for p in result.smoothed_leaf_paths],
        leaf_cluster_index=[int(i) for i in result.leaf_skeleton.cluster_indices], leaf_ids=[int(i) for i in gt_leaf_ids],
        plant_height_m=m.plant_height_m, stem_length_m=m.stem_length_m, n_leaves=m.n_leaves,
        total_skeleton_length_m=m.total_skeleton_length_m, plant_bottom_z_m=m.plant_bottom_z_m,
        leaf_lengths_m=rnd(m.leaf_lengths_m, 6), insertion_heights_m=rnd(m.insertion_heights_m, 6),
        leaf_angles_deg=rnd(m.leaf_angles_deg, 3), leaf_widths_m=rnd(m.leaf_widths_m, 6),
        leaf_mean_widths_m=rnd(m.leaf_mean_widths_m, 6), leaf_areas_m2=rnd(m.leaf_areas_m2, 8),
        clean_z_min=float(prep.xyz_clean[:, 2].min()), clean_z_max=float(prep.xyz_clean[:, 2].max()),
        contracted_count=int(len(contracted)),
    )

    header = dict(
        name=shoot.name, plant_id=shoot.plant_id, shoot_id=shoot.shoot_id,
        counts=dict(raw=int(len(xyz)), removed_sor=int(np.sum(flag == 1)), removed_ror=int(np.sum(flag == 2)),
                    clean=int(len(prep.xyz_clean)), work=int(len(work))),
        gt_leaves=[int(g) for g in labels_present if g > 0], has_stem=bool(np.any(gt == 0)),
        gt_counts={str(int(g)): int(np.sum(gt == g)) for g in labels_present},
        python=dict(
            stem_axis=rnd(seg.stem_axis), stem_radius=float(seg.stem_radius),
            vertical_base_xy=rnd(ps._stem_xy_from_density(prep.xyz_clean, cfg)),
            dbscan_eps=float(eps), dbscan_min_samples=int(min_samples), n_dbscan=n_dbscan, n_split=len(after_split),
            n_merge=len(after_merge), n_final=len(final),
            stem_points=int(seg.stem_mask.sum()), leaf_points=int(seg.leaf_mask.sum()),
            binary=binary, mean_iou=mean_iou,
            rows=[dict(gt_id=r.gt_id, pred_id=r.pred_id, name=r.name, iou=(None if np.isnan(r.iou) else r.iou),
                       intersection=r.intersection, union=r.union, gt_count=r.gt_count, pred_count=r.pred_count)
                  for r in rows],
            structure=structure,
        ),
    )
    arrays = {
        "xyz": work.astype(np.float32), "normals": normals.astype(np.float32),
        "linearity": pca.linearity.astype(np.float32), "planarity": pca.planarity.astype(np.float32),
        "curvature": pca.curvature.astype(np.float32),
        "gt": gt_work.astype(np.int16), "raw_per_work": n_per_work.astype(np.uint32),
        "hist_w": hw.astype(np.uint32), "hist_g": hg.astype(np.int16), "hist_c": cnt.astype(np.uint32),
        "py_stem": seg.stem_mask.astype(np.uint8), "py_leaf": seg.leaf_mask.astype(np.uint8),
        "py_score": seg.stem_score.astype(np.float32),
        "py_dbscan": to_labels(clusters), "py_split": to_labels(after_split), "py_merge": to_labels(after_merge),
        "py_final": to_labels(final), "py_pred": pred_work.astype(np.int16),
        "raw_xyz": xyz_c[raw_idx].astype(np.float32), "raw_flag": flag[raw_idx], "raw_gt": gt[raw_idx].astype(np.int16),
    }
    write_bundle(OUT / f"{shoot.name}.bin", header, arrays)
    size = (OUT / f"{shoot.name}.bin").stat().st_size
    print(f"{shoot.name}: work {len(work)}, mean IoU {mean_iou:.4f}, file {size / 1e6:.2f} MB", flush=True)
    return dict(name=shoot.name, plant_id=shoot.plant_id, shoot_id=shoot.shoot_id, points=int(len(xyz)),
                work=int(len(work)), gt_leaves=len(header["gt_leaves"]), has_stem=header["has_stem"],
                mean_iou=mean_iou, stem_iou=binary["stem_iou"], leaf_iou=binary["leaf_iou"], bytes=size)


# ---------------------------------------------------------------- code map, parameters, CLI
def export_code():
    src = PS_PATH.read_text(encoding="utf-8")
    lines = src.splitlines()
    tree = ast.parse(src)

    def comment_above(lineno):  # comment block directly above a def (1-based lineno)
        out, i = [], lineno - 2
        while i >= 0 and lines[i].lstrip().startswith("#") and not lines[i].lstrip().startswith("# ===="):
            out.append(lines[i].lstrip()[1:].strip())
            i -= 1
        return " ".join(reversed(out)).strip()

    sections, cur = [], None
    for i, line in enumerate(lines, start=1):
        if line.startswith("# ====") and i + 1 <= len(lines) and lines[i].startswith("# ") and not lines[i].startswith("# ===="):
            cur = dict(title=lines[i][2:].strip(), line=i + 1, items=[])
            sections.append(cur)
    def section_of(lineno):
        best = None
        for s in sections:
            if s["line"] <= lineno:
                best = s
        return best
    items = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            doc = ast.get_docstring(node) or ""
            body = "\n".join(lines[node.lineno - 1:node.end_lineno])
            cfg_used = sorted(set(re.findall(r"\bcfg\.([a-z_0-9]+)", body)))
            item = dict(name=node.name, kind="class" if isinstance(node, ast.ClassDef) else "function",
                        line=node.lineno, end=node.end_lineno, comment=comment_above(node.lineno),
                        doc=doc.strip().splitlines()[0] if doc.strip() else "", cfg=cfg_used,
                        signature=lines[node.lineno - 1].strip())
            sec = section_of(node.lineno)
            item["section"] = sec["title"] if sec else "Setup"
            items.append(item)
    # calls between functions (who calls whom), for the code map
    names = {it["name"] for it in items}
    for it in items:
        body = "\n".join(lines[it["line"]:it["end"]])
        it["calls"] = sorted(n for n in names if n != it["name"] and re.search(rf"\b{re.escape(n)}\(", body))

    # PipelineConfig fields
    cfg_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PipelineConfig")
    params, group = [], ""
    for stmt in cfg_node.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            j = stmt.lineno - 2
            above = []
            while j >= 0 and lines[j].strip().startswith("#"):
                above.append(lines[j].strip()[1:].strip())
                j -= 1
            if above:
                group = " ".join(reversed(above))
            text = lines[stmt.lineno - 1]
            comment = text.split("#", 1)[1].strip() if "#" in text else ""
            default_src = ast.get_source_segment(src, stmt.value) if stmt.value is not None else ""
            params.append(dict(name=stmt.target.id, type=ast.get_source_segment(src, stmt.annotation),
                               default=default_src, comment=comment, group=group, line=stmt.lineno))
    for p in params:
        p["used_by"] = [it["name"] for it in items if p["name"] in it["cfg"]]

    # CLI options
    cli = []
    for m in re.finditer(r'p\.add_argument\("(--[a-z_0-9]+)"(.*?)\)\s*(#.*)?$', src, re.M):
        flag, rest, comment = m.group(1), m.group(2), (m.group(3) or "#")[1:].strip()
        typ = re.search(r"type=([a-zA-Z]+)", rest)
        dflt = re.search(r"default=([^,]+)", rest)
        action = re.search(r'action="([a-z_]+)"', rest)
        choices = re.search(r"choices=\(([^)]*)\)", rest)
        cli.append(dict(flag=flag, type=typ.group(1) if typ else ("flag" if action else ""),
                        default=dflt.group(1).strip() if dflt else ("off" if action else ""),
                        choices=[c.strip().strip('"') for c in choices.group(1).split(",") if c.strip()] if choices else [],
                        comment=comment))
    doc = ast.get_docstring(tree) or ""
    return dict(items=items, sections=[s["title"] for s in sections], params=params, cli=cli, docstring=doc,
                n_lines=len(lines))


def read_results(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("gt_leaves")]


if __name__ == "__main__":
    shoots = {s.name: s for s in ps.read_shoots(BIN)}
    summary = [export_shoot(shoots[n]) for n in SHOOTS]
    (OUT / "shoots.json").write_text(json.dumps(summary, indent=1))
    code = export_code()
    (OUT / "code.json").write_text(json.dumps(code, separators=(",", ":")))
    (OUT / "plant_structure.py.txt").write_text(PS_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    new, old = read_results(RES_NEW), {r["shoot"]: r for r in read_results(RES_OLD)}
    rows = []
    for r in new:
        o = old.get(r["shoot"], {})
        rows.append(dict(shoot=r["shoot"], plant_id=int(r["plant_id"]), shoot_id=int(r["shoot_id"]), points=int(r["points"]),
                         stem=r["binary_stem_iou"], leaf=r["binary_leaf_iou"], mean=r["mean_iou"],
                         gt_leaves=int(r["gt_leaves"]), found=int(r["found_leaves"] or 0),
                         height_cm=r["plant_height_cm"], stem_cm=r["stem_length_cm"], area_cm2=r["total_leaf_area_cm2"],
                         old_stem=o.get("binary_stem_iou", ""), old_leaf=o.get("binary_leaf_iou", ""),
                         old_mean=o.get("mean_iou", ""), old_found=int(o.get("found_leaves") or 0)))
    (OUT / "results.json").write_text(json.dumps(rows, indent=0))
    print("code items", len(code["items"]), "params", len(code["params"]), "cli", len(code["cli"]), "results", len(rows))
