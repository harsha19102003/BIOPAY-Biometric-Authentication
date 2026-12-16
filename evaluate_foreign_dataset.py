"""Offline multi-subject evaluation on an external dataset (LFW or image folder).

Runs BIOPAY's actual SCRFD + FaceAlignment + ArcFace + MediaPipe + Grassmann
modules on static multi-pose images without modifying biometric.db, wallets,
or enrolled user profiles, and writes results to evaluation_scores.csv for
BIOPAY_Research_Evaluation.ipynb.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from sklearn.datasets import fetch_lfw_people
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)

from src.arcface_model import ArcFaceModel
from src.authentication_manager import AuthenticationManager
from src.face_alignment import FaceAlignment
from src.grassmann_analysis import GrassmannAnalysis
from src.head_pose import HeadPoseEstimator
from src.scrfd_detector import SCRFDFaceDetector

ROOT = Path(__file__).resolve().parent


def _to_bgr_uint8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        scale = 255.0 if float(np.max(arr)) <= 1.0 else 1.0
        arr = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def load_lfw_subjects(min_faces: int, max_subjects: int) -> dict[str, list[tuple[str, np.ndarray]]]:
    print(f"Fetching LFW dataset (min_faces_per_person={min_faces})...")
    lfw = fetch_lfw_people(
        min_faces_per_person=min_faces,
        color=True,
        resize=1.0,
        slice_=None,
        funneled=True,
    )
    subjects: dict[str, list[tuple[str, np.ndarray]]] = {}
    for idx, (img, target_idx) in enumerate(zip(lfw.images, lfw.target)):
        name = str(lfw.target_names[target_idx])
        subjects.setdefault(name, []).append((f"lfw_{idx:05d}", _to_bgr_uint8(img)))

    if max_subjects > 0:
        selected = sorted(subjects.keys(), key=lambda k: len(subjects[k]), reverse=True)[:max_subjects]
        subjects = {k: subjects[k] for k in selected}
    return subjects


def load_folder_subjects(dataset_dir: Path, min_faces: int, max_subjects: int) -> dict[str, list[tuple[str, np.ndarray]]]:
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    subjects: dict[str, list[tuple[str, np.ndarray]]] = {}
    for person_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        imgs = []
        for img_path in sorted(person_dir.iterdir()):
            if img_path.suffix.lower() not in exts:
                continue
            bgr = cv2.imread(str(img_path))
            if bgr is not None:
                imgs.append((img_path.name, bgr))
        if len(imgs) >= min_faces:
            subjects[person_dir.name] = imgs

    if max_subjects > 0:
        selected = sorted(subjects.keys(), key=lambda k: len(subjects[k]), reverse=True)[:max_subjects]
        subjects = {k: subjects[k] for k in selected}
    return subjects


def extract_features(
    bgr: np.ndarray,
    detector: SCRFDFaceDetector,
    aligner: FaceAlignment,
    arcface: ArcFaceModel,
    face_mesh,
    pose_estimator: HeadPoseEstimator,
) -> tuple[dict | None, str]:
    boxes, _, kps = detector.detect(bgr)
    if len(boxes) == 0:
        return None, "no_face"
    if len(boxes) > 1:
        return None, "multiple_faces"

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mesh_res = face_mesh.process(rgb)
    if not mesh_res.multi_face_landmarks:
        return None, "no_landmarks"

    raw_lm = np.array(
        [[pt.x, pt.y, pt.z] for pt in mesh_res.multi_face_landmarks[0].landmark],
        dtype=np.float32,
    )
    h, w = bgr.shape[:2]
    scaled_lm = raw_lm.copy()
    scaled_lm[:, 0] *= w
    scaled_lm[:, 1] *= h
    scaled_lm[:, 2] *= w

    abs_yaw = 999.0
    try:
        pose = pose_estimator.estimate(bgr.shape, raw_lm)
        if pose is not None:
            abs_yaw = abs(float(pose["yaw"]))
    except Exception:
        pass

    aligned = aligner.align_face(bgr, kps[0])
    embedding = arcface.get_embedding(aligned)[0]

    return {
        "embedding": embedding,
        "landmarks": scaled_lm,
        "abs_yaw": abs_yaw,
    }, "ok"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate BIOPAY on an external face dataset (LFW or folder) and write evaluation_scores.csv."
    )
    parser.add_argument("--dataset", choices=("lfw", "folder"), default="lfw")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Root folder when --dataset folder is used.")
    parser.add_argument("--min-faces", type=int, default=15, help="Minimum raw images per subject.")
    parser.add_argument("--max-subjects", type=int, default=25, help="Max subjects to evaluate (0 = all).")
    parser.add_argument("--enroll-count", type=int, default=6, help="Images per subject used for enrollment (>=5).")
    parser.add_argument("--max-valid-per-subject", type=int, default=16, help="Max valid images per subject (0 = all).")
    parser.add_argument("--impostors-per-subject", type=int, default=10, help="Impostor probes per enrolled subject.")
    parser.add_argument(
        "--mean-center",
        action="store_true",
        help="Write mean-centered residual Grassmann scores as grassmann_score in the CSV.",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation_scores.csv")
    args = parser.parse_args()

    if args.enroll_count < 5:
        raise ValueError("--enroll-count must be at least 5 for 5D Grassmann SVD.")

    t_start = time.perf_counter()
    if args.dataset == "lfw":
        subjects_raw = load_lfw_subjects(args.min_faces, args.max_subjects)
    else:
        if args.dataset_dir is None:
            raise ValueError("--dataset-dir is required when --dataset folder is selected.")
        subjects_raw = load_folder_subjects(args.dataset_dir, args.min_faces, args.max_subjects)

    if len(subjects_raw) < 2:
        raise RuntimeError("Need at least 2 subjects to evaluate genuine and impostor trials.")

    total_subjects = len(subjects_raw)
    print(
        f"Loaded {total_subjects} candidate subjects "
        f"(up to {args.max_valid_per_subject or 'all'} valid images/subject). "
        f"Initializing BIOPAY models...",
        flush=True,
    )
    detector = SCRFDFaceDetector(str(ROOT / "models" / "detection" / "scrfd" / "det_10g.onnx"))
    aligner = FaceAlignment()
    arcface = ArcFaceModel(str(ROOT / "models" / "recognition" / "arcface" / "w600k_r50.onnx"))
    grassmann = GrassmannAnalysis(subspace_dimension=5)
    pose_estimator = HeadPoseEstimator()
    auth_cfg = AuthenticationManager()
    arc_thr = auth_cfg.arcface_threshold
    gras_thr = auth_cfg.grassmann_threshold

    skip_counts = {"no_face": 0, "multiple_faces": 0, "no_landmarks": 0, "svd_rank": 0}
    enrolled: dict[str, dict] = {}
    probes_by_subject: dict[str, list[tuple[str, dict]]] = {}

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5,
    ) as face_mesh:
        for idx, (subject_id, items) in enumerate(subjects_raw.items(), start=1):
            t_subj = time.perf_counter()
            valid: list[tuple[str, dict]] = []
            for img_id, bgr in items:
                if args.max_valid_per_subject > 0 and len(valid) >= args.max_valid_per_subject:
                    break
                feats, status = extract_features(bgr, detector, aligner, arcface, face_mesh, pose_estimator)
                if feats is None:
                    skip_counts[status] += 1
                    continue
                valid.append((img_id, feats))

            if len(valid) < args.enroll_count + 2:
                print(
                    f"[{idx}/{total_subjects}] Skipped {subject_id}: only {len(valid)} valid detections.",
                    flush=True,
                )
                continue

            enroll_items = valid[: args.enroll_count]
            probe_items = valid[args.enroll_count :]

            # Build 5D Grassmann basis from enrollment landmarks
            try:
                enroll_seq = np.asarray([f["landmarks"] for _, f in enroll_items], dtype=np.float64)
                basis = grassmann.build_subspace(enroll_seq)
            except ValueError:
                skip_counts["svd_rank"] += 1
                print(
                    f"[{idx}/{total_subjects}] Skipped {subject_id}: Grassmann SVD rank < 5.",
                    flush=True,
                )
                continue

            # Select most frontal enrollment image for stored ArcFace embedding
            frontal_item = min(enroll_items, key=lambda pair: pair[1]["abs_yaw"])
            norm_enroll = np.asarray(
                [grassmann.normalize_landmarks(lm).reshape(-1) for lm in enroll_seq],
                dtype=np.float64,
            )
            enrolled[subject_id] = {
                "arcface_embedding": frontal_item[1]["embedding"],
                "grassmann_basis": basis,
                "norm_enroll": norm_enroll,
            }
            probes_by_subject[subject_id] = probe_items
            print(
                f"[{idx}/{total_subjects}] {subject_id}: enroll={len(enroll_items)}, "
                f"probes={len(probe_items)} ({time.perf_counter() - t_subj:.1f}s)",
                flush=True,
            )

    subject_ids = sorted(enrolled.keys())
    if len(subject_ids) < 2:
        raise RuntimeError("Fewer than 2 subjects had enough valid detections for evaluation.")

    # Compute population mean normalized face strictly from enrollment frames (no probe leakage)
    subject_means = [np.mean(enrolled[sid]["norm_enroll"], axis=0) for sid in subject_ids]
    population_mean_face = np.mean(subject_means, axis=0)
    for sid in subject_ids:
        residuals = enrolled[sid]["norm_enroll"] - population_mean_face
        u_mat, s_vals, _ = np.linalg.svd(residuals.T, full_matrices=False)
        enrolled[sid]["centered_basis"] = u_mat[:, : grassmann.subspace_dimension]

    def _centered_proj_score(landmarks: np.ndarray, centered_basis: np.ndarray) -> float:
        vec = grassmann.normalize_landmarks(landmarks).reshape(-1) - population_mean_face
        norm = float(np.linalg.norm(vec))
        if norm < 1e-10:
            return 0.0
        unit = vec / norm
        proj = centered_basis.T @ unit
        return float(np.clip(np.sum(proj ** 2), 0.0, 1.0))

    rng = np.random.default_rng(42)
    rows: list[dict] = []

    for sid in subject_ids:
        tmpl = enrolled[sid]
        stored_emb = tmpl["arcface_embedding"]
        stored_basis = tmpl["grassmann_basis"]
        centered_basis = tmpl["centered_basis"]

        # Genuine trials
        for img_id, feat in probes_by_subject[sid]:
            arc_sim = AuthenticationManager._compute_arcface_similarity(feat["embedding"], stored_emb)
            gras_unc = grassmann.compare_landmarks_to_subspace(feat["landmarks"], stored_basis)
            gras_cen = _centered_proj_score(feat["landmarks"], centered_basis)
            rows.append({
                "label": 1,
                "arcface_score": f"{arc_sim:.6f}",
                "grassmann_score": f"{(gras_cen if args.mean_center else gras_unc):.6f}",
                "grassmann_uncentered_score": f"{gras_unc:.6f}",
                "grassmann_centered_score": f"{gras_cen:.6f}",
                "enrolled_subject": sid,
                "probe_subject": sid,
                "probe_image": img_id,
            })

        # Impostor trials sampled from other enrolled subjects
        other_pool = [
            (other_sid, img_id, feat)
            for other_sid in subject_ids
            if other_sid != sid
            for img_id, feat in probes_by_subject[other_sid]
        ]
        n_imp = min(args.impostors_per_subject, len(other_pool))
        chosen_idx = rng.choice(len(other_pool), size=n_imp, replace=False)
        for ci in chosen_idx:
            other_sid, img_id, feat = other_pool[int(ci)]
            arc_sim = AuthenticationManager._compute_arcface_similarity(feat["embedding"], stored_emb)
            gras_unc = grassmann.compare_landmarks_to_subspace(feat["landmarks"], stored_basis)
            gras_cen = _centered_proj_score(feat["landmarks"], centered_basis)
            rows.append({
                "label": 0,
                "arcface_score": f"{arc_sim:.6f}",
                "grassmann_score": f"{(gras_cen if args.mean_center else gras_unc):.6f}",
                "grassmann_uncentered_score": f"{gras_unc:.6f}",
                "grassmann_centered_score": f"{gras_cen:.6f}",
                "enrolled_subject": sid,
                "probe_subject": other_sid,
                "probe_image": img_id,
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "label",
                "arcface_score",
                "grassmann_score",
                "grassmann_uncentered_score",
                "grassmann_centered_score",
                "enrolled_subject",
                "probe_subject",
                "probe_image",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    def _auc_eer(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float, float]:
        fpr, tpr, thr = roc_curve(labels, scores)
        fnr = 1.0 - tpr
        i = int(np.nanargmin(np.abs(fnr - fpr)))
        return float(auc(fpr, tpr)), float(0.5 * (fpr[i] + fnr[i])), float(thr[i])

    y_true = np.array([int(r["label"]) for r in rows])
    arc = np.array([float(r["arcface_score"]) for r in rows])
    gras = np.array([float(r["grassmann_score"]) for r in rows])
    gras_u = np.array([float(r["grassmann_uncentered_score"]) for r in rows])
    gras_c = np.array([float(r["grassmann_centered_score"]) for r in rows])
    y_pred = ((arc >= arc_thr) & (gras >= gras_thr)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    auc_a, eer_a, eer_thr_a = _auc_eer(y_true, arc)
    auc_u, eer_u, eer_thr_u = _auc_eer(y_true, gras_u)
    auc_c, eer_c, eer_thr_c = _auc_eer(y_true, gras_c)

    elapsed = time.perf_counter() - t_start
    print("\n================ EXTERNAL DATASET EVALUATION SUMMARY ================")
    print(f"Enrolled subjects : {len(subject_ids)}")
    print(f"Total trials      : {len(rows)} (genuine={int(np.sum(y_true==1))}, impostor={int(np.sum(y_true==0))})")
    print(f"Skipped detections: {skip_counts}")
    print(f"Active Grassmann  : {'MEAN-CENTERED RESIDUAL' if args.mean_center else 'UNCENTERED'}")
    print(f"Thresholds        : ArcFace={arc_thr:.2f}, Grassmann={gras_thr:.2f}")
    print(f"ArcFace           : AUC={auc_a:.4f}, EER={eer_a:.4f} (@ thr={eer_thr_a:.3f})")
    print(
        f"Grassmann Uncent. : gen={gras_u[y_true==1].mean():.4f}, imp={gras_u[y_true==0].mean():.4f} | "
        f"AUC={auc_u:.4f}, EER={eer_u:.4f} (@ thr={eer_thr_u:.3f})"
    )
    print(
        f"Grassmann Center. : gen={gras_c[y_true==1].mean():.4f}, imp={gras_c[y_true==0].mean():.4f} | "
        f"AUC={auc_c:.4f}, EER={eer_c:.4f} (@ thr={eer_thr_c:.3f})"
    )
    print(f"Hybrid Accuracy   : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Hybrid Precision  : {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Hybrid Recall     : {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Hybrid F1-Score   : {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Confusion Matrix  : TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"Saved CSV         : {args.output}")
    print(f"Elapsed           : {elapsed:.1f}s")
    print("Now re-run BIOPAY_Research_Evaluation.ipynb to plot all real-dataset figures.")
    print("=====================================================================\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
