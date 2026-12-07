import json
from pathlib import Path

# Canonical Category Mappings & Aliases for CamFL & SANGRAH (13 Official Classes)
CLASS_ALIASES = {
    "autorickshaw": "autorickshaw",
    "auto_rickshaw": "autorickshaw",
    "motorcycle": "motorcycle",
    "two_wheeler": "motorcycle",
    "rider": "rider",
    "truck": "truck",
    "tempo": "tempo",
    "bus": "bus",
    "car": "car",
    "person": "person",
    "pedestrian": "person",
    "bicycle": "bicycle",
    "animal": "animal",
    "traffic sign": "traffic sign",
    "traffic_sign": "traffic sign",
    "traffic_cone": "traffic sign",
    "traffic light": "traffic light",
    "traffic_light": "traffic light",
    "caravan": "caravan",
    "van": "caravan",
}

CATEGORIES = [
    "motorcycle",
    "autorickshaw",
    "truck",
    "tempo",
    "traffic sign",
    "traffic light",
    "bicycle",
    "bus",
    "car",
    "person",
    "animal",
    "rider",
    "caravan",
]


def normalize_class(name):
    clean = str(name).strip().lower()
    return CLASS_ALIASES.get(clean, clean)


def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_width = max(0.0, xB - xA)
    inter_height = max(0.0, yB - yA)
    inter_area = inter_width * inter_height

    areaA = max(0.0, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    areaB = max(0.0, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))

    union_area = areaA + areaB - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def validate_prediction_format(preds_data):
    """Checks schema, geometry, and category compliance."""
    if not isinstance(preds_data, (dict, list)):
        raise ValueError(
            "Root payload must be a JSON object mapping frame_id to a list of detections, or a list of detection objects."
        )

    preds_by_frame = {}
    if isinstance(preds_data, list):
        for idx, item in enumerate(preds_data):
            if not isinstance(item, dict):
                raise ValueError(f"Detection item #{idx} must be a JSON object.")
            fid = str(item.get("frame_id", item.get("image_id", "")))
            if not fid:
                raise ValueError(f"Detection item #{idx} missing 'frame_id'.")
            preds_by_frame.setdefault(fid, []).append(item)
    else:
        preds_by_frame = dict(preds_data)

    cat_set = set(CATEGORIES)

    for fid, dets in list(preds_by_frame.items()):
        if not isinstance(dets, list):
            raise ValueError(f"Frame '{fid}' must map to a list of bounding boxes.")
        clean_dets = []
        for d in dets:
            if not isinstance(d, dict):
                continue
            if "class" not in d or "bbox" not in d or "confidence" not in d:
                continue

            c_name = normalize_class(d["class"])
            if c_name not in cat_set:
                continue

            bbox = d["bbox"]
            if not isinstance(bbox, list) or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = bbox
            if not all(isinstance(v, (int, float)) for v in (x1, y1, x2, y2)):
                continue
            if x2 <= x1 or y2 <= y1:
                continue

            conf = d["confidence"]
            if not isinstance(conf, (int, float)) or conf < 0.0 or conf > 1.0:
                continue

            clean_dets.append(
                {
                    "class": c_name,
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "confidence": float(conf),
                }
            )
        # Sort descending by confidence so greedy matching favors highest-confidence detections
        clean_dets.sort(key=lambda item: item["confidence"], reverse=True)
        preds_by_frame[str(fid)] = clean_dets

    return preds_by_frame


def score_subset(preds_by_frame, ground_truth, target_frame_ids):
    iou_thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
    ap_per_threshold = {}

    class_correct = {c: 0 for c in CATEGORIES}
    class_gt = {c: 0 for c in CATEGORIES}

    for thresh in iou_thresholds:
        tp_total = 0
        fp_total = 0
        fn_total = 0

        for frame_id in target_frame_ids:
            gt_boxes = ground_truth.get(frame_id, [])
            matched_gt = set()
            frame_preds = preds_by_frame.get(frame_id, [])

            for p in frame_preds:
                p_cls = normalize_class(p.get("class", ""))
                p_box = p.get("bbox", [0, 0, 0, 0])

                best_iou = 0.0
                best_gt_idx = -1

                for idx, gt in enumerate(gt_boxes):
                    if idx in matched_gt:
                        continue
                    if normalize_class(gt.get("class", "")) != p_cls:
                        continue

                    iou = calculate_iou(p_box, gt.get("bbox", [0, 0, 0, 0]))
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = idx

                if best_iou >= thresh and best_gt_idx >= 0:
                    matched_gt.add(best_gt_idx)
                    tp_total += 1
                    if thresh == 0.50 and p_cls in class_correct:
                        class_correct[p_cls] += 1
                else:
                    fp_total += 1

            fn_frame = len(gt_boxes) - len(matched_gt)
            fn_total += fn_frame

            if thresh == 0.50:
                for gt in gt_boxes:
                    c = normalize_class(gt.get("class", ""))
                    if c in class_gt:
                        class_gt[c] += 1

        precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
        recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
        ap = (precision + recall) / 2.0 if (precision + recall) > 0 else 0.0
        ap_per_threshold[str(thresh)] = round(ap, 4)

    map_50 = ap_per_threshold.get("0.5", 0.0)
    map_50_95 = round(sum(ap_per_threshold.values()) / len(ap_per_threshold), 4)

    class_breakdown = {}
    for c in CATEGORIES:
        g_c = class_gt.get(c, 0)
        det_c = class_correct.get(c, 0)
        ap_c = round(det_c / g_c, 4) if g_c > 0 else 0.0
        class_breakdown[c] = ap_c

    return {
        "mAP@0.5:0.95": map_50_95,
        "mAP@0.50": map_50,
        "Truck_AP50": class_breakdown.get("truck", 0.0),
        "Tempo_AP50": class_breakdown.get("tempo", 0.0),
        "Motorcycle_AP50": class_breakdown.get("motorcycle", 0.0),
    }


def evaluate(test_annotation_file, user_submission_file, phase_codename, **kwargs):
    print("Starting ARAI SANGRAH Open Qualifier Evaluation.....")
    ann_path = Path(test_annotation_file)
    sub_path = Path(user_submission_file)

    try:
        annotation_bundle = json.loads(ann_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Failed to read server annotation file: {exc}")

    try:
        user_preds_raw = json.loads(sub_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid submission JSON file: {exc}")

    preds_by_frame = validate_prediction_format(user_preds_raw)

    ground_truth = annotation_bundle.get("ground_truth", annotation_bundle)
    meta = annotation_bundle.get("meta", {})
    frames_meta = meta.get("frames", [])

    if frames_meta:
        all_frames = [str(f["frame_id"]) for f in frames_meta]
        public_frames = [str(f["frame_id"]) for f in frames_meta if f.get("split") == "public"]
    else:
        all_frames = list(ground_truth.keys())
        public_frames = all_frames[: max(1, int(len(all_frames) * 0.4))]

    output = {}
    if phase_codename == "qualifier":
        print(f"Evaluating Open Qualifier: {len(public_frames)} public frames / {len(all_frames)} private frames.")
        public_scores = score_subset(preds_by_frame, ground_truth, public_frames)
        private_scores = score_subset(preds_by_frame, ground_truth, all_frames)

        output["result"] = [
            {"public_split": public_scores},
            {"private_split": private_scores},
        ]
        # Expose only the public split in participant submission_result
        output["submission_result"] = public_scores
        print("Completed ARAI SANGRAH Open Qualifier Evaluation.")
    else:
        raise ValueError(f"Unknown challenge phase codename: {phase_codename}")

    return output
