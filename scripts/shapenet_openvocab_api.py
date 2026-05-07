#!/usr/bin/env python3
"""
ShapeNet 测试集开放词汇兼容 API。

为 `batch_eval_simple.py` 提供与 PartNet 版本兼容的：
- OpenVocabularyDataset
- OpenVocabularyEvaluator
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set


class OpenVocabularyDataset:
    """ShapeNet 测试集访问类，兼容现有批量评估脚本接口。"""

    def __init__(self, dataset_dir: str):
        self.dataset_dir = Path(dataset_dir)
        self._labels_by_model: Dict[str, List[str]] = {}
        self._face_indices_by_label_by_model: Dict[str, Dict[str, Set[int]]] = {}
        self._category_by_model: Dict[str, str] = {}
        self._partname_to_labels: Dict[str, Dict[str, Set[str]]] = {}
        self._label_to_partname: Dict[str, Dict[str, str]] = {}
        self.dataset_info = {"samples": self._build_samples()}

    def _build_samples(self) -> List[Dict]:
        # 开放词表部件映射：优先数据集中的副本，否则使用本仓库根目录的 gt_shapenet_part_mesh.json
        _gt_name = "gt_shapenet_part_mesh.json"
        _gt_in_dataset = self.dataset_dir / _gt_name
        _gt_in_repo = Path(__file__).resolve().parent.parent / _gt_name
        if _gt_in_dataset.is_file():
            canonical_mapping_file = _gt_in_dataset
        else:
            canonical_mapping_file = _gt_in_repo
        simple_mapping_file = self.dataset_dir / "labeled_meshes_label_to_partname_simple.json"
        mapping_data = {}
        use_canonical_mapping = False

        if canonical_mapping_file.is_file():
            # 兼容包含 // 注释、尾逗号的“类 JSON”标注文件。
            raw = canonical_mapping_file.read_text(encoding="utf-8")
            raw = re.sub(r"//.*", "", raw)
            raw = re.sub(r",\s*([}\]])", r"\1", raw)
            mapping_data = json.loads(raw)
            use_canonical_mapping = True
        else:
            with open(simple_mapping_file, "r", encoding="utf-8") as f:
                mapping_data = json.load(f)

        samples: List[Dict] = []
        per_category = mapping_data.get("per_category", {})

        for category, category_data in per_category.items():
            if use_canonical_mapping:
                canonical_to_labels = category_data
                partname_to_labels: Dict[str, Set[str]] = {}
                label_to_partname: Dict[str, str] = {}
                for canonical_name, labels in canonical_to_labels.items():
                    normalized = self._normalize_term(canonical_name)
                    labels_set = {label for label in labels if isinstance(label, str)}
                    if not labels_set:
                        continue
                    partname_to_labels.setdefault(normalized, set()).update(labels_set)
                    # 仅用于兼容统计/调试，若一对多冲突时保留首个即可。
                    for label in labels_set:
                        label_to_partname.setdefault(label, canonical_name)
                self._partname_to_labels[category] = partname_to_labels
                self._label_to_partname[category] = label_to_partname
            else:
                label_to_partname = category_data.get("label_to_partname", {})
                self._label_to_partname[category] = label_to_partname
                self._partname_to_labels[category] = {}
                for label_name, part_name in label_to_partname.items():
                    normalized = self._normalize_term(part_name)
                    self._partname_to_labels[category].setdefault(normalized, set()).add(label_name)

        split_file = self.dataset_dir / "split.txt"
        current_category: Optional[str] = None

        with open(split_file, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("Category "):
                    current_category = line.split("Category ", 1)[1].strip()
                    continue
                if line.startswith("Training split:") or line.startswith("Test split:"):
                    continue
                if current_category is None:
                    continue

                model_id = line
                self._category_by_model[model_id] = current_category
                samples.append(
                    {
                        "model_id": model_id,
                        "category": current_category,
                        "complexity_level": "all",
                        "model_dir": current_category,
                        "mesh_file": f"{model_id}.off",
                        "label_file": f"{model_id}_labels.txt",
                    }
                )

        return samples

    def _normalize_term(self, term: str) -> str:
        # 统一词项格式：空格短语 -> 下划线短语（如 "airplane body" -> "airplane_body"）
        normalized = re.sub(r"\s+", "_", (term or "").strip().lower().replace("-", "_"))
        normalized = re.sub(r"_+", "_", normalized).strip("_")
        return normalized

    def _load_labels(self, model_id: str) -> List[str]:
        if model_id in self._labels_by_model:
            return self._labels_by_model[model_id]

        category = self._category_by_model.get(model_id)
        if category is None:
            return []

        label_file = self.dataset_dir / category / f"{model_id}_labels.txt"
        if not label_file.exists():
            return []

        with open(label_file, "r", encoding="utf-8") as f:
            raw_lines = [line.strip() for line in f if line.strip()]

        # ShapeNet 标签文件至少存在两种格式：
        # 1. 每行一个 face 的标签名
        # 2. 交替行：标签名 / 属于该标签的 face id 列表
        #
        # 这里统一解析成：
        # - labels: 逐 face 的标签列表（如果能恢复）
        # - face_indices_by_label: 每个标签对应的 face 集合
        face_indices_by_label: Dict[str, Set[int]] = {}
        labels: List[str] = []

        looks_like_grouped_format = (
            len(raw_lines) >= 2
            and any(" " in line for line in raw_lines[1::2])
        )

        if looks_like_grouped_format:
            min_face_idx = None
            max_face_idx = -1
            parsed_pairs = 0
            grouped_face_ids: Dict[str, Set[int]] = {}
            for i in range(0, len(raw_lines) - 1, 2):
                label_name = raw_lines[i]
                face_line = raw_lines[i + 1]
                try:
                    face_ids = {int(token) for token in face_line.split() if token}
                except ValueError:
                    face_indices_by_label = {}
                    break

                if not face_ids:
                    continue

                grouped_face_ids[label_name] = face_ids
                current_min = min(face_ids)
                min_face_idx = current_min if min_face_idx is None else min(min_face_idx, current_min)
                max_face_idx = max(max_face_idx, max(face_ids))
                parsed_pairs += 1

            # grouped 格式常见为 1-based face id，这里统一转成 0-based
            if grouped_face_ids and parsed_pairs > 0:
                if min_face_idx == 1:
                    face_indices_by_label = {
                        label_name: {face_idx - 1 for face_idx in face_ids if face_idx > 0}
                        for label_name, face_ids in grouped_face_ids.items()
                    }
                else:
                    face_indices_by_label = grouped_face_ids
                    max_face_idx = max(
                        max(face_ids) for face_ids in face_indices_by_label.values() if face_ids
                    )

            if face_indices_by_label and parsed_pairs > 0 and max_face_idx >= 0:
                max_face_idx = max(
                    max(face_ids) for face_ids in face_indices_by_label.values() if face_ids
                )
                labels = [""] * (max_face_idx + 1)
                for label_name, face_ids in face_indices_by_label.items():
                    for face_idx in face_ids:
                        if 0 <= face_idx < len(labels):
                            labels[face_idx] = label_name
            else:
                labels = raw_lines
        else:
            labels = raw_lines
            for face_idx, label_name in enumerate(labels):
                face_indices_by_label.setdefault(label_name, set()).add(face_idx)

        self._labels_by_model[model_id] = labels
        self._face_indices_by_label_by_model[model_id] = face_indices_by_label
        return labels

    def _get_face_indices_by_label(self, model_id: str) -> Dict[str, Set[int]]:
        if model_id not in self._face_indices_by_label_by_model:
            self._load_labels(model_id)
        return self._face_indices_by_label_by_model.get(model_id, {})

    def get_ground_truth(self, model_id: str, query_term: str) -> Set[int]:
        category = self._category_by_model.get(model_id)
        if category is None:
            return set()

        normalized_query = self._normalize_term(query_term)
        label_names = self._partname_to_labels.get(category, {}).get(normalized_query, set())
        if not label_names:
            return set()

        face_indices_by_label = self._get_face_indices_by_label(model_id)
        if face_indices_by_label:
            gt_faces: Set[int] = set()
            for label_name in label_names:
                gt_faces.update(face_indices_by_label.get(label_name, set()))
            return gt_faces

        labels = self._load_labels(model_id)
        if not labels:
            return set()

        return {face_idx for face_idx, face_label in enumerate(labels) if face_label in label_names}

    def get_tag_vocabulary(self, model_id: str) -> List[str]:
        category = self._category_by_model.get(model_id)
        if category is None:
            return []
        return sorted(self._partname_to_labels.get(category, {}).keys())

    def get_all_vocabulary(self, model_id: str) -> List[str]:
        # ShapeNet 这里暂时等同于 tag vocabulary。
        return self.get_tag_vocabulary(model_id)

    def get_mesh_path(self, model_id: str) -> Optional[Path]:
        category = self._category_by_model.get(model_id)
        if category is None:
            return None
        mesh_path = self.dataset_dir / category / f"{model_id}.off"
        return mesh_path if mesh_path.exists() else None


class OpenVocabularyEvaluator:
    """ShapeNet 基础指标评估器。"""

    def __init__(self, dataset_dir: str):
        self.dataset = OpenVocabularyDataset(dataset_dir)

    def evaluate_single(self, model_id: str, query_term: str, predicted_faces: Set[int]) -> Dict:
        ground_truth = self.dataset.get_ground_truth(model_id, query_term)

        if not ground_truth:
            metrics = {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "iou": 0.0,
                "semantic_similarity": 1.0 if not predicted_faces else 0.0,
                "hierarchical_match": 0.0,
            }
        else:
            intersection = predicted_faces & ground_truth
            union = predicted_faces | ground_truth
            precision = len(intersection) / len(predicted_faces) if predicted_faces else 0.0
            recall = len(intersection) / len(ground_truth) if ground_truth else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            iou = len(intersection) / len(union) if union else 0.0
            metrics = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "iou": iou,
                "semantic_similarity": 1.0,
                "hierarchical_match": 1.0 if intersection else 0.0,
            }

        return {
            "model_id": model_id,
            "query_term": query_term,
            "metrics": metrics,
            "ground_truth_count": len(ground_truth),
            "predicted_count": len(predicted_faces),
            "intersection_count": len(predicted_faces & ground_truth),
        }
