#!/usr/bin/env python3
"""
PartNet v0.3.1 数据集访问API（本地版本）

支持 face_to_obj + obj_to_part 格式的数据集
"""

import json
import os
from typing import Dict, List, Optional, Set


class PartNetV031Dataset:
    """PartNet v0.3.1 数据集访问类（支持 face_to_obj + obj_to_part 格式）"""
    
    def __init__(self, dataset_dir: str):
        """
        初始化数据集
        
        Args:
            dataset_dir: 数据集根目录路径
        """
        self.dataset_dir = dataset_dir
        self._data_cache: Dict[str, Dict] = {}
    
    def _normalize_term(self, term: str) -> str:
        """标准化查询词"""
        return (term or "").strip().lower().replace("_", " ")
    
    def _load_model_data(self, model_id: str) -> Optional[Dict]:
        """加载模型数据（带缓存）- 支持两种格式"""
        if model_id in self._data_cache:
            return self._data_cache[model_id]
        
        model_dir = os.path.join(self.dataset_dir, "models", model_id)
        
        # 优先尝试新格式 (face_to_words_v031.json)
        model_file = os.path.join(model_dir, "face_to_words_v031.json")
        if os.path.exists(model_file):
            with open(model_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._data_cache[model_id] = data
            return data
        
        # 回退到旧格式 (face_to_obj.json + obj_to_part.json)
        face_to_obj_file = os.path.join(model_dir, "face_to_obj.json")
        obj_to_part_file = os.path.join(model_dir, "obj_to_part.json")
        
        if os.path.exists(face_to_obj_file) and os.path.exists(obj_to_part_file):
            with open(face_to_obj_file, "r", encoding="utf-8") as f:
                face_to_obj = json.load(f)
            with open(obj_to_part_file, "r", encoding="utf-8") as f:
                obj_to_part = json.load(f)
            
            # 构建 atoms: {part_text: [face_ids]}
            atoms = {}
            word_index = {}
            
            for face_id_str, obj_name in face_to_obj.items():
                face_id = int(face_id_str)
                part_info = obj_to_part.get(obj_name, {})
                part_text = part_info.get("text", "unknown")
                part_name = part_info.get("name", part_text)
                part_path = part_info.get("path", "")
                
                # 添加到 atoms
                if part_text not in atoms:
                    atoms[part_text] = []
                atoms[part_text].append(face_id)
                
                # 构建 word_index（支持多种查询形式）
                normalized_text = self._normalize_term(part_text)
                normalized_name = self._normalize_term(part_name)
                
                if normalized_text not in word_index:
                    word_index[normalized_text] = f"atom:{part_text}"
                if normalized_name not in word_index:
                    word_index[normalized_name] = f"atom:{part_text}"
                
                # 添加路径中的各级名称
                if part_path:
                    for path_part in part_path.split("::"):
                        normalized_path = self._normalize_term(path_part)
                        if normalized_path not in word_index:
                            word_index[normalized_path] = f"atom:{part_text}"
            
            data = {
                "atoms": atoms,
                "word_index": word_index,
                "meta": {
                    "model_id": model_id,
                    "version": "v0.3.1-compat"
                }
            }
            
            self._data_cache[model_id] = data
            return data
        
        return None
    
    def resolve(self, model_id: str, query: str) -> List[int]:
        """
        核心方法：输入文本 -> 输出 Face ID 列表
        
        Args:
            model_id: 模型ID
            query: 查询词（支持原始标签）
            
        Returns:
            Face ID 列表（排序后的唯一列表）
        """
        data = self._load_model_data(model_id)
        if not data:
            return []
        
        query_normalized = self._normalize_term(query)
        
        # 查索引
        word_index = data.get("word_index", {})
        pointer = word_index.get(query_normalized)
        
        # 尝试模糊匹配（部分匹配）
        if not pointer:
            for term, ptr in word_index.items():
                if query_normalized in term or term in query_normalized:
                    pointer = ptr
                    break
        
        if not pointer:
            return []  # 未知词汇
        
        # 解析 pointer
        parts = pointer.split(":", 1)
        if len(parts) != 2:
            return []
        
        p_type, p_key = parts
        
        # 只支持 atoms
        if p_type == "atom":
            atoms = data.get("atoms", {})
            face_ids = atoms.get(p_key, [])
            return sorted(list(set(face_ids)))
        
        return []
    
    def get_semantics(self, model_id: str, query: str) -> Optional[Dict]:
        """查询该词对应的语义描述"""
        data = self._load_model_data(model_id)
        if not data:
            return None
        
        query_normalized = self._normalize_term(query)
        word_index = data.get("word_index", {})
        pointer = word_index.get(query_normalized)
        
        if not pointer:
            for term, ptr in word_index.items():
                if query_normalized in term or term in query_normalized:
                    pointer = ptr
                    break
        
        if not pointer:
            return None
        
        parts = pointer.split(":", 1)
        if len(parts) != 2:
            return None
        
        p_type, p_key = parts
        semantics = data.get("semantics", {})
        return semantics.get(p_key, {"standard": p_key})
    
    def get_atoms(self, model_id: str) -> Dict[str, List[int]]:
        """获取模型的所有 atoms"""
        data = self._load_model_data(model_id)
        if not data:
            return {}
        return data.get("atoms", {})
    
    def get_all_vocabulary(self, model_id: str) -> List[str]:
        """获取模型的所有词汇（用于查询）"""
        data = self._load_model_data(model_id)
        if not data:
            return []
        
        word_index = data.get("word_index", {})
        return sorted(list(word_index.keys()))
    
    def get_model_info(self, model_id: str) -> Optional[Dict]:
        """获取模型元数据"""
        data = self._load_model_data(model_id)
        if not data:
            return None
        
        meta = data.get("meta", {})
        atoms = data.get("atoms", {})
        
        total_faces = sum(len(face_ids) for face_ids in atoms.values())
        
        return {
            "version": meta.get("version", "v0.3.1"),
            "model_id": meta.get("model_id", model_id),
            "category": meta.get("category", "Unknown"),
            "num_atoms": len(atoms),
            "total_faces": total_faces
        }
    
    def clear_cache(self):
        """清空缓存"""
        self._data_cache.clear()


if __name__ == "__main__":
    # 测试
    dataset_dir = "/home/pjh/dataset/PartNet/test_dataset_v0.3.1"
    dataset = PartNetV031Dataset(dataset_dir)
    
    model_id = "10094"
    vocab = dataset.get_all_vocabulary(model_id)
    print(f"模型 {model_id} 词汇数: {len(vocab)}")
    print(f"词汇列表: {vocab[:10]}")
    
    if vocab:
        query = vocab[0]
        face_ids = dataset.resolve(model_id, query)
        print(f"查询 '{query}': 找到 {len(face_ids)} 个面片")

