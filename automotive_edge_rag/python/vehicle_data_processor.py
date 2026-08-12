#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import pickle
import numpy as np
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class VehicleDataProcessor:
    """离线知识库构建器：把车辆手册文本处理成 RAG 检索用的向量库。

    学习时重点看这一条链路：
    原始手册文本 -> 按章节/小节切成片段 -> 生成 embedding -> 保存到 vector_db。
    """
    
    def __init__(self, model_name):
        # model_name 是本地 SentenceTransformer 模型路径，只用于把文本编码成向量。
        # 真正的回答生成由后面的 DeepSeek/RKLLM 模块负责。
        self.model_name = model_name
        self.model = None
        self.embeddings = None
        self.texts = []
        self.metadata = []
        
        # vector_db 是运行时检索要加载的核心目录；processed_data 当前更多是预留目录。
        os.makedirs("vector_db", exist_ok=True)
        os.makedirs("processed_data", exist_ok=True)
        
    def load_model(self):
        # 加载句向量模型，后续 generate_embeddings 会用它批量编码知识片段。
        try:
            logger.info(f"正在加载模型: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            logger.info("模型加载成功")
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise
    
    def load_vehicle_data(self, file_path: str) -> List[Dict[str, Any]]:
        # 读取车辆手册原始文本，并按标题结构解析成知识片段。
        logger.info(f"正在加载数据文件: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        sections = self._parse_vehicle_manual(content)
        return sections
    
    def _parse_vehicle_manual(self, content: str) -> List[Dict[str, Any]]:
        # 这里决定“知识库片段”如何形成：
        # "## " 表示一级章节，"### " 表示子章节，标题下的正文会被合并为一个检索单元。
        sections = []
        lines = content.split('\n')
        
        current_section = None
        current_subsection = None
        current_content = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            if line.startswith('## '):
                # 进入新章节前，先保存上一个章节已累计的正文。
                if current_section:
                    sections.append({
                        'section': current_section,
                        'subsection': current_subsection,
                        'content': '\n'.join(current_content),
                        'type': 'section'
                    })
                
                current_section = line[3:]
                current_subsection = None
                current_content = []
                
            # 检测子标题 (###)
            elif line.startswith('### '):
                # 进入新子章节前，先保存上一个子章节已累计的正文。
                if current_subsection and current_content:
                    sections.append({
                        'section': current_section,
                        'subsection': current_subsection,
                        'content': '\n'.join(current_content),
                        'type': 'subsection'
                    })
                
                current_subsection = line[4:]
                current_content = []
                
            else:
                current_content.append(line)
        
        if current_section and current_content:
            # 文件遍历结束后，把最后一个章节/子章节也写入片段列表。
            sections.append({
                'section': current_section,
                'subsection': current_subsection,
                'content': '\n'.join(current_content),
                'type': 'subsection' if current_subsection else 'section'
            })
        
        logger.info(f"解析完成，共生成 {len(sections)} 个文本片段")
        return sections
    
    def prepare_texts_for_embedding(self, data: List[Dict[str, Any]]) -> Tuple[List[str], List[Dict[str, Any]]]:
        # 把 section、subsection 和正文拼成完整文本，同时保留章节元数据。
        # 检索命中后，metadata 可用于说明答案来自哪个手册章节。
        texts = []
        metadata = []
        
        for i, item in enumerate(data):
            text_parts = []
            if item['section']:
                text_parts.append(f"章节: {item['section']}")
            if item['subsection']:
                text_parts.append(f"子章节: {item['subsection']}")
            if item['content']:
                text_parts.append(item['content'])
            
            text = " | ".join(text_parts)
            texts.append(text)
            
            meta = {
                'id': i,
                'section': item['section'],
                'subsection': item['subsection'],
                'type': item['type'],
                'content_length': len(item['content'])
            }
            metadata.append(meta)
        
        return texts, metadata
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        # 对所有知识片段生成向量。在线查询时会比较“问题向量”和这些片段向量的余弦相似度。
        if self.model is None:
            self.load_model()
        
        logger.info(f"正在为 {len(texts)} 个文本生成向量...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        logger.info(f"向量生成完成，形状: {embeddings.shape}")
        
        return embeddings
    
    def save_vector_database(self, embeddings: np.ndarray, texts: List[str], metadata: List[Dict[str, Any]]):
        # 保存离线构建结果。系统运行时直接加载这些文件，不需要每次重新解析车辆手册。
        # 保存向量数据
        vector_file = "vector_db/vehicle_embeddings.npy"
        np.save(vector_file, embeddings)
        logger.info(f"向量数据已保存到: {vector_file}")
        
        # 保存文本和元数据
        data_file = "vector_db/vehicle_data.pkl"
        data = {
            'texts': texts,
            'metadata': metadata,
            'model_name': self.model_name
        }
        with open(data_file, 'wb') as f:
            pickle.dump(data, f)
        logger.info(f"文本和元数据已保存到: {data_file}")
        
        json_file = "vector_db/vehicle_data.json"
        json_data = {
            'texts': texts,
            'metadata': metadata,
            'model_name': self.model_name,
            'embedding_shape': embeddings.shape
        }
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        logger.info(f"JSON格式数据已保存到: {json_file}")
    
    def create_search_index(self, embeddings: np.ndarray, texts: List[str], metadata: List[Dict[str, Any]]):
        # 保存统计/调试用的相似度矩阵和索引信息。
        # 当前检索主流程仍是在 vehicle_vector_search.py 中实时计算“query vs 文档片段”的相似度。

        # 计算向量相似度矩阵（可选，用于快速检索）
        similarity_matrix = cosine_similarity(embeddings)
        
        # 保存相似度矩阵
        similarity_file = "vector_db/similarity_matrix.npy"
        np.save(similarity_file, similarity_matrix)
        logger.info(f"相似度矩阵已保存到: {similarity_file}")
        
        # 创建索引信息
        index_info = {
            'total_documents': len(texts),
            'embedding_dimension': embeddings.shape[1],
            'model_name': self.model_name,
            'created_at': str(np.datetime64('now'))
        }
        
        index_file = "vector_db/index_info.json"
        with open(index_file, 'w', encoding='utf-8') as f:
            json.dump(index_info, f, ensure_ascii=False, indent=2)
        logger.info(f"索引信息已保存到: {index_file}")
    
    def process_vehicle_data(self, input_file: str):
        # 离线知识库构建总入口：加载手册、整理文本、生成向量、保存向量库。
        logger.info("开始处理车载数据...")
        
        # 1. 加载数据
        data = self.load_vehicle_data(input_file)
        
        # 2. 准备文本
        texts, metadata = self.prepare_texts_for_embedding(data)
        
        # 3. 生成向量
        embeddings = self.generate_embeddings(texts)
        
        # 4. 保存向量数据库
        self.save_vector_database(embeddings, texts, metadata)
        
        # 5. 创建搜索索引
        self.create_search_index(embeddings, texts, metadata)
        
        logger.info("车载数据处理完成！")
        
        # 输出统计信息
        logger.info(f"处理统计:")
        logger.info(f"  - 文本片段数量: {len(texts)}")
        logger.info(f"  - 向量维度: {embeddings.shape[1]}")
        logger.info(f"  - 章节数量: {len(set(m['section'] for m in metadata if m['section']))}")
        logger.info(f"  - 子章节数量: {len(set(m['subsection'] for m in metadata if m['subsection']))}")


def main():
    """主函数"""
    # 创建处理器
    processor = VehicleDataProcessor()
    
    # 处理数据
    input_file = "vehicle_manual_data.txt"
    processor.process_vehicle_data(input_file)


if __name__ == "__main__":
    main() 
