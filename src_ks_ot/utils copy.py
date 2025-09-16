from collections import Counter
import os
import subprocess
import pickle
import logging
import time
import random
from sklearn.cluster import KMeans
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from transformers import AutoTokenizer
import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import scipy
from datetime import timedelta
from sklearn.manifold import TSNE
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
import math,json

from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
import numpy as np
# 在文件末尾添加以下函数

from collections import Counter
import numpy as np

def pairwise_distance_broadcast(X, Y=None):
    '''
    Input:
        X:= (m,d), 
        Y:= (n,d), optional. 
    Description:
        Calculate pair-wise distance between X and Y.
        If Y is None, then calculate the pair-wise distance between X.
    Return:
        dis_matrix:= (m,n). If Y is None, then the shape is (m,m).
    '''
    if Y is None:
        Y = X
    
    # Expand the dimension for broadcast
    # X_expanded = X.unsqueeze(1) # Shape (m,1,d)
    # Y_expanded = Y.unsqueeze(0) # Shape (1,n,d)
    # Using None to expand the dimension, shape is then (m,1,d)
    # b is (n,d), then C is (m,n,d)
    C = X[:,None,:] - Y 

    # Calculate the Euclidean distance
    # dist_matrix = torch.sqrt(torch.sum((X_expanded - Y_expanded) ** 2, dim=2)) # (m,n)
    dist_matrix = torch.sqrt(torch.sum(C * C, dim=-1))
    return dist_matrix

def pairwise_cross_entropy(prob_x, prob_y=None):
    '''
    Input:
        prob_x:= (m,d)
        prob_y:= (n,d), optional
    Description: 
        Calculate the cross entropy of the two distributions.
            H(a,b) = \sum_{x}p(x)* log(1/q(x))
    Return:
        pairwise_ce = (m,n)
    '''
    if prob_y is None:
        prob_y = prob_x
    log_prob_y = torch.log(prob_y)

    # C is (m,n,d), log_prob_y is (n,d)
    C = prob_x[:,None,:] * log_prob_y

    pairwise_ce = -torch.sum(C,dim=-1)
    return pairwise_ce

def hybrid_memory_strategy(iteration, new_embeddings, new_labels, trainer, total_memory=100):
    """
    优化的混合记忆策略：动态平衡历史样本和新样本
    
    Args:
        iteration: 当前迭代轮数
        new_embeddings: 新选择的样本序列（已经是精确需要的数量）
        new_labels: 新选择的标签序列（已经是精确需要的数量）
        trainer: 训练器对象
        total_memory: 总存储容量
    
    Returns:
        最终存储的样本数量
    """
    if iteration == 0:
        # 第一轮：直接存储，但不超过容量限制
        selected_embeddings = new_embeddings[:total_memory] if len(new_embeddings) > total_memory else new_embeddings
        selected_labels = new_labels[:total_memory] if len(new_labels) > total_memory else new_labels
        
        trainer.dynamic_embedding = selected_embeddings
        trainer.dynamic_label = selected_labels
        trainer.sample_importance = [1.0] * len(selected_embeddings)
        trainer.sample_timestamps = [iteration] * len(selected_embeddings)
        
        print(f"第1轮: 初始化存储 {len(selected_embeddings)} 个样本 (容量限制: {total_memory})")
        return len(selected_embeddings)
        
    else:
        # 后续轮次：严格按照容量分配
        
        # 1. 计算分配数量（与主文件保持一致）
        history_ratio = max(0.2, 0.7 - (iteration - 1) * 0.1)
        history_num = int(total_memory * history_ratio)
        new_num = total_memory - history_num  # 确保总和等于total_memory
        
        # 基于遗忘风险进行微调
        avg_forgetting_risk = compute_average_forgetting_risk(trainer)
        if avg_forgetting_risk > 1.5:
            # 遗忘风险高，增加历史样本比例
            adjust_history = min(int(total_memory * 0.05), new_num - 10)  # 最多调整5%，但保证新样本至少10个
            history_num = min(total_memory - 10, history_num + adjust_history)
            new_num = total_memory - history_num
        
        print(f"第{iteration+1}轮混合策略: 总容量{total_memory}, 历史{history_num} + 新{new_num} = {history_num + new_num} (遗忘风险:{avg_forgetting_risk:.3f})")
        
        # 2. 从历史样本中选择
        if len(trainer.dynamic_embedding) > 0:
            selected_history_indices = importance_based_reselection(
                trainer.dynamic_embedding, 
                trainer.dynamic_label,
                trainer.sample_importance,
                history_num,  # 严格限制历史样本数量
                iteration,
                trainer
            )
            
            selected_history_embeddings = [trainer.dynamic_embedding[i] for i in selected_history_indices]
            selected_history_labels = [trainer.dynamic_label[i] for i in selected_history_indices]
            selected_history_importance = [trainer.sample_importance[i] for i in selected_history_indices]
            selected_history_timestamps = [trainer.sample_timestamps[i] for i in selected_history_indices] if hasattr(trainer, 'sample_timestamps') else [0] * len(selected_history_indices)
        else:
            selected_history_embeddings = []
            selected_history_labels = []
            selected_history_importance = []
            selected_history_timestamps = []
        
        # 3. 从新样本中选择（严格限制数量）
        selected_new_embeddings = new_embeddings[:new_num] if len(new_embeddings) > new_num else new_embeddings
        selected_new_labels = new_labels[:new_num] if len(new_labels) > new_num else new_labels
        new_importance = [1.0] * len(selected_new_embeddings)
        new_timestamps = [iteration] * len(selected_new_embeddings)
        
        # 4. 合并样本（确保总数不超过容量）
        trainer.dynamic_embedding = selected_history_embeddings + selected_new_embeddings
        trainer.dynamic_label = selected_history_labels + selected_new_labels
        trainer.sample_importance = selected_history_importance + new_importance
        trainer.sample_timestamps = selected_history_timestamps + new_timestamps
        
        # 5. 最终检查：如果仍然超过容量，截断到容量限制
        if len(trainer.dynamic_embedding) > total_memory:
            print(f"警告：样本数量 {len(trainer.dynamic_embedding)} 超过容量 {total_memory}，截断到容量限制")
            trainer.dynamic_embedding = trainer.dynamic_embedding[:total_memory]
            trainer.dynamic_label = trainer.dynamic_label[:total_memory]
            trainer.sample_importance = trainer.sample_importance[:total_memory]
            trainer.sample_timestamps = trainer.sample_timestamps[:total_memory]
        
        actual_total = len(trainer.dynamic_embedding)
        actual_history = len(selected_history_embeddings)
        actual_new = len(selected_new_embeddings)
        
        print(f"最终存储: 历史{actual_history}个 + 新{actual_new}个 = {actual_total}个 (容量限制: {total_memory})")
        
        return len(trainer.dynamic_embedding)

def importance_based_reselection(history_embeddings, history_labels, current_importance, 
                               target_num, iteration, trainer=None):
    """
    基于多维度重要性重新选择历史样本
    
    Args:
        history_embeddings: 历史样本序列
        history_labels: 历史标签序列  
        current_importance: 当前重要性分数
        target_num: 目标选择数量
        iteration: 当前迭代轮数
        trainer: 训练器对象（可选，用于获取时间戳）
    
    Returns:
        选中的历史样本索引列表
    """
    if len(history_embeddings) <= target_num:
        return list(range(len(history_embeddings)))
    
    # 1. 统计历史标签分布（用于计算稀有性）
    label_counts = Counter()
    all_labels = []
    for labels in history_labels:
        for label in labels:
            if label != 0 and label != -100:  # 排除O和padding
                label_counts[label] += 1
                all_labels.append(label)

    # 2. 时间衰减因子：越早的样本重要性衰减
    time_decay_factor = 0.9 ** (iteration - 1)

    # 3. 为每个历史样本计算综合重要性分数
    sample_scores = []
    for i, (embedding, labels) in enumerate(zip(history_embeddings, history_labels)):
        
        # a) 当前重要性（基础分数）
        current_score = current_importance[i]
        
        # a2) 获取样本时间戳进行更精确的时间衰减
        if hasattr(trainer, 'sample_timestamps') and i < len(trainer.sample_timestamps):
            sample_age = iteration - trainer.sample_timestamps[i]
            age_decay = 0.92 ** sample_age  # 年龄衰减，老样本逐渐降权
        else:
            age_decay = time_decay_factor
        
        # b) 类别稀有性加权：稀有类别更重要
        rarity_score = 0
        valid_labels = [l for l in labels if l != 0 and l != -100]
        if valid_labels:
            for label in set(valid_labels):  # 去重
                # 稀有度 = 1 / (该标签出现次数 + 1)
                rarity_score += 1.0 / (label_counts[label] + 1)
            rarity_score /= len(set(valid_labels))  # 平均稀有性
        else:
            rarity_score = 0.1  # 默认最低稀有性
        
        # c) 时间衰减分数
        time_score = current_score * age_decay
        
        # d) 多样性奖励（避免过度选择相似样本）
        diversity_bonus = 1.0
        if i > 0:
            # 简单的多样性检查：避免连续选择相同长度的序列
            prev_length = len([l for l in history_labels[i-1] if l != -100])
            curr_length = len([l for l in labels if l != -100])
            if abs(prev_length - curr_length) > 3:  # 长度差异较大给予奖励
                diversity_bonus = 1.05
        
        # e) 综合评分（动态权重调整）
        # 早期更重视稀有性，后期更重视重要性保持
        rarity_weight = max(0.3, 0.6 - 0.03 * iteration)
        importance_weight = min(0.7, 0.4 + 0.03 * iteration)
        
        final_score = (
            importance_weight * time_score + 
            rarity_weight * rarity_score * diversity_bonus
        )
        sample_scores.append((i, final_score))

    # 4. 智能选择策略：保证类别平衡
    sample_scores.sort(key=lambda x: x[1], reverse=True)
    
    # 优先保证每个类别至少有一些代表样本
    selected_indices = []
    label_selected_count = {}
    unique_labels = set(all_labels) if all_labels else set()
    
    # 第一轮：为每个类别选择最重要的样本
    min_per_class = max(1, target_num // max(len(unique_labels), 1)) if unique_labels else 1
    
    for idx, score in sample_scores:
        if len(selected_indices) >= target_num:
            break
            
        labels = history_labels[idx]
        valid_labels = [l for l in labels if l != 0 and l != -100]
        
        # 检查是否为稀有类别且还未充分选择
        should_select = False
        for label in set(valid_labels):
            if label_selected_count.get(label, 0) < min_per_class:
                should_select = True
                break
        
        if should_select or len(selected_indices) < target_num * 0.7:  # 保证70%配额用于类别平衡
            selected_indices.append(idx)
            for label in set(valid_labels):
                label_selected_count[label] = label_selected_count.get(label, 0) + 1
    
    # 第二轮：按分数填满剩余名额
    for idx, score in sample_scores:
        if len(selected_indices) >= target_num:
            break
        if idx not in selected_indices:
            selected_indices.append(idx)

    # 5. 更新被选中样本的重要性（奖励机制）
    for idx in selected_indices:
        current_importance[idx] *= 1.05  # 被选中的样本重要性提升5%
        current_importance[idx] *= 1.1  # 被选中的样本重要性提升10%
    
    return selected_indices

def compute_sample_difficulty(trainer, sample_embeddings, sample_labels):
    """
    基于模型预测困难度计算样本重要性
    
    Args:
        trainer: 训练器对象
        sample_embeddings: 样本序列
        sample_labels: 样本标签序列
    
    Returns:
        困难度分数列表
    """
    trainer.model.eval()
    difficulties = []
    
    with torch.no_grad():
        for emb, labels in zip(sample_embeddings, sample_labels):
            try:
                # 将样本转换为tensor并添加batch维度
                if isinstance(emb, list):
                    emb_tensor = torch.tensor(emb).unsqueeze(0).cuda()
                else:
                    emb_tensor = torch.tensor(emb).unsqueeze(0).cuda()
                
                # 前向传播获取logits
                trainer.batch_forward(emb_tensor)
                logits = trainer.logits.squeeze(0)  # 移除batch维度
                
                # 计算预测概率
                probs = F.softmax(logits, dim=-1)
                
                # 计算预测熵作为不确定性度量
                entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
                avg_entropy = torch.mean(entropy).item()
                
                # 计算预测损失作为困难度
                labels_tensor = torch.tensor(labels).cuda()
                valid_mask = (labels_tensor != -100) & (labels_tensor != 0)
                
                if valid_mask.any():
                    ce_loss = F.cross_entropy(logits[valid_mask], labels_tensor[valid_mask], reduction='mean')
                    difficulty = 0.6 * ce_loss.item() + 0.4 * avg_entropy
                else:
                    difficulty = avg_entropy
                
                difficulties.append(difficulty)
                
            except Exception as e:
                # 如果计算失败，使用默认困难度
                difficulties.append(1.0)
    
    trainer.model.train()
    return difficulties

def compute_prediction_uncertainty(trainer, features_list):
    """
    计算模型预测的不确定性
    
    Args:
        trainer: 训练器对象
        features_list: 特征列表
    
    Returns:
        不确定性分数列表
    """
    trainer.model.eval()
    uncertainties = []
    
    with torch.no_grad():
        for features in features_list:
            try:
                if isinstance(features, list):
                    features_tensor = torch.tensor(features).unsqueeze(0).cuda()
                else:
                    features_tensor = torch.tensor(features).unsqueeze(0).cuda()
                
                trainer.batch_forward(features_tensor)
                logits = trainer.logits.squeeze(0)
                
                # 计算预测概率
                probs = F.softmax(logits, dim=-1)
                
                # 使用熵作为不确定性度量
                entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
                max_entropy = torch.max(entropy).item()
                
                # 计算预测置信度的方差
                max_probs = torch.max(probs, dim=-1)[0]
                confidence_var = torch.var(max_probs).item()
                
                # 综合不确定性分数
                uncertainty = 0.7 * max_entropy + 0.3 * confidence_var
                uncertainties.append(uncertainty)
                
            except Exception as e:
                uncertainties.append(1.0)
    
    trainer.model.train()
    return uncertainties

def update_sample_importance(trainer):
    """
    基于模型预测、不确定性和遗忘衰减更新样本重要性
    
    Args:
        trainer: 训练器对象
    """
    if not hasattr(trainer, 'sample_importance') or len(trainer.dynamic_embedding) == 0:
        return
    
    print("基于模型预测更新样本重要性...")
    
    # 计算基于模型的困难度
    difficulties = compute_sample_difficulty(trainer, trainer.dynamic_embedding, trainer.dynamic_label)
    
    # 计算预测不确定性
    uncertainties = compute_prediction_uncertainty(trainer, trainer.dynamic_embedding)
    
    # 计算遗忘风险（基于上一轮与当前轮的预测变化）
    forgetting_scores = compute_forgetting_risk(trainer, trainer.dynamic_embedding, trainer.dynamic_label)
    
    # 计算错误分析分数
    error_scores = compute_error_analysis(trainer, trainer.dynamic_embedding, trainer.dynamic_label)
    
    # 更新重要性分数
    for i in range(len(trainer.sample_importance)):
        # 获取各项分数
        difficulty_score = difficulties[i] if i < len(difficulties) else 1.0
        uncertainty_score = uncertainties[i] if i < len(uncertainties) else 1.0
        forgetting_score = forgetting_scores[i] if i < len(forgetting_scores) else 1.0
        error_score = error_scores[i] if i < len(error_scores) else 1.0
        
        # 动态权重调整（根据训练轮次）
        epoch = getattr(trainer, 'current_epoch', 0)
        difficulty_weight = max(0.2, 0.5 - 0.01 * epoch)  # 初期重视困难度，后期减少
        uncertainty_weight = 0.3
        forgetting_weight = min(0.4, 0.2 + 0.005 * epoch)  # 后期更重视遗忘风险
        error_weight = 0.1
        
        # 综合计算新的重要性
        new_importance = (
            0.3 * trainer.sample_importance[i] +  # 保持历史重要性
            difficulty_weight * difficulty_score +
            uncertainty_weight * uncertainty_score +
            forgetting_weight * forgetting_score +
            error_weight * error_score
        )
        
        # 确保重要性在合理范围内，并应用遗忘衰减
        decay_factor = 0.95 if forgetting_score < 1.0 else 1.0
        trainer.sample_importance[i] = max(0.1, min(3.0, new_importance * decay_factor))

def get_detailed_statistics(dynamic_labels):
    """
    获取动态词典的详细统计信息
    
    Args:
        dynamic_labels: 动态词典中的标签序列
    
    Returns:
        统计信息字典
    """
    # 统计所有选中标签的数量
    all_selected_labels = []
    for label_seq in dynamic_labels:
        all_selected_labels.extend(label_seq)
    
    # 过滤掉padding标签(-100)和O标签(0)  
    valid_selected_labels = [lbl for lbl in all_selected_labels if lbl != -100 and lbl != 0]
    label_counts = Counter(valid_selected_labels)
    
    # 按标签统计每个实体类别的数量
    entity_counts = {}
    for label_id, count in label_counts.items():
        if label_id % 2 == 1:  # B-标签 (奇数)
            entity_type = f"B-entity{(label_id+1)//2}"
        else:  # I-标签 (偶数)
            entity_type = f"I-entity{label_id//2}"
        entity_counts[entity_type] = count
    
    return {
        'total_tokens': len(all_selected_labels),
        'valid_tokens': len(valid_selected_labels), 
        'entity_counts': entity_counts,
        'label_counts': dict(label_counts)
    }


def trim_padded_sequences_advanced(sentences, labels):
    trimmed_sentences = []
    trimmed_labels = []
    
    for sent, lbl in zip(sentences, labels):
        # 找到所有101和102的位置
        start_indices = [i for i, x in enumerate(sent) if x == 101]
        end_indices = [i for i, x in enumerate(sent) if x == 102]
        
        # 确保有配对的开始和结束标记
        if len(start_indices) > 0 and len(end_indices) > 0:
            start_idx = start_indices[0]
            # 找到第一个在start_idx之后的102
            end_idx = next((i for i in end_indices if i > start_idx), None)
            
            if end_idx is not None:
                trimmed_sent = sent[start_idx : end_idx + 1]
                trimmed_lbl = lbl[start_idx : end_idx + 1]
                
                trimmed_sentences.append(trimmed_sent)
                trimmed_labels.append(trimmed_lbl)
    
    return trimmed_sentences, trimmed_labels


# def get_density_based_sampling(features_2d, labels, target_labels, density_factor=0.1, n_clusters=10):
#     """
#     计算基于密度的采样点，只对指定标签进行采样，采用K-means聚类来避免过度重叠。
#     :param features_2d: 特征的二维数组（降维后的特征）
#     :param labels: 标签数组
#     :param target_labels: 要采样的目标标签列表
#     :param density_factor: 采样比例
#     :param n_clusters: K-means聚类数目
#     :return: 特殊点的mask矩阵
#     """
#     # 选择目标标签的样本
#     target_mask = np.isin(labels, target_labels)
#     target_features_2d = features_2d[target_mask]

#     #如果样本数量少就全部保留
#     if target_features_2d.shape[0] <= 200:
#         return target_mask
#     elif target_features_2d.shape[0] >= 1000:
#         density_factor = 0.1
#     else:
#         density_factor = (1000 - target_features_2d.shape[0]) / 900
        

#     # 使用K-means聚类将数据分成n_clusters簇
#     kmeans = KMeans(n_clusters=n_clusters, random_state=42)
#     cluster_labels = kmeans.fit_predict(target_features_2d)

#     # 存储每个簇的中心点
#     cluster_centers = kmeans.cluster_centers_
#     # 对于每个簇，计算该簇内所有点的密度（使用k-近邻的平均距离）
#     neighbors = NearestNeighbors(n_neighbors=20)
#     neighbors.fit(target_features_2d)
#     # 计算簇内每个点的密度
#     densities = []
#     for i in range(n_clusters):
#         cluster_points = target_features_2d[cluster_labels == i]
#         distances, indices = neighbors.kneighbors(cluster_points)
#         density = np.mean(distances, axis=1)
#         densities.append(density)
#     # 将密度较低的簇采样更多
#     # 计算每个簇的密度平均值，并按密度排序
#     average_density = [np.mean(density) for density in densities]
#     sorted_cluster_indices = np.argsort(average_density)
#     # 选择需要采样的簇
#     num_samples_per_cluster = int(len(target_features_2d) * density_factor / n_clusters)
#     selected_indices = []
#     # 从每个簇中选取一定数量的点
#     for cluster_idx in sorted_cluster_indices:
#         cluster_points = target_features_2d[cluster_labels == cluster_idx]
#         # 对簇内的点按密度排序
#         distances, indices = neighbors.kneighbors(cluster_points)
#         density = np.mean(distances, axis=1)
#         sorted_indices = np.argsort(density)
#         selected_indices.extend(sorted_indices[:num_samples_per_cluster])
#     # 创建一个mask矩阵，表示选中的样本
#     mask_matrix = np.zeros_like(labels, dtype=bool)
#     # 将选中的索引位置标记为True
#     original_indices = np.where(target_mask)[0][selected_indices]
#     mask_matrix[original_indices] = True
#     return mask_matrix

def kennardstonealgorithm(x_variables, k):
    """
    Kennard-Stone算法用于样本选择
    :param x_variables: 特征矩阵
    :param k: 需要选择的样本数量
    :return: 选中的样本索引和剩余样本索引
    """
    x_variables = np.array(x_variables)
    original_x = x_variables
    distance_to_average = ((x_variables - np.tile(x_variables.mean(axis=0), (x_variables.shape[0], 1))) ** 2).sum(axis=1)
    max_distance_sample_number = np.where(distance_to_average == np.max(distance_to_average))
    max_distance_sample_number = max_distance_sample_number[0][0]
    selected_sample_numbers = list()
    selected_sample_numbers.append(max_distance_sample_number)
    remaining_sample_numbers = np.arange(0, x_variables.shape[0], 1)
    x_variables = np.delete(x_variables, selected_sample_numbers, 0)
    remaining_sample_numbers = np.delete(remaining_sample_numbers, selected_sample_numbers, 0)
    for iteration in range(1, k):
        selected_samples = original_x[selected_sample_numbers, :]
        min_distance_to_selected_samples = list()
        for min_distance_calculation_number in range(0, x_variables.shape[0]):
            distance_to_selected_samples = ((selected_samples - np.tile(x_variables[min_distance_calculation_number, :],
                                                                        (selected_samples.shape[0], 1))) ** 2).sum(axis=1)
            min_distance_to_selected_samples.append(np.min(distance_to_selected_samples))
        max_distance_sample_number = np.where(
            min_distance_to_selected_samples == np.max(min_distance_to_selected_samples))
        max_distance_sample_number = max_distance_sample_number[0][0]
        selected_sample_numbers.append(remaining_sample_numbers[max_distance_sample_number])
        x_variables = np.delete(x_variables, max_distance_sample_number, 0)
        remaining_sample_numbers = np.delete(remaining_sample_numbers, max_distance_sample_number, 0)
 
    return selected_sample_numbers, remaining_sample_numbers

def get_kennard_stone_sampling(features_2d, labels, target_labels, target_num=100):
    """
    使用Kennard-Stone算法进行样本选择，为每个标签类别分别选择代表性样本
    :param features_2d: 特征的二维数组（降维后的特征）
    :param labels: 标签数组
    :param target_labels: 要采样的目标标签列表
    :param target_num: 目标采样数量
    :return: 特殊点的mask矩阵
    """
    # 选择目标标签的样本
    target_mask = np.isin(labels, target_labels)
    
    # 只根据B标签(奇数标签)数量进行选择决策
    odd_labels = [lbl for lbl in target_labels if lbl % 2 == 1]
    odd_mask = np.isin(labels, odd_labels)
    odd_features_2d = features_2d[odd_mask]
    
    # 如果B标签样本数量少就全部保留
    if odd_features_2d.shape[0] <= target_num:
        print(f"[KS采样] B标签样本总数({odd_features_2d.shape[0]}) <= 目标数量({target_num}), 全部保留")
        return target_mask
    
    # 计算每个标签应该选择的样本数量
    label_counts = {}
    for label in target_labels:
        label_mask = (labels == label)
        label_counts[label] = np.sum(label_mask)
    
    # 根据各标签的样本数量按比例分配选择数量
    total_samples = sum(label_counts.values())
    selected_mask = np.zeros_like(labels, dtype=bool)
    actual_selected = 0
    
    print(f"[KS采样] 目标选择{target_num}个样本，标签分布: {label_counts}")
    
    for label in target_labels:
        label_mask = (labels == label)
        label_features = features_2d[label_mask]
        
        if label_features.shape[0] == 0:
            continue
            
        # 计算该标签应该选择的样本数量（按比例分配）
        label_target_num = max(1, int(target_num * label_counts[label] / total_samples))
        actual_label_num = min(label_target_num, label_features.shape[0])
        
        if actual_label_num >= label_features.shape[0]:
            # 如果要选择的数量大于等于该标签的总数量，全部选择
            selected_mask[label_mask] = True
            actual_selected += label_features.shape[0]
            print(f"[KS采样] 标签{label}: 全选 {label_features.shape[0]} 个样本")
        else:
            # 使用Kennard-Stone算法为该标签选择代表性样本
            selected_indices, _ = kennardstonealgorithm(label_features, actual_label_num)
            
            # 将选中的索引映射回原始数组
            label_indices = np.where(label_mask)[0]
            original_selected_indices = label_indices[selected_indices]
            selected_mask[original_selected_indices] = True
            actual_selected += len(selected_indices)
            print(f"[KS采样] 标签{label}: 选择 {len(selected_indices)}/{label_features.shape[0]} 个样本")
    
    print(f"[KS采样] 实际选择了 {actual_selected} 个样本（目标: {target_num}）")
    
    # 如果选择的样本数量不足，尝试补充
    if actual_selected < target_num and actual_selected < total_samples:
        remaining_needed = min(target_num - actual_selected, total_samples - actual_selected)
        
        # 从未选中的样本中随机补充
        unselected_mask = target_mask & (~selected_mask)
        unselected_indices = np.where(unselected_mask)[0]
        
        if len(unselected_indices) > 0:
            supplement_num = min(remaining_needed, len(unselected_indices))
            supplement_indices = np.random.choice(unselected_indices, supplement_num, replace=False)
            selected_mask[supplement_indices] = True
            actual_selected += supplement_num
            print(f"[KS采样] 随机补充 {supplement_num} 个样本，最终选择 {actual_selected} 个样本")
    
    return selected_mask

def select_samples_by_density(features_2d, labels, target_labels, n_clusters=10, total_samples=200):
    """
    根据目标标签(target_labels)和样本的密度进行采样，稀疏区域选择更多样本，稠密区域选择较少样本。
    
    参数：
    features_2d (ndarray): 输入的数据（每行为一个样本，每列为一个特征）。
    labels (ndarray): 每个样本的标签。
    target_labels (list): 需要进行采样的标签列表。
    total_samples (int): 最终选择的样本总数（默认为200个）。
    
    返回：
    ndarray: 选中的样本索引。
    """
    # Step 1: 筛选出目标标签对应的样本
    target_samples_idx = np.isin(labels, target_labels)
    target_features = features_2d[target_samples_idx]
    target_labels_filtered = labels[target_samples_idx]
    
    # Step 2: 计算每个样本的密度，稀疏的地方更多选择
    nbrs = NearestNeighbors(n_neighbors=10)  # 每个样本找到10个邻居
    nbrs.fit(target_features)
    distances, indices = nbrs.kneighbors(target_features)

    # 密度是反映样本周围邻居的平均距离，距离越大表示密度越小
    density = np.mean(distances, axis=1)  # 计算每个样本的平均距离作为密度
    
    # Step 3: 根据标签分配每个标签对应的样本
    label_samples = {label: target_features[target_labels_filtered == label] for label in target_labels}
    label_densities = {label: density[target_labels_filtered == label] for label in target_labels}

    # Step 4: 计算每个标签应选择的样本数，按照密度的反比分配总样本数
    label_sample_counts = {}
    for label in target_labels:
        label_density = label_densities[label]
        total_density = np.sum(1 / (label_density + 1e-5))  # 稀疏度越大，密度的反比越大
        label_sample_counts[label] = total_density
    
    # 计算每个标签应该选择的样本数
    total_density = np.sum(list(label_sample_counts.values()))
    proportions = np.array(list(label_sample_counts.values())) / total_density
    samples_to_select_per_label = np.round(proportions * total_samples).astype(int)

    # Step 5: 从每个标签中选择样本，稀疏的地方多选
    selected_samples = []
    for label in target_labels:
        label_samples_idx = np.where(target_labels_filtered == label)[0]
        label_density_values = label_densities[label]
        
        # 按密度排序，密度小的（稀疏的）排在前面
        sorted_idx = np.argsort(label_density_values)
        
        # 选择对应数量的样本，优先选择稀疏区域的样本
        selected_samples.extend(label_samples_idx[sorted_idx[:samples_to_select_per_label[label]]])

    # 返回最终选中的样本索引
    return np.array(selected_samples)

def first_round_postprocessing(model, dataloader, output_dir, total_clusters=9,iter=0):
    """
    首轮训练后处理流程（根据特征聚类并过滤掉标签为-100的样本）
    :param model: 训练好的初始模型
    :param dataloader: 训练数据加载器
    :param output_dir: 输出目录
    :param total_clusters: 总簇数（设为9）
    """
    # 确保模型处于评估模式
    model.eval()
    os.makedirs(output_dir, exist_ok=True)

    # 特征收集阶段
    all_features = []
    with torch.no_grad():
        for batch in dataloader:
            inputs = batch[0].cuda()
            labels = batch[1].cpu().numpy()
            
            # 获取隐藏层特征
            features = model.forward_encoder(inputs)  # (batch, seq_len, hidden_dim)
            
            # 展平处理
            batch_size, seq_len, feat_dim = features.shape
            flattened_features = features.reshape(-1, feat_dim)
            flattened_labels = labels.reshape(-1)

            # 过滤掉标签为 -100 的样本
            valid_mask = (flattened_labels != -100)
            flattened_features = flattened_features[valid_mask]
            flattened_labels = flattened_labels[valid_mask]
            
            # 只收集标签为 0, 1, 2 的样本特征
            all_features.append(flattened_features)
    
    # 合并所有特征
    features = np.concatenate([f.cpu().numpy() for f in all_features])   # (n_samples, hidden_dim)

    # 执行K-means聚类（9簇）
    kmeans = KMeans(n_clusters=total_clusters, random_state=42)
    cluster_ids = kmeans.fit_predict(features)
    
    # 可视化准备
    tsne = TSNE(n_components=2, random_state=42)
    vis_features = tsne.fit_transform(features)

    # 创建可视化图
    plt.figure(figsize=(18, 6))
    
    # 子图1：聚类结果
    plt.subplot(131)
    scatter = plt.scatter(vis_features[:, 0], vis_features[:, 1], 
                         c=cluster_ids, cmap='tab20', alpha=0.6)
    plt.title("K-means Clustering")
    plt.colorbar(scatter, label="Cluster ID")
    iter = iter
    # 保存可视化结果
    plt.savefig(os.path.join(output_dir, f"{iter}.png"), dpi=150)
    plt.close()

    # 保存聚类中心
    cluster_centers = kmeans.cluster_centers_
    np.save(os.path.join(output_dir, "cluster_centers.npy"), cluster_centers)




# def first_round_postprocessing(model, dataloader, output_dir, total_clusters=9):
#     """
#     首轮训练后处理流程
#     :param model: 训练好的初始模型
#     :param dataloader: 训练数据加载器
#     :param output_dir: 输出目录
#     :param total_clusters: 总簇数（设为9）
#     """
#     # 确保模型处于评估模式
#     model.eval()
#     os.makedirs(output_dir, exist_ok=True)

#     # 特征收集阶段
#     all_features = []
#     all_labels = []
#     with torch.no_grad():
#         for batch in dataloader:
#             inputs = batch[0].cuda()
#             labels = batch[1].cpu().numpy()
            
#             # 获取隐藏层特征
#             features = model.forward_encoder(inputs)  # (batch, seq_len, hidden_dim)
            
#             # 展平处理
#             batch_size, seq_len, feat_dim = features.shape
#             flattened_features = features.reshape(-1, feat_dim)
#             flattened_labels = labels.reshape(-1)

#             # 过滤掉标签为 -100 的样本
#             valid_mask = (flattened_labels != -100)
#             flattened_features = flattened_features[valid_mask]
#             flattened_labels = flattened_labels[valid_mask]
            
#             # 只收集标签为 0, 1, 2 的样本特征
#             valid_labels_mask = np.isin(flattened_labels, [0, 1, 2])
#             flattened_features = flattened_features[valid_labels_mask]
#             flattened_labels = flattened_labels[valid_labels_mask]

#             all_features.append(flattened_features)
#             all_labels.append(flattened_labels)
    
#     # 合并数据
#     features = np.concatenate([f.cpu().numpy() for f in all_features])   # (n_samples, hidden_dim)
#     labels = np.concatenate(all_labels)      # (n_samples,)

#     # 执行K-means聚类（9簇）
#     kmeans = KMeans(n_clusters=total_clusters, random_state=42)
#     cluster_ids = kmeans.fit_predict(features)
    
#     # 自动构建簇与标签的映射关系
#     label_mapping = {}
#     for cluster in range(total_clusters):
#         # 获取该簇中的样本标签
#         cluster_labels = labels[cluster_ids == cluster]
#         label_counts = Counter(cluster_labels)
        
#         # 获取出现次数最多的标签作为该簇的标签
#         most_common_label, _ = label_counts.most_common(1)[0]
        
#         # 将 numpy.int64 转换为 Python 原生 int
#         label_mapping[cluster] = int(most_common_label)

#     # 可视化准备
#     tsne = TSNE(n_components=2, random_state=42)
#     vis_features = tsne.fit_transform(features)

#     # 创建可视化图
#     plt.figure(figsize=(18, 6))
    
#     # 子图1：真实标签分布
#     plt.subplot(131)
#     valid_mask = (labels != -100)  # 排除padding
#     scatter = plt.scatter(vis_features[valid_mask, 0], vis_features[valid_mask, 1], 
#                          c=labels[valid_mask], cmap='tab20', alpha=0.6)
#     plt.title("Ground Truth Labels")
#     plt.colorbar(scatter, ticks=[0, 1, 2], label="True Labels")
    
#     # 子图2：聚类结果
#     plt.subplot(132)
#     scatter = plt.scatter(vis_features[:, 0], vis_features[:, 1], 
#                          c=cluster_ids, cmap='tab20', alpha=0.6)
#     plt.title("K-means Clustering (K=9)")
#     plt.colorbar(scatter, label="Cluster ID")
    
#     # 子图3：映射后标签
#     plt.subplot(133)
#     mapped_labels = np.array([label_mapping[c] for c in cluster_ids])
#     scatter = plt.scatter(vis_features[:, 0], vis_features[:, 1], 
#                          c=mapped_labels, cmap='tab20', alpha=0.6)
#     plt.title("Mapped Labels")
#     plt.colorbar(scatter, ticks=[0, 1, 2], label="Mapped Labels")
    
#     # 保存可视化结果
#     plt.savefig(os.path.join(output_dir, "first_round_cluster_map.png"), dpi=150)
#     plt.close()

#     # 保存聚类中心
#     cluster_centers = kmeans.cluster_centers_
#     np.save(os.path.join(output_dir, "cluster_centers.npy"), cluster_centers)
    
#     # 保存标签映射关系
#     with open(os.path.join(output_dir, "label_mapping.json"), 'w') as f:
#         # 确保所有数据都是原生 int 类型
#         label_mapping = {k: int(v) for k, v in label_mapping.items()}
#         json.dump(label_mapping, f)

#     print(f"首轮聚类完成！中心维度：{cluster_centers.shape}")
#     print(f"标签映射关系：{label_mapping}")



def entropy(probabilities):
    """Computes the entropy per token.

    :param probabilities: Tensor of shape (bsz,seq_len,refer_dims).
    :return: One entropy per token, shape (bsz,seq_len)
    """
    factor = 1 / math.log(probabilities.shape[-1] + 1e-8)
    return -factor * torch.mean(probabilities * torch.log(probabilities + 1e-8), dim=-1)


def get_center(X, Y, num_class=None):
    '''
        Compute the class center of X, 
        Note that this function is suitable for all classes computation,
        A better implementation will be compute_class_feature_center

        Params:
            - X : a tensor has dims (num_samples, hidden_dims)
            - Y : a tensor has dims (num_samples), and the label indexes are from 0 ~ D-1
            - num_class: an integer indicates the label range (0 ~ num_class-1)
        Return:
            - class_center: a tensor has dims (num_seen_class, hidden_dims)
            - class_seen_mask: a list  has dims (num_class) 
            and it represents the seen classes mask
    '''
    # ensure X and Y in the same divice
    X_device = X.device
    Y = Y.to(X_device)

    # set the number of classes
    if num_class==None:
        num_class = int(X.shape[1])

    # get the mask for the class whose center can be calculated
    class_seen_mask = [True if i in Y else False for i in range(num_class)] 
    class_unseen_mask = [True if i not in Y else False for i in range(num_class)]
    num_class_unseen = int(np.sum(class_unseen_mask)) 

    # add dummy samples for the unseen class
    unseen_class_index = torch.where(torch.tensor(class_unseen_mask))[0].to(X_device)
    Y = torch.cat((Y, unseen_class_index))
    unseen_class_X = torch.zeros((num_class_unseen,X.shape[1])).to(X_device)
    X = torch.cat((X, unseen_class_X), dim=0)

    # convert to one-hot label
    Y = torch.eye(num_class)[Y.long()].to(X_device)

    # get center for all classes
    class_center = torch.matmul(torch.matmul(torch.diag(1/torch.sum(Y, dim=0)),Y.T),X)
    class_center = class_center[class_seen_mask,:]

    return class_center, class_seen_mask

def compute_class_feature_center(dataloader, feature_model, select_class_indexes, is_normalize=True, is_return_flatten_feat_and_Y=False):
    '''
        Get features and targets

        Params:
            - dataloader: torch.utils.data.DataLoader
            - feature_model: a model returns features (w/o FC layers)
            - select_class_indexes: a list of selected classes indexes (e.g. [1,2] or [0,1,2])
            - is_normalize: if normalize the features
            - is_return_flatten_feat_and_Y: if return flatten feature_matrix and flatten Y list
        Return:
            - class_center_matrix: a matrix has dims (num_class, hidden_dims),
            each row is the center of a class
            - features_matrix: a matrix has dims (num_samples, hidden_dims),
            - targets_list_flatten: a list has dims (num_samples)
    '''
    (features_matrix,) = compute_feature_by_dataloader(dataloader, 
                                                    feature_model,
                                                    select_label_groups=[
                                                        select_class_indexes
                                                    ],
                                                    is_normalize=is_normalize)

    targets_list_flatten = torch.tensor(get_flatten_for_nested_list(
                                            dataloader.dataset.y,
                                            select_labels=select_class_indexes))

    class_center_list= [] 
    select_class_mask = torch.zeros_like(targets_list_flatten)
    for class_idx in select_class_indexes:
        class_mask = torch.eq(targets_list_flatten, class_idx)
        select_class_mask = torch.logical_or(select_class_mask, class_mask)
        class_center_list.append(torch.mean(features_matrix[class_mask],dim=0,keepdim=True))
    class_center_matrix = torch.cat(class_center_list, dim=0)

    if is_return_flatten_feat_and_Y:
        return class_center_matrix, features_matrix[select_class_mask], targets_list_flatten[select_class_mask]
    return class_center_matrix

def compute_feature_by_dataloader(dataloader, feature_model, select_label_groups=[], is_normalize=False):
    '''
        Compute the feature of dataloader{(X, Y)}, X has dims (num_sentences, num_words)

        Params:
            - dataloader: torch.utils.data.DataLoader
            - feature_model: a model returns features (w/o FC layers)
            - select_label_groups: select the features of the chosen labels
            and return groups of features if "select_label_groups" is a nested list 
            (e.g.[1,2,3], or [[0],[1,2,3]])
            - is_normalize: if normalize the features
        Return:
            - features_matrix: a groups of such as [(num_samples, hidden_dims),...]
            according to the select_label_groups
    '''
    feature_model.eval() # old model encoder

    num_groups = len(select_label_groups)
    return_feature_groups = [[] for i in range(num_groups)]

    features_list = []
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.cuda() # (bsz, seq_len)
            inputs_feature = feature_model(inputs)[1][-1].cpu() # 最后一层的特征 (bsz, seq_len, hidden_dim)
            if num_groups>0:
                for i in range(num_groups):
                    select_mask = torch.zeros_like(targets) # (bsz, seq_len)
                    for select_label in select_label_groups[i]:
                        select_mask = torch.logical_or(select_mask, targets==select_label)
                    return_feature_groups[i].append(\
                        inputs_feature[select_mask].reshape(-1,inputs_feature.shape[-1]))
            else:
                features_list.append(inputs_feature.reshape(-1,inputs_feature.shape[-1]))
    feature_model.train()

    if num_groups>0:
        for i in range(num_groups):
            return_feature_groups[i] = torch.cat(return_feature_groups[i], dim=0) # 0: (标注为当前任务label的token数量,hidden_dim) 1: (标注为0的token数量,hidden_dim)
        if is_normalize:
            for i in range(num_groups):
                return_feature_groups[i] = F.normalize(return_feature_groups[i], p=2, dim=-1)
        features_matrix = tuple(return_feature_groups)
    else:
        features_matrix = torch.cat(features_list, dim=0)
        if is_normalize:
            features_matrix = F.normalize(features_matrix, p=2, dim=-1)

    return features_matrix

def compute_feature_by_input(X, feature_model, batch_size=64):
    '''
        Compute the feature of X

        Params:
            - X: input sentences have dims (num_sentences, num_words)
            - feature_model: a model returns features (w/o FC layers)
            - batch_size: the batch size for loading
        Return:
            - features_matrix: a matrix has dims (num_samples, hidden_dims)
    '''
    feature_model.eval()
    features_list = []
    start_idx = 0
    with torch.no_grad():
        for inputs in X.spilt(batch_size):
            inputs = inputs.cuda()
            inputs_feature = feature_model(inputs)[1][-1].cpu()
            features_list.append(inputs_feature.reshape(-1,inputs_feature.shape[-1]))
            start_idx = start_idx+inputs.shape[0]
    feature_model.train()
    features_matrix = torch.cat(features_list, dim=0)
    print('features_matrix has shape %s'%str(features_matrix.shape))
    return features_matrix

def pdist(e, squared=False, eps=1e-12):
    '''
        Compute the L2 distance of all features

        Params:
            - e: a feature matrix has dims (num_samples, hidden_dims)
            - squared: if return the squared results of the distance
            - eps: the threshold to avoid negative distance
        Return:
            - res: a distance matrix has dims (num_samples, num_samples)
    '''
    e_square = e.pow(2).sum(dim=1)
    prod = e @ e.t()
    res = (e_square.unsqueeze(1) + e_square.unsqueeze(0) - 2 * prod).clamp(min=eps)

    if not squared:
        res = res.sqrt()

    res = res.clone()
    res[range(len(e)), range(len(e))] = 0
    return res

def get_match_id(flatten_feat_train, top_k, max_samples=5000):
    '''
        Compute the nearest samples id for each sample,

        Params:
            - flatten_feat_train: a matrix has dims (num_samples, hidden_dims)
            - top_k: for each sample, return the id of the top_k nearest samples
            - max_samples: number of maximum samples for computation.
            if it is set too large, "out of memory" may happen.
        Return:
            - match_id: a list has dims (num_samples*top_k) 
            and it represents the ids of the nearest samples of each sample.
    '''
    num_samples_all = flatten_feat_train.shape[0] # 当前任务训练数据中标注为当前任务label的token数量
    if num_samples_all>max_samples: # 提升效率
        # 2.1. calculate the L2 distance inside z0
        dist_z =  scipy.spatial.distance.cdist(flatten_feat_train,
                                flatten_feat_train[:max_samples],
                                'euclidean')
        dist_z = torch.tensor(dist_z)
        # 2.2. calculate distance mask: do not use itself
        mask_input = torch.clamp(torch.ones_like(dist_z)-torch.eye(num_samples_all, max_samples), 
                                min=0)
    else:
        # 2.1. calculate the L2 distance inside z0        
        # (当前任务训练数据中标注为当前任务label的token数量, 当前任务训练数据中标注为当前任务label的token数量) 
        # 基于这些token的特征两两计算距离   
        dist_z = pdist(flatten_feat_train, squared=False) 
        # 2.2. calculate distance mask: do not use itself
        mask_input = torch.clamp(torch.ones_like(dist_z)-torch.eye(num_samples_all), min=0)
    # 2.3 find the image meets label requirements with nearest old feature
    mask_input = mask_input.float() * dist_z
    mask_input[mask_input == 0] = float("inf") # 自身距离设置为无穷 排除自身
    match_id = torch.flatten(torch.topk(mask_input, top_k, largest=False, dim=1)[1]) # 每个token 找自己特征最相似的其他 三个token 返回id

    # Show the average distance
    # topk_value = torch.topk(dist_z, k=top_k, largest=False, dim=1)[0][:,1:]
    # distance_mean = torch.mean(dist_z,dim=1).reshape(-1,1)
    # topk_ratio = topk_value/distance_mean
    # print(topk_ratio)
    # print(torch.mean(topk_ratio).item())
    return match_id

def get_flatten_for_nested_list(all_label_train, select_labels, is_return_pos_matrix=False, max_seq_length=512):
    '''
        Return a flatten version of the nested_list contains only select_labels,
        and a position matrix. 
        
        Params:
            - all_label_train: a nested list and each element is the token label  2维列表
            - select_labels: a list indicates the select labels  当前任务的label集合
            - is_return_pos_matrix: if return the pos matirx of each select element,
            e.g., [[1,4],[1,5],[2,1],[2,2],...]
            - max_seq_length: the longest length for each sentence
        Return:
            - flatten_label: a flatten version of the nested_list
            - pos_matrix: a "Numpy" matrix has dims (num_samples, 2)
            and it indicates the position (i-th sentence, j-th token) of each entity
    '''
    flatten_list = []
    pos_matrix = []
    for i,s in enumerate(all_label_train):
        if len(s)>max_seq_length:
            s=s[:max_seq_length]
        mask_4_sent = np.isin(s, select_labels) # s中的label 是否在select_labels中，在为true
        pos_4_sent = np.where(mask_4_sent)[0] # 返回true的位置
        flatten_list.extend(np.array(s)[mask_4_sent])
        if is_return_pos_matrix and len(pos_4_sent)>0:
            pos_matrix.append(np.array([[i,j] for j in pos_4_sent]))
    if is_return_pos_matrix:
        if len(pos_matrix)>0:
            pos_matrix = np.concatenate(pos_matrix, axis=0)
        else:
            pos_matrix = []
        return flatten_list, pos_matrix
    return flatten_list

def plot_embedding(X, Y):
    '''
        Plot the feature X

        Params:
            - X: a feature matrix has dims (num_samples, hidden_dims)
            - Y: a label list has dims (num_samples)
    '''
    plt.scatter(X[:,0], 
                X[:,1], 
                c=Y, 
                marker='.',
                cmap=plt.cm.Spectral)

def plot_centers(X, label_list):
    '''
        Plot the feature centers X

        Params:
            - X: a feature matrix has dims (num_classes, hidden_dims)
            - label_list: a list has dims (num_samples) 
            and it represents the name of each class
    '''
    plt.scatter(X[:,0], X[:,1], 
                c=[i+1 for i in range(X.shape[0])], 
                marker='*')
    for i, l_name in enumerate(label_list):
        plt.text(X[i,0], X[i,1],
                s=str(l_name),
                size=15)

def plot_distribution(X, Y, label_list, class_center_matrix=None, sample_ratio=1.0, select_labels=None):
    '''
        Visualize the feature X in the 2-D space

        Params:
            - X: a feature matrix has dims (num_samples, hidden_dims)
            - Y: a label list has dims (num_samples)
            - label_list: a list has dims (num_classes) 
            and it represents the name of each class
            - class_center_matrix: if not None, plot the class center of each class;
            it has dims (num_classes, hidden_dims)
            - sample_ratio: the ratio of the samples used for visualization
            - select_labels: a list represents the selected labels for visualization
    '''
    # clone and convert to tensor
    if isinstance(X, list):
        _X = torch.tensor(X)
    else:
        _X = X.clone().detach().cpu()
    if isinstance(Y, list):
        _Y = torch.tensor(Y)
    else:
        _Y = Y.clone().detach().cpu()
    num_samples = _Y.shape[0]
    print('Total %d samples for visualization'%num_samples)

    # random sampling
    if sample_ratio<1.0:
        assert sample_ratio>0.0, "Invalid sample ratio!!!"
        
        sample_lst = list(range(num_samples))
        random.shuffle(sample_lst)
        sample_lst = sample_lst[:int(num_samples*sample_ratio)]
        _X = _X[sample_lst]
        _Y = _Y[sample_lst]
        print('Select %d samples for visualization'%_Y.shape[0])

    if select_labels!=None and len(select_labels)>0:
        for i,l in enumerate(select_labels):
            if i==0:
                class_mask = np.equal(_Y,l)
            else:
                class_mask = np.logical_or(class_mask,np.equal(_Y,l))
        _Y = _Y[class_mask]
        _X = _X[class_mask]
    
    # t-SNE for visualization
    tsne = TSNE(n_components=2)
    if not class_center_matrix is None:
        assert len(label_list)==class_center_matrix.shape[0], "Number of classes is not consistent!!!"
        num_class = class_center_matrix.shape[0]
        concat_X = torch.cat((_X, class_center_matrix),dim=0)
        concat_low_repre = torch.tensor(tsne.fit_transform(concat_X))

        # scale to 0-1
        x_min, x_max = torch.min(concat_low_repre, 0)[0], torch.max(concat_low_repre, 0)[0]
        concat_low_repre = (concat_low_repre - x_min) / (x_max - x_min)

        low_repre = concat_low_repre[:-num_class,:]
        plot_embedding(low_repre, _Y)
        class_low_repre = concat_low_repre[-num_class:,:]
        plot_centers(class_low_repre, label_list)
        plt.show()
    else:
        low_repre = torch.tensor(tsne.fit_transform(_X))

        # scale to 0-1
        x_min, x_max = torch.min(low_repre, 0)[0], torch.max(low_repre, 0)[0]
        low_repre = (low_repre - x_min) / (x_max - x_min)

        plot_embedding(low_repre, _Y)
        plt.show()
    

def plot_confusion_matrix(pred_list, y_list, label_list, pad_token_label_id=-100):
    '''
        Plot confusion matrix for model predictions

        Params:
            - pred_list: a tensor has dims (num_samples,)
            - y_list: a tensor has dims (num_samples,)
            - label_list: a list indicates the label list
            - pad_token_label_id: a index for padding label
    '''
    # filter out padding label
    pred_list, y_list = torch.tensor(pred_list), torch.tensor(y_list)
    pad_mask = torch.not_equal(y_list, pad_token_label_id)
    pred_list, y_list = pred_list[pad_mask], y_list[pad_mask]

    pred_list = list(pred_list.numpy())
    y_list = list(y_list.numpy())

    O_index = label_list.index('O')
    cm = confusion_matrix(y_list, pred_list)
    cm_without_o = np.concatenate((cm[:O_index,:],cm[O_index+1:,:]),axis=0)
    cm_without_o = np.concatenate((cm_without_o[:,:O_index],cm_without_o[:,O_index+1:]),axis=1)
    df = pd.DataFrame(cm_without_o,
                    columns=label_list[:O_index]+label_list[O_index+1:],
                    index=label_list[:O_index]+label_list[O_index+1:])
    cmap = sns.color_palette("mako", as_cmap=True)
    sns.heatmap(df, cmap=cmap, xticklabels=True, yticklabels=True,annot=True)
    plt.xticks(rotation=-45)
    plt.xlabel('Predict label')
    plt.ylabel('Actual label')
    plt.show()

def plot_prob_hist_each_class(y_list, logits_list, ignore_label_lst=[-100,0]):
    '''
        Plot probability histogram for each class

        Params:
            - y_list: a tensor has dims (num_samples,)
            - logits_list: a tensor has dims (num_samples, num_classes)
    '''
    
    pad_mask = torch.not_equal(y_list, -100)
    y_list, logits_list = y_list[pad_mask], logits_list[pad_mask]
    
    pred_list = torch.argmax(logits_list, dim=-1)
    prob_list = torch.softmax(logits_list, dim=-1)
    
    for label_id in list(set(np.array(y_list))):
        if label_id in ignore_label_lst:
            continue
        # print("label_id=%d:"%label_id)
        y_mask = torch.eq(pred_list, label_id)
        y_mask_correct = torch.logical_and(\
                            torch.eq(y_list, label_id),
                            y_mask)
        y_mask_wrong = torch.logical_and(\
                            torch.not_equal(y_list, label_id),
                            y_mask)
        y_logits_correct = np.array(prob_list[y_mask_correct][:,label_id])
        y_logits_wrong = np.array(prob_list[y_mask_wrong][:,label_id])
        plt.hist([y_logits_correct,y_logits_wrong], 
                    bins=list(np.arange(0,0.9,0.1))\
                            +[0.9, 0.99, 0.999, 0.9999, 0.99999, 1],
                    color=['green','red'], 
                    alpha=0.75)
        plt.legend(['Correct','Wrong'])
        plt.title('Prob distribution for class idx %d'%label_id)
        plt.show()

def decode_sentence(sentence, auto_tokenizer):
    '''
        Decode the sentences batch from ids to words (string)

        Params:
            - sentence: a list of ids (encoded by the tokenizer)
            - auto_tokenizer: a tokenizer for the transformers
        Return:
            - sent_str: sentence string
    '''
    sent_str = ''
    for word_id in sentence:
        word = str(auto_tokenizer.decode(word_id))
        # skip the special tokens ['[PAD]','[CLS]','[SEP]','[UNK]','MASK']
        if word in ['[PAD]','[CLS]','[SEP]','[UNK]','MASK']: 
            continue
        # concat the subwords
        if word.find('##')==0: 
            sent_str = sent_str+word[2:]
        else:
            sent_str = sent_str+' '+word
    return sent_str

def decode_word_from_sentence(sentence, pos_idx, auto_tokenizer):
    '''
        Decode the i-th word from sentence

        Params:
            - sentence: a list of ids (encoded by the tokenizer)
            - pos_idx: the position index of the word
            - auto_tokenizer: a tokenizer for the transformers
        Returns:
            - word_str: a string of the selected word

    '''
    word_str = auto_tokenizer.decode(sentence[pos_idx])
    tmp_cnt = 1
    while len(sentence)>pos_idx+tmp_cnt:
        next_word = auto_tokenizer.decode(sentence[pos_idx+tmp_cnt])
        # skip the special tokens ['[PAD]','[CLS]','[SEP]','[UNK]','MASK']
        if next_word in ['[PAD]','[CLS]','[SEP]','[UNK]','MASK'] or next_word.find('##')!=0:
            break
        word_str = word_str + next_word[2:]
        tmp_cnt += 1
    return word_str

def assert_no_old_samples(labels, ref_dims, all_dims, pad_token_label_id):
    '''
        Check the labels contains no samples from old classes

        Params:
            - labels: a 2-dimentional tensor
            - ref_dims: the dimension of old classes
            - all_dims: the dimension of all classes
            - pad_token_label_id: a index for padding label
    '''
    no_pad_nonzero_mask = torch.logical_and(labels!=pad_token_label_id, labels!=0)
    if no_pad_nonzero_mask.any():
        assert labels[no_pad_nonzero_mask].max()<all_dims and \
            labels[no_pad_nonzero_mask].min()>=ref_dims, \
            "the training data contains old classes!!!"

def init_experiment(params, logger_filename):
    '''
        Initialize the experiment, save parameters and create a logger

        Params:
            - params: a dict contains all hyper-parameters and experimental settings
            - logger_filename: the logger file name
    '''
    # create save path
    get_saved_path(params)

    # create a logger
    logger = create_logger(os.path.join(params.dump_path, logger_filename))
    logger.info('============ Initialized logger ============')
    logger.info('\n'.join('%s: %s' % (k, str(v))
                          for k, v in sorted(dict(vars(params)).items())))
    logger.info('The experiment will be stored in %s\n' % params.dump_path)

    return logger


class LogFormatter():
    '''
        A formatter adding date and time informations
    '''
    def __init__(self):
        self.start_time = time.time()

    def format(self, record):
        elapsed_seconds = round(record.created - self.start_time)

        prefix = "%s - %s - %s" % (
            record.levelname,
            time.strftime('%x %X'),
            timedelta(seconds=elapsed_seconds)
        )
        message = record.getMessage()
        message = message.replace('\n', '\n' + ' ' * (len(prefix) + 3))
        return "%s - %s" % (prefix, message) if message else ''


def create_logger(filepath):
    '''
        Create logger for the experiment

        Params:
            - filepath: the path which the log file is saved
    '''
    # create log formatter
    log_formatter = LogFormatter()
    
    # create file handler and set level to debug
    if filepath is not None:
        file_handler = logging.FileHandler(filepath, "a")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(log_formatter)

    # create console handler and set level to info
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(log_formatter)

    # create logger and set level to debug
    logger = logging.getLogger()
    logger.handlers = []
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    if filepath is not None:
        logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # reset logger elapsed time
    def reset_time():
        log_formatter.start_time = time.time()
    logger.reset_time = reset_time

    return logger


def get_saved_path(params):
    '''
        Create a directory to store the experiment

        Params:
            - params: a dict contains all hyper-parameters and experimental settings
    '''
    dump_path = "./" if params.dump_path == "" else params.dump_path
    if not os.path.isdir(dump_path):
        subprocess.Popen("mkdir -p %s" % dump_path, shell=True).wait()
    assert os.path.isdir(dump_path)

    # create experiment path if it does not exist
    exp_path = os.path.join(dump_path, params.exp_name)
    if not os.path.exists(exp_path):
        subprocess.Popen("mkdir -p %s" % exp_path, shell=True).wait()
    
    # generate id for this experiment
    if params.exp_id == "":
        chars = "0123456789"
        while True:
            exp_id = "".join(random.choice(chars) for _ in range(0, 3))
            if not os.path.isdir(os.path.join(exp_path, exp_id)):
                break
    else:
        exp_id = params.exp_id
    # update dump_path
    params.dump_path = os.path.join(exp_path, exp_id)
    if not os.path.isdir(params.dump_path):
        subprocess.Popen("mkdir -p %s" % params.dump_path, shell=True).wait()
    assert os.path.isdir(params.dump_path)

def compute_forgetting_risk(trainer, sample_embeddings, sample_labels):
    """
    计算样本的遗忘风险分数
    
    Args:
        trainer: 训练器对象
        sample_embeddings: 样本嵌入
        sample_labels: 样本标签
    
    Returns:
        遗忘风险分数列表
    """
    trainer.model.eval()
    forgetting_scores = []
    
    with torch.no_grad():
        for emb, labels in zip(sample_embeddings, sample_labels):
            try:
                if isinstance(emb, list):
                    emb_tensor = torch.tensor(emb).unsqueeze(0).cuda()
                else:
                    emb_tensor = torch.tensor(emb).unsqueeze(0).cuda()
                
                # 前向传播
                trainer.batch_forward(emb_tensor)
                logits = trainer.logits.squeeze(0)
                
                # 计算当前预测
                current_probs = F.softmax(logits, dim=-1)
                current_preds = torch.argmax(current_probs, dim=-1)
                
                # 获取标签
                labels_tensor = torch.tensor(labels).cuda()
                valid_mask = (labels_tensor != -100) & (labels_tensor != 0)
                
                if valid_mask.any():
                    # 计算预测准确率变化（使用历史准确率对比）
                    correct_predictions = (current_preds[valid_mask] == labels_tensor[valid_mask]).float()
                    current_accuracy = torch.mean(correct_predictions).item()
                    
                    # 使用历史准确率（如果有的话）
                    historical_accuracy = getattr(trainer, 'historical_accuracy', {})
                    sample_id = hash(tuple(emb) if isinstance(emb, list) else emb.tolist())
                    
                    if sample_id in historical_accuracy:
                        # 计算准确率下降程度作为遗忘风险
                        accuracy_drop = max(0, historical_accuracy[sample_id] - current_accuracy)
                        forgetting_score = 1.0 + 2.0 * accuracy_drop  # 1-3范围
                    else:
                        # 新样本，基于预测置信度的遗忘风险
                        max_conf = torch.max(current_probs[valid_mask])
                        forgetting_score = 1.0 + (1.0 - max_conf.item())
                    
                    # 更新历史准确率
                    if not hasattr(trainer, 'historical_accuracy'):
                        trainer.historical_accuracy = {}
                    trainer.historical_accuracy[sample_id] = current_accuracy
                    
                else:
                    forgetting_score = 1.0
                
                forgetting_scores.append(forgetting_score)
                
            except Exception as e:
                forgetting_scores.append(1.0)
    
    trainer.model.train()
    return forgetting_scores

def compute_error_analysis(trainer, sample_embeddings, sample_labels):
    """
    基于错误类型分析计算样本重要性
    
    Args:
        trainer: 训练器对象
        sample_embeddings: 样本嵌入
        sample_labels: 样本标签
    
    Returns:
        错误分析分数列表
    """
    trainer.model.eval()
    error_scores = []
    
    with torch.no_grad():
        for emb, labels in zip(sample_embeddings, sample_labels):
            try:
                if isinstance(emb, list):
                    emb_tensor = torch.tensor(emb).unsqueeze(0).cuda()
                else:
                    emb_tensor = torch.tensor(emb).unsqueeze(0).cuda()
                
                # 前向传播
                trainer.batch_forward(emb_tensor)
                logits = trainer.logits.squeeze(0)
                
                # 计算预测
                probs = F.softmax(logits, dim=-1)
                preds = torch.argmax(probs, dim=-1)
                
                # 获取标签
                labels_tensor = torch.tensor(labels).cuda()
                valid_mask = (labels_tensor != -100) & (labels_tensor != 0)
                
                if valid_mask.any():
                    # 分析错误类型
                    correct_mask = (preds[valid_mask] == labels_tensor[valid_mask])
                    wrong_mask = ~correct_mask
                    
                    error_score = 1.0
                    
                    if wrong_mask.any():
                        # 错误样本重要性更高
                        error_score += 0.5
                        
                        # 分析具体错误类型
                        wrong_preds = preds[valid_mask][wrong_mask]
                        wrong_labels = labels_tensor[valid_mask][wrong_mask]
                        
                        # 实体边界错误（B/I转换错误）
                        boundary_errors = 0
                        # 实体类型错误
                        type_errors = 0
                        
                        for pred, true_label in zip(wrong_preds, wrong_labels):
                            pred_val, true_val = pred.item(), true_label.item()
                            
                            # 检查是否为边界错误（B-I转换错误）
                            if (pred_val % 2 != true_val % 2) and (pred_val // 2 == true_val // 2):
                                boundary_errors += 1
                            # 检查是否为类型错误（同为B或I但类型不同）
                            elif (pred_val % 2 == true_val % 2) and (pred_val // 2 != true_val // 2):
                                type_errors += 1
                        
                        # 边界错误相对较轻，类型错误较重
                        if boundary_errors > 0:
                            error_score += 0.2 * boundary_errors / len(wrong_preds)
                        if type_errors > 0:
                            error_score += 0.3 * type_errors / len(wrong_preds)
                    
                    # 考虑预测置信度
                    avg_confidence = torch.mean(torch.max(probs[valid_mask], dim=-1)[0]).item()
                    if avg_confidence < 0.6:  # 低置信度样本
                        error_score += 0.2
                    
                else:
                    error_score = 1.0
                
                error_scores.append(min(2.0, error_score))  # 限制在2.0以内
                
            except Exception as e:
                error_scores.append(1.0)
    
    trainer.model.train()
    return error_scores

def compute_average_forgetting_risk(trainer):
    """
    计算平均遗忘风险
    
    Args:
        trainer: 训练器对象
    
    Returns:
        平均遗忘风险分数
    """
    if not hasattr(trainer, 'dynamic_embedding') or len(trainer.dynamic_embedding) == 0:
        return 1.0
    
    try:
        # 计算当前所有样本的遗忘风险
        forgetting_scores = compute_forgetting_risk(trainer, trainer.dynamic_embedding, trainer.dynamic_label)
        avg_risk = sum(forgetting_scores) / len(forgetting_scores) if forgetting_scores else 1.0
        return avg_risk
    except Exception:
        return 1.0

def adaptive_forgetting_control(trainer, iteration, performance_history):
    """
    自适应遗忘控制机制
    
    Args:
        trainer: 训练器对象
        iteration: 当前迭代
        performance_history: 历史性能记录
    
    Returns:
        调整后的重要性权重和遗忘阈值
    """
    # 计算性能下降趋势
    if len(performance_history) < 2:
        return 1.0, 0.1  # 默认权重和阈值
    
    # 计算最近几轮的性能变化
    recent_performance = performance_history[-3:] if len(performance_history) >= 3 else performance_history
    performance_trend = np.mean(np.diff(recent_performance))
    
    # 如果性能下降严重，增加对历史样本的保护
    if performance_trend < -0.02:  # 性能下降超过2%
        importance_weight = 1.2  # 增加重要性权重
        forgetting_threshold = 0.05  # 降低遗忘阈值，更难被遗忘
        print(f"检测到性能下降趋势 ({performance_trend:.4f})，增强记忆保护")
    elif performance_trend > 0.01:  # 性能提升超过1%
        importance_weight = 0.9  # 略微降低重要性权重
        forgetting_threshold = 0.15  # 提高遗忘阈值，允许更多遗忘
        print(f"检测到性能提升趋势 ({performance_trend:.4f})，适度允许遗忘")
    else:
        importance_weight = 1.0  # 保持默认
        forgetting_threshold = 0.1  # 默认阈值
    
    return importance_weight, forgetting_threshold

def enhanced_memory_replay_with_forgetting_control(trainer, iteration, new_embeddings, new_labels, 
                                                 performance_history=None, total_memory=100):
    """
    增强的记忆重放策略，集成自适应遗忘控制
    
    Args:
        trainer: 训练器对象
        iteration: 当前迭代
        new_embeddings: 新样本嵌入
        new_labels: 新样本标签
        performance_history: 历史性能记录
        total_memory: 总内存容量
    
    Returns:
        存储的样本数量
    """
    # 获取自适应控制参数
    if performance_history is None:
        performance_history = getattr(trainer, 'performance_history', [])
    
    importance_weight, forgetting_threshold = adaptive_forgetting_control(
        trainer, iteration, performance_history
    )
    
    # 应用自适应权重到现有重要性分数
    if hasattr(trainer, 'sample_importance') and len(trainer.sample_importance) > 0:
        trainer.sample_importance = [
            max(0.1, score * importance_weight) for score in trainer.sample_importance
        ]
    
    # 执行标准混合记忆策略
    result = hybrid_memory_strategy(iteration, new_embeddings, new_labels, trainer, total_memory)
    
    # 应用遗忘控制：移除重要性过低的样本
    if hasattr(trainer, 'sample_importance') and len(trainer.sample_importance) > 0:
        # 计算遗忘掩码
        forgetting_mask = [score > forgetting_threshold for score in trainer.sample_importance]
        
        if not all(forgetting_mask):
            # 有样本需要被遗忘
            forgotten_count = len(forgetting_mask) - sum(forgetting_mask)
            print(f"应用遗忘控制，移除 {forgotten_count} 个低重要性样本")
            
            # 过滤样本
            trainer.dynamic_embedding = [emb for i, emb in enumerate(trainer.dynamic_embedding) if forgetting_mask[i]]
            trainer.dynamic_label = [lbl for i, lbl in enumerate(trainer.dynamic_label) if forgetting_mask[i]]
            trainer.sample_importance = [imp for i, imp in enumerate(trainer.sample_importance) if forgetting_mask[i]]
            
            if hasattr(trainer, 'sample_timestamps'):
                trainer.sample_timestamps = [ts for i, ts in enumerate(trainer.sample_timestamps) if forgetting_mask[i]]
    
    return len(trainer.dynamic_embedding) if hasattr(trainer, 'dynamic_embedding') else 0
