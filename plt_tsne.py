import time,re,os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch
from sklearn.preprocessing import StandardScaler
import itertools
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np


def save_current_features_and_labels_with_selection(round_idx, data_name, downsample_factor=0.1, 
                                                   trainer=None, dataloader_train=None, 
                                                   selected_embeddings=None, selected_labels=None):
    """
    修正版的特征保存和标签提取函数 - 包含所有标签，对标签0进行下采样，并标出选择的数据
    """
    all_features = []
    all_y = []
    all_unique_labels_list = set()
        
    with torch.no_grad():
        trainer.model.eval()
        for batch_idx, (X, y) in enumerate(dataloader_train):
            X, y = X.cuda(), y.cuda()
            
            # 获取模型输出
            trainer.batch_forward(X)
            
            # 提取特征
            features = trainer.all_features[1][-1]
            features = features.view(-1, features.size(-1)).cpu()
            
            # 重塑标签
            y = y.view(-1).cpu()
            
            # 过滤掉填充标签 (-100)，保留所有有效标签
            valid_mask = (y != -100)
            
            valid_features = features[valid_mask]
            valid_y = y[valid_mask]
            
            if valid_features.size(0) == 0:
                continue
            
            # 对标签0进行下采样
            zero_indices = (valid_y == 0)
            if zero_indices.sum() > 0:
                zero_features = valid_features[zero_indices]
                zero_labels = valid_y[zero_indices]
                
                # 计算需要采样的数量
                n_samples = max(1, int(zero_features.size(0) * downsample_factor))
                
                if n_samples > 0 and n_samples < zero_features.size(0):
                    # 随机采样标签0的数据
                    sampled_indices = torch.randperm(zero_features.size(0))[:n_samples]
                    sampled_features = zero_features[sampled_indices]
                    sampled_labels = zero_labels[sampled_indices]
                    
                    # 合并非零标签和采样后的零标签
                    valid_features = torch.cat([valid_features[~zero_indices], sampled_features], dim=0)
                    valid_y = torch.cat([valid_y[~zero_indices], sampled_labels], dim=0)
                    
                    # print(f"标签0下采样: 原始 {zero_features.size(0)} -> 采样 {n_samples}")
            
            all_features.append(valid_features)
            all_y.append(valid_y)
            all_unique_labels_list.update(valid_y.tolist())
        
        # 合并当前dataloader的所有特征
        if all_features:
            all_features = torch.cat(all_features, dim=0).numpy()
            all_y = torch.cat(all_y, dim=0).numpy()

            print(f"Round {round_idx + 1}, Unique labels: {sorted(all_unique_labels_list)}")
            print(f"Features shape: {all_features.shape}, Labels shape: {all_y.shape}")
            
            # 处理选择的数据
            selected_features_for_tsne = None
            if selected_embeddings is not None and selected_labels is not None:
                print(f"处理选择的数据: {len(selected_embeddings)} 个样本")
                
                # 提取选择数据的特征
                selected_features_list = []
                selected_labels_flat = []
                
                with torch.no_grad():
                    trainer.model.eval()
                    for i, (embedding, labels) in enumerate(zip(selected_embeddings, selected_labels)):
                        # 将embedding转换为tensor
                        if isinstance(embedding, list):
                            embedding_tensor = torch.tensor([embedding]).cuda()
                        else:
                            embedding_tensor = embedding.unsqueeze(0).cuda()
                        
                        # 获取特征
                        trainer.batch_forward(embedding_tensor)
                        features = trainer.all_features[1][-1]  # [1, seq_len, hidden_dim]
                        features_flat = features.view(-1, features.shape[-1]).cpu().numpy()
                        
                        # 处理标签
                        if isinstance(labels, list):
                            labels_array = np.array(labels)
                        else:
                            labels_array = labels
                        
                        # 只保留非-100和非0的标签位置
                        valid_mask = (labels_array != -100) & (labels_array != 0)
                        if np.any(valid_mask):
                            valid_features = features_flat[valid_mask]
                            valid_labels = labels_array[valid_mask]
                            
                            selected_features_list.append(valid_features)
                            selected_labels_flat.extend(valid_labels)
                
                if selected_features_list:
                    selected_features_for_tsne = np.concatenate(selected_features_list, axis=0)
                    print(f"选择的特征形状: {selected_features_for_tsne.shape}")
            
            # 标准化特征
            scaler = StandardScaler()
            all_features_normalized = scaler.fit_transform(all_features)
            
            # 如果有选择的特征，也进行标准化
            if selected_features_for_tsne is not None:
                selected_features_normalized = scaler.transform(selected_features_for_tsne)
                
                # 合并所有特征进行t-SNE
                combined_features = np.concatenate([all_features_normalized, selected_features_normalized], axis=0)
                # 调用原始绘图函数
                plot_current_feature(data_name, all_features_normalized, all_y, round_idx)
                # 绘制带有选择数据轮廓的图
                plot_current_feature_with_selection(data_name, combined_features, np.concatenate([all_y, selected_labels_flat]), round_idx, len(all_features_normalized), len(selected_features_normalized))
                
            else:
                # 调用原始绘图函数
                plot_current_feature(data_name, all_features_normalized, all_y, round_idx)


def plot_current_feature_with_selection(dataset_name, combined_features, labels, round_idx, original_size, selected_size):
    """
    带选择轮廓的绘图函数 - 仅在选择的数据点上画上黑色轮廓
    """
    combined_features = np.concatenate(combined_features, axis=0)
    if combined_features.shape[0] == 0:
        print("No features to plot!")
        return
    
    print(f"Combined features shape: {combined_features.shape}")
    print(f"Original size: {original_size}, Selected size: {selected_size}")
    
    # 动态调整perplexity
    n_samples = combined_features.shape[0]
    perplexity = min(30, max(5, n_samples // 10))
    
    print(f"Using perplexity: {perplexity}")
    
    # t-SNE降维
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, n_iter=1000)
    features_2d = tsne.fit_transform(combined_features)
    
    # 分离原始数据和选择数据的t-SNE结果
    original_features_2d = features_2d[:original_size]
    selected_features_2d = features_2d[original_size:] if selected_size > 0 else None
    
    # 创建图表
    plt.figure(figsize=(14, 10))
    
    # 为所有可能的标签创建固定颜色映射
    unique_labels = sorted(np.unique(labels))
    n_labels = len(unique_labels)
    
    # 使用更多颜色以支持更多标签
    custom_colors = [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', 
        '#8c6bb1', '#e7ba52', '#6e016b', '#f1a340', '#a20056', '#ff5e00', '#1d91c0', '#6a3d9a', '#ffbb78', '#b15928',
        '#e6ab02', '#ff4040', '#36a9e1', '#30a7d7', '#9d2982', '#f1c6b3', '#2f5680', '#ed9b63', '#7a4192', '#8f5a1b', 
        '#8d9938', '#a31b0e', '#fbb13c', '#ff4500', '#ce5d50', '#0173c7', '#24b700', '#e28e4e', '#63b1e0', '#b6368b'
    ]
    
    
    # 创建标签到颜色的映射
    label_to_color = {}
    for i, label in enumerate(unique_labels):
        label_to_color[label] = custom_colors[i % len(custom_colors)]
    
    # 为每个标签绘制散点图（原始数据）
    for label in unique_labels:
        label_mask = (labels[:original_size] == label)
        if np.any(label_mask):
            plt.scatter(
                original_features_2d[label_mask, 0], 
                original_features_2d[label_mask, 1],
                c=label_to_color[label], 
                label=f'L {label}', 
                alpha=0.7,
                s=60,
                edgecolors='white',
                linewidth=0.5
            )
    
    # 如果有选择的数据，画出黑色轮廓
    if selected_features_2d is not None and len(selected_features_2d) > 0:
        # 画选中数据的点（用黑色边框突出显示）
        plt.scatter(selected_features_2d[:, 0], selected_features_2d[:, 1], 
                    c='red', s=80, alpha=0.9, marker='o', 
                    label=f'Selected ({selected_size})', 
                    edgecolor='black', linewidth=2)
    
    # 设置刻度标签字体为 Times New Roman，大小为 23
    plt.xticks(fontfamily='Times New Roman', fontsize=23)
    plt.yticks(fontfamily='Times New Roman', fontsize=23)
    
    # 添加图例
    legend = plt.legend(loc='upper left', markerscale=2)
    legend.set_title('')
    for text in legend.get_texts():
        text.set_fontsize(23)
        text.set_fontfamily('Times New Roman')
    
    plt.tight_layout()
    
    # 保存图像
    filename = f'i2b2_{dataset_name}_tsne_round_{round_idx}_with_selection.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"带选择轮廓的图像已保存: {filename}")

    # 输出标签统计信息
    print("\n标签统计:")
    for label in unique_labels:
        count = np.sum(labels[:original_size] == label)
        print(f"  标签 {label}: {count} 个样本")
    
    if selected_size > 0:
        print(f"选择的样本数量: {selected_size}")

# def plot_current_feature_with_selection(dataset_name, combined_features, labels, round_idx, 
    #                                    original_size, selected_size):
    # """
    # 带选择轮廓的绘图函数
    # """
    # combined_features = np.concatenate(combined_features, axis=0)
    # if combined_features.shape[0] == 0:
    #     print("No features to plot!")
    #     return
    
    # print(f"Combined features shape: {combined_features.shape}")
    # print(f"Original size: {original_size}, Selected size: {selected_size}")
    
    # # 动态调整perplexity
    # n_samples = combined_features.shape[0]
    # perplexity = min(30, max(5, n_samples // 10))
    
    # print(f"Using perplexity: {perplexity}")
    
    # # t-SNE降维
    # tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, n_iter=1000)
    # features_2d = tsne.fit_transform(combined_features)
    
    # # 分离原始数据和选择数据的t-SNE结果
    # original_features_2d = features_2d[:original_size]
    # selected_features_2d = features_2d[original_size:] if selected_size > 0 else None
    
    # # 创建图表
    # plt.figure(figsize=(14, 10))
    
    # # 为所有可能的标签创建固定颜色映射
    # unique_labels = sorted(np.unique(labels))
    # n_labels = len(unique_labels)
    
    # # 使用更多颜色以支持更多标签
    # custom_colors = [
    #     '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', 
    #     '#8c6bb1', '#e7ba52', '#6e016b', '#f1a340', '#a20056', '#ff5e00', '#1d91c0', '#6a3d9a', '#ffbb78', '#b15928',
    #     '#e6ab02', '#ff4040', '#36a9e1', '#30a7d7', '#9d2982', '#f1c6b3', '#2f5680', '#ed9b63', '#7a4192', '#8f5a1b', 
    #     '#8d9938', '#a31b0e', '#fbb13c', '#ff4500', '#ce5d50', '#0173c7', '#24b700', '#e28e4e', '#63b1e0', '#b6368b'
    # ]
    
    # # 创建标签到颜色的映射
    # label_to_color = {}
    # for i, label in enumerate(unique_labels):
    #     label_to_color[label] = custom_colors[i % len(custom_colors)]
    
    # # 为每个标签绘制散点图（原始数据）
    # for label in unique_labels:
    #     label_mask = (labels == label)
    #     if np.any(label_mask):
    #         plt.scatter(
    #             original_features_2d[label_mask, 0], 
    #             original_features_2d[label_mask, 1],
    #             c=label_to_color[label], 
    #             label=f'L {label}', 
    #             alpha=0.7,
    #             s=60,
    #             edgecolors='white',
    #             linewidth=0.5
    #         )
    
    # # 如果有选择的数据，画出黑色轮廓
    # if selected_features_2d is not None and len(selected_features_2d) > 0:
    #     # 画选中数据的点（用黑色边框突出显示）
    #     plt.scatter(selected_features_2d[:, 0], selected_features_2d[:, 1], 
    #                c='red', s=80, alpha=0.9, marker='o', 
    #                label=f'Selected ({selected_size})', 
    #                edgecolor='black', linewidth=2)
        
    #     # 如果选择的点足够多，画凸包轮廓
    #     if len(selected_features_2d) >= 3:
    #         try:
    #             from scipy.spatial import ConvexHull
    #             import matplotlib.patches as patches
                
    #             hull = ConvexHull(selected_features_2d)
                
    #             # 画凸包边界（黑色粗线）
    #             for simplex in hull.simplices:
    #                 plt.plot(selected_features_2d[simplex, 0], selected_features_2d[simplex, 1], 
    #                        'k-', linewidth=3, alpha=0.8)
                
    #             # 填充凸包区域（黑色半透明）
    #             hull_points = selected_features_2d[hull.vertices]
    #             hull_polygon = patches.Polygon(hull_points, alpha=0.15, facecolor='black', 
    #                                          edgecolor='black', linewidth=3)
    #             plt.gca().add_patch(hull_polygon)
                
    #             print(f"绘制了包含 {len(selected_features_2d)} 个选择点的凸包轮廓")
                
    #         except Exception as e:
    #             print(f"无法绘制凸包: {e}")
    #             # 如果凸包失败，画圆形轮廓
    #             center = np.mean(selected_features_2d, axis=0)
    #             distances = np.linalg.norm(selected_features_2d - center, axis=1)
    #             radius = np.max(distances) * 1.2
                
    #             circle = patches.Circle(center, radius, alpha=0.15, facecolor='black', 
    #                                   edgecolor='black', linewidth=3, fill=False)
    #             plt.gca().add_patch(circle)
    #             print(f"绘制了包含 {len(selected_features_2d)} 个选择点的圆形轮廓")
        
    #     elif len(selected_features_2d) >= 1:
    #         # 如果点太少，画圆圈标记每个点
    #         for point in selected_features_2d:
    #             circle = patches.Circle(point, radius=3, alpha=0.3, facecolor='black', 
    #                                   edgecolor='black', linewidth=2)
    #             plt.gca().add_patch(circle)
    #         print(f"为 {len(selected_features_2d)} 个选择点绘制了圆圈标记")
    
    # # plt.title(f't-SNE Visualization: {dataset_name} (R {round_idx + 1}) with Selection', 
    # #           fontsize=24, fontfamily='Times New Roman')
    # # plt.xlabel('t-SNE Dimension 1', fontsize=24, fontfamily='Times New Roman')
    # # plt.ylabel('t-SNE Dimension 2', fontsize=24, fontfamily='Times New Roman')
    
    # # 设置刻度标签字体为新罗马，大小为23
    # plt.xticks(fontfamily='Times New Roman', fontsize=23)
    # plt.yticks(fontfamily='Times New Roman', fontsize=23)
    
    # legend = plt.legend(loc='upper left', markerscale=2)
    # legend.set_title('')
    # for text in legend.get_texts():
    #     text.set_fontsize(23)
    #     text.set_fontfamily('Times New Roman')
    
    # plt.tight_layout()
    
    # # 保存图像
    # filename = f'i2b2_{dataset_name}_tsne_round_{round_idx}_with_selection.png'
    # plt.savefig(filename, dpi=300, bbox_inches='tight')
    # plt.close()

    # print(f"带选择轮廓的图像已保存: {filename}")

    # # 输出标签统计信息
    # print("\n标签统计:")
    # for label in unique_labels:
    #     count = np.sum(labels == label)
    #     print(f"  标签 {label}: {count} 个样本")
    
    # if selected_size > 0:
    #     print(f"选择的样本数量: {selected_size}")

################################################################################当前数据集过当前模型的可视化#########################################################################
def save_current_features_and_labels(round_idx, data_name, downsample_factor=0.1, trainer=None, dataloader_train=None):
    """
    修正版的特征保存和标签提取函数 - 包含所有标签，对标签0进行下采样
    """
    all_features = []
    all_y = []
    all_unique_labels_list = set()
        
    with torch.no_grad():
        trainer.model.eval()
        for batch_idx, (X, y) in enumerate(dataloader_train):
            X, y = X.cuda(), y.cuda()
            
            # 获取模型输出
            trainer.batch_forward(X)
            
            # 提取特征
            features = trainer.all_features[1][-1]
            features = features.view(-1, features.size(-1)).cpu()
            
            # 重塑标签
            y = y.view(-1).cpu()
            
            # 过滤掉填充标签 (-100)，保留所有有效标签
            valid_mask = (y != -100)
            
            valid_features = features[valid_mask]
            valid_y = y[valid_mask]
            
            if valid_features.size(0) == 0:
                continue
            
            # 对标签0进行下采样（与第二个函数保持一致的逻辑）
            zero_indices = (valid_y == 0)
            if zero_indices.sum() > 0:
                zero_features = valid_features[zero_indices]
                zero_labels = valid_y[zero_indices]
                
                # 计算需要采样的数量
                n_samples = max(1, int(zero_features.size(0) * downsample_factor))
                
                if n_samples > 0 and n_samples < zero_features.size(0):
                    # 随机采样标签0的数据
                    sampled_indices = torch.randperm(zero_features.size(0))[:n_samples]
                    sampled_features = zero_features[sampled_indices]
                    sampled_labels = zero_labels[sampled_indices]
                    
                    # 合并非零标签和采样后的零标签
                    valid_features = torch.cat([valid_features[~zero_indices], sampled_features], dim=0)
                    valid_y = torch.cat([valid_y[~zero_indices], sampled_labels], dim=0)
                    
                    # print(f"标签0下采样: 原始 {zero_features.size(0)} -> 采样 {n_samples}")
            
            all_features.append(valid_features)
            all_y.append(valid_y)
            all_unique_labels_list.update(valid_y.tolist())
        
        # 合并当前dataloader的所有特征
        if all_features:
            all_features = torch.cat(all_features, dim=0).numpy()
            all_y = torch.cat(all_y, dim=0).numpy()

            print(f"Round {round_idx + 1}, Unique labels: {sorted(all_unique_labels_list)}")
            print(f"Features shape: {all_features.shape}, Labels shape: {all_y.shape}")
            
            # 输出标签分布统计
            unique_labels_final = np.unique(all_y)
            print("最终标签分布:")
            for label in sorted(unique_labels_final):
                count = np.sum(all_y == label)
                print(f"  标签 {label}: {count} 个样本")
            
            # 标准化特征
            scaler = StandardScaler()
            all_features_normalized = scaler.fit_transform(all_features)
            
            # 调用绘图函数
            plot_current_feature(data_name, all_features_normalized, all_y, round_idx)

def plot_current_feature(dataset_name, features, labels, round_idx):
    """
    修正版的绘图函数 - 支持所有标签
    """
    if features.shape[0] == 0:
        print("No features to plot!")
        return
    
    print(f"Total features shape: {features.shape}")
    print(f"Total labels shape: {labels.shape}")
    print(f"Unique labels: {sorted(np.unique(labels))}")
    
    # 动态调整perplexity
    n_samples = features.shape[0]
    perplexity = min(30, max(5, n_samples // 10))
    
    print(f"Using perplexity: {perplexity}")
    
    # t-SNE降维
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, n_iter=1000)
    features_2d = tsne.fit_transform(features)
    
    # 创建图表
    plt.figure(figsize=(14, 10))
    
    # 为所有可能的标签创建固定颜色映射
    unique_labels = sorted(np.unique(labels))
    n_labels = len(unique_labels)
    
    # 使用更多颜色以支持更多标签
    custom_colors = [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', 
        '#8c6bb1', '#e7ba52', '#6e016b', '#f1a340', '#a20056', '#ff5e00', '#1d91c0', '#6a3d9a', '#ffbb78', '#b15928',
        '#e6ab02', '#ff4040', '#36a9e1', '#30a7d7', '#9d2982', '#f1c6b3', '#2f5680', '#ed9b63', '#7a4192', '#8f5a1b', 
        '#8d9938', '#a31b0e', '#fbb13c', '#ff4500', '#ce5d50', '#0173c7', '#24b700', '#e28e4e', '#63b1e0', '#b6368b'
    ]
    
    # 创建标签到颜色的映射
    label_to_color = {}
    for i, label in enumerate(unique_labels):
        label_to_color[label] = custom_colors[i % len(custom_colors)]
    
    # 为每个标签绘制散点图
    for label in unique_labels:
        label_mask = (labels == label)
        if np.any(label_mask):
            plt.scatter(
                features_2d[label_mask, 0], 
                features_2d[label_mask, 1],
                c=label_to_color[label], 
                label=f'L {label}', 
                alpha=0.7,
                s=60,
                edgecolors='white',
                linewidth=0.5
            )
    
    # plt.title(f't-SNE Visualization: {dataset_name} (R {round_idx + 1})', fontsize=24, fontfamily='Times New Roman')
    # plt.xlabel('t-SNE Dimension 1', fontsize=24, fontfamily='Times New Roman')
    # plt.ylabel('t-SNE Dimension 2', fontsize=24, fontfamily='Times New Roman')
    
    # 设置刻度标签字体为等线，大小为23
    plt.xticks(fontfamily='Times New Roman', fontsize=23)
    plt.yticks(fontfamily='Times New Roman', fontsize=23)
    
    # 添加图例
    legend = plt.legend(loc='upper left', markerscale=2)
    legend.set_title('')
    for text in legend.get_texts():
        text.set_fontsize(23)
        text.set_fontfamily('Times New Roman')
        
    plt.tight_layout()
    
    # 保存图像
    plt.savefig(f'i2b2_{dataset_name}_tsne_round_{round_idx}_all_labels-OT.png', 
                dpi=300, bbox_inches='tight')
    plt.close()

    print(f"图像已保存: i2b2_{dataset_name}_tsne_round_{round_idx}_all_labels-OT.png")

    # 输出标签统计信息
    print("\n标签统计:")
    for label in unique_labels:
        count = np.sum(labels == label)
        print(f"  标签 {label}: {count} 个样本")

def save_current_features_and_labels_all(round_idx, data_name, downsample_factor=0.1,trainer=None, dataloader_train=None):
    """
    修正版的特征保存和标签提取函数 - 包含所有标签
    """
    all_features = []
    all_y = []
    all_unique_labels_list = set()
        
    with torch.no_grad():
        trainer.model.eval()
        for batch_idx, (X, y) in enumerate(dataloader_train):
            X, y = X.cuda(), y.cuda()
            
            # 获取模型输出
            trainer.batch_forward(X)
            
            # 提取特征
            features = trainer.all_features[1][-1]
            features = features.view(-1, features.size(-1)).cpu()
            
            # 重塑标签
            y = y.view(-1).cpu()
            
            # 过滤掉填充标签 (-100)，保留所有有效标签
            valid_mask = (y != -100)
            
            valid_features = features[valid_mask]
            valid_y = y[valid_mask]
            
            if valid_features.size(0) == 0:
                continue
            all_features.append(valid_features)
            all_y.append(valid_y)
            all_unique_labels_list.update(valid_y.tolist())
        
        # 合并当前dataloader的所有特征
        if all_features:
            all_features = torch.cat(all_features, dim=0).numpy()
            all_y = torch.cat(all_y, dim=0).numpy()

            print(f"Round {round_idx + 1}, Unique labels: {sorted(all_unique_labels_list)}")
            print(f"Features shape: {all_features.shape}, Labels shape: {all_y.shape}")
            
            # 标准化特征
            scaler = StandardScaler()
            all_features_normalized = scaler.fit_transform(all_features)
            
            # 调用绘图函数
            plot_current_feature_all(data_name, all_features_normalized, all_y, round_idx)


def plot_current_feature_all(dataset_name, features, labels, round_idx):
    """
    修正版的绘图函数 - 支持所有标签
    """
    if features.shape[0] == 0:
        print("No features to plot!")
        return
    
    print(f"Total features shape: {features.shape}")
    print(f"Total labels shape: {labels.shape}")
    print(f"Unique labels: {sorted(np.unique(labels))}")
    
    # 动态调整perplexity
    n_samples = features.shape[0]
    perplexity = min(30, max(5, n_samples // 10))
    
    print(f"Using perplexity: {perplexity}")
    
    # t-SNE降维
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, n_iter=1000)
    features_2d = tsne.fit_transform(features)
    
    # 创建图表
    plt.figure(figsize=(14, 10))
    
    # 为所有可能的标签创建固定颜色映射
    unique_labels = sorted(np.unique(labels))
    n_labels = len(unique_labels)
    
    # 使用更多颜色以支持更多标签
    custom_colors = [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', 
        '#8c6bb1', '#e7ba52', '#6e016b', '#f1a340', '#a20056', '#ff5e00', '#1d91c0', '#6a3d9a', '#ffbb78', '#b15928',
        '#e6ab02', '#ff4040', '#36a9e1', '#30a7d7', '#9d2982', '#f1c6b3', '#2f5680', '#ed9b63', '#7a4192', '#8f5a1b', 
        '#8d9938', '#a31b0e', '#fbb13c', '#ff4500', '#ce5d50', '#0173c7', '#24b700', '#e28e4e', '#63b1e0', '#b6368b'
    ]
    
    # 创建标签到颜色的映射
    label_to_color = {}
    for i, label in enumerate(unique_labels):
        label_to_color[label] = custom_colors[i % len(custom_colors)]
    
    # 为每个标签绘制散点图
    for label in unique_labels:
        label_mask = (labels == label)
        if np.any(label_mask):
            plt.scatter(
                features_2d[label_mask, 0], 
                features_2d[label_mask, 1],
                c=label_to_color[label], 
                label=f'L {label}', 
                alpha=0.7,
                s=60,
                edgecolors='white',
                linewidth=0.5
            )
    
    plt.title(f't-SNE Visualization: {dataset_name} (R {round_idx + 1})', fontsize=24, fontfamily='Times New Roman')
    plt.xlabel('t-SNE Dimension 1', fontsize=24, fontfamily='Times New Roman')
    plt.ylabel('t-SNE Dimension 2', fontsize=24, fontfamily='Times New Roman')
    
    # 设置刻度标签字体为等线，大小为23
    plt.xticks(fontfamily='DengXian', fontsize=23)
    plt.yticks(fontfamily='DengXian', fontsize=23)
    
    # 优化图例 - 如果标签太多，分列显示
    if len(unique_labels) > 10:
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8, ncol=2, prop={'family': 'Times New Roman'})
    else:
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10, prop={'family': 'Times New Roman'})
    
    plt.tight_layout()
    
    # 保存图像
    plt.savefig(f'i2b2_{dataset_name}_tsne_round_{round_idx}_all_labels-OT.png', 
                dpi=300, bbox_inches='tight')
    plt.close()

    print(f"图像已保存: i2b2_{dataset_name}_tsne_round_{round_idx}_all_labels-OT.png")

    # 输出标签统计信息
    print("\n标签统计:")
    for label in unique_labels:
        count = np.sum(labels == label)
        print(f"  标签 {label}: {count} 个样本")

# 使用案例
# save_current_features_and_labels(round_idx=0,data_name="train",downsample_factor=0.1,trainer=trainer,dataloader_train=dataloader_train)

################################################################################不同数据集同一模型#########################################################################
def save_features_and_labels(all_data, round_idx, data_name, downsample_factor=0.1,trainer=None,selected_embeddings=None, selected_labels=None):
    """
    修正版的特征保存和标签提取函数
    """
    all_features = []
    all_y = []
    all_unique_labels_list = []
    
    # 全局特征列表，用于统一标准化
    global_features_list = []
    global_labels_list = []
    
    for dataloader_idx, dataloader in enumerate(all_data):
        # 获取当前数据集对应的特征分布和标签
        round_features = []
        round_y = []
        unique_labels = set()
        
        with torch.no_grad():
            trainer.model.eval()
            
            for batch_idx, (X, y) in enumerate(dataloader):
                X, y = X.cuda(), y.cuda()
                
                # 获取模型输出
                trainer.batch_forward(X)
                
                # 提取特征
                features = trainer.all_features[1][-1]
                features = features.view(-1, features.size(-1)).cpu()
                
                # 重塑标签
                y = y.view(-1).cpu()
                
                # 一次性过滤：只保留目标标签 0,1,2,3,4
                target_labels = torch.tensor([0, 1, 2, 3, 4])
                valid_mask = torch.isin(y, target_labels)
                
                valid_features = features[valid_mask]
                valid_y = y[valid_mask]
                
                if valid_features.size(0) == 0:
                    continue
                
                # 对标签0进行下采样
                zero_indices = (valid_y == 0)
                if zero_indices.sum() > 0:
                    zero_features = valid_features[zero_indices]
                    zero_labels = valid_y[zero_indices]
                    
                    n_samples = max(1, int(zero_features.size(0) * downsample_factor))
                    
                    if n_samples > 0 and n_samples < zero_features.size(0):
                        # 随机采样
                        sampled_indices = torch.randperm(zero_features.size(0))[:n_samples]
                        sampled_features = zero_features[sampled_indices]
                        sampled_labels = zero_labels[sampled_indices]
                        
                        # 合并非零标签和采样后的零标签
                        valid_features = torch.cat([valid_features[~zero_indices], sampled_features], dim=0)
                        valid_y = torch.cat([valid_y[~zero_indices], sampled_labels], dim=0)
                
                round_features.append(valid_features)
                round_y.append(valid_y)
                unique_labels.update(valid_y.tolist())
        
        # 合并当前dataloader的所有特征
        if round_features:
            round_features = torch.cat(round_features, dim=0)
            round_y = torch.cat(round_y, dim=0)
            
            global_features_list.append(round_features)
            global_labels_list.append(round_y)
            
            print(f"Round {round_idx + 1}, Dataset {dataloader_idx + 1} - Unique labels: {sorted(unique_labels)}")
            print(f"Features shape: {round_features.shape}, Labels shape: {round_y.shape}")
            # 处理选择的数据
            selected_features_for_tsne = None
            if selected_embeddings is not None and selected_labels is not None:
                print(f"处理选择的数据: {len(selected_embeddings)} 个样本")
                
                # 提取选择数据的特征
                selected_features_list = []
                selected_labels_flat = []
                
                with torch.no_grad():
                    trainer.model.eval()
                    for i, (embedding, labels) in enumerate(zip(selected_embeddings, selected_labels)):
                        # 将embedding转换为tensor
                        if isinstance(embedding, list):
                            embedding_tensor = torch.tensor([embedding]).cuda()
                        else:
                            embedding_tensor = embedding.unsqueeze(0).cuda()
                        
                        # 获取特征
                        trainer.batch_forward(embedding_tensor)
                        features = trainer.all_features[1][-1]  # [1, seq_len, hidden_dim]
                        features_flat = features.view(-1, features.shape[-1]).cpu().numpy()
                        
                        # 处理标签
                        if isinstance(labels, list):
                            labels_array = np.array(labels)
                        else:
                            labels_array = labels
                        
                        # 只保留非-100和非0的标签位置
                        valid_mask = (labels_array != -100) & (labels_array != 0)
                        if np.any(valid_mask):
                            valid_features = features_flat[valid_mask]
                            valid_labels = labels_array[valid_mask]
                            
                            selected_features_list.append(valid_features)
                            selected_labels_flat.extend(valid_labels)
                
                if selected_features_list:
                    selected_features_for_tsne = np.concatenate(selected_features_list, axis=0)
                    print(f"选择的特征形状: {selected_features_for_tsne.shape}")
            
    # 统一标准化所有特征
    if global_features_list:
        # 合并所有特征进行全局标准化
        # 全局标准化
        scaler = StandardScaler()
        all_features_raw = torch.cat(global_features_list, dim=0).numpy()
        all_labels_raw = torch.cat(global_labels_list, dim=0).numpy()
        all_features_normalized = scaler.fit_transform(all_features_raw)
        selected_features_normalized = scaler.transform(selected_features_for_tsne)
        # 重新分割特征
        start_idx = 0
        for i, features_tensor in enumerate(global_features_list):
            end_idx = start_idx + features_tensor.size(0)
            normalized_features = all_features_normalized[start_idx:end_idx]
            labels = global_labels_list[i].numpy()
            
            all_features.append(normalized_features)
            all_y.append(labels)
            all_unique_labels_list.append(set(labels.tolist()))
            
            start_idx = end_idx
    
    if all_features:
        plot_feature(data_name, all_features, all_y,round_idx)
        #绘制动态词典数据
        # 带有黑色轮廓的动态词典数据绘图


def plot_feature(dataset_name, all_features, all_y,round_idx):
    # 将所有轮次的特征和标签拼接起来
    all_features_combined = np.concatenate(all_features, axis=0)  # (num_valid_tokens, feature_dim)
    all_y_combined = np.concatenate(all_y, axis=0)  # (num_valid_tokens,)

    # 使用 t-SNE 将所有特征降维到 2D
    tsne = TSNE(n_components=2, random_state=42, perplexity=50)
    features_2d = tsne.fit_transform(all_features_combined)

    # 绘制 t-SNE 散点图
    plt.figure(figsize=(12, 8))

    # 为每个标签创建不同的颜色
    # color_cycle = itertools.cycle(plt.cm.tab20.colors)
    custom_colors_40 = [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', 
        '#8c6bb1', '#e7ba52', '#6e016b', '#f1a340', '#a20056', '#ff5e00', '#1d91c0', '#6a3d9a', '#ffbb78', '#b15928',
        '#e6ab02', '#ff4040', '#36a9e1', '#30a7d7', '#9d2982', '#f1c6b3', '#2f5680', '#ed9b63', '#7a4192', '#8f5a1b', 
        '#8d9938', '#a31b0e', '#fbb13c', '#ff4500', '#ce5d50', '#0173c7', '#24b700', '#e28e4e', '#63b1e0', '#b6368b'
    ]
    color_cycle = itertools.cycle(custom_colors_40)
    def get_next_colors(n=3):
        return [next(color_cycle) for _ in range(n)]
    # 为每一轮数据绘制散点图
    start_idx = 0
    end_idx = 0
    for i, (features, labels) in enumerate(zip(all_features, all_y)):
        # 降维后的特征
        end_idx = start_idx + features.shape[0]
        features_2d_batch = features_2d[start_idx:end_idx]
        print(features_2d_batch.shape)
        start_idx = end_idx
        labels_batch = labels
        # 为每个批次生成新的标签颜色映射
        unique_labels_batch = np.unique(labels_batch)
        label_to_color_batch = {label: color for label, color in zip(unique_labels_batch, get_next_colors(len(unique_labels_batch)))}

        # 绘制每个标签的点
        for label in np.unique(labels_batch):
            label_mask = (labels_batch == label)
            plt.scatter(features_2d_batch[label_mask, 0], features_2d_batch[label_mask, 1],
                        color=label_to_color_batch[label], label=f'B {i + 1}, L {label}', alpha=0.6)

    # 添加图例
    legend = plt.legend(loc='upper left', markerscale=2)
    legend.set_title('')
    for text in legend.get_texts():
        text.set_fontsize(23)
        text.set_fontfamily('Times New Roman')

    # 设置刻度标签字体为Times New Roman，大小与图例一致
    plt.xticks(fontfamily='Times New Roman', fontsize=23)
    plt.yticks(fontfamily='Times New Roman', fontsize=23)

    # 保存图像为 PNG 文件
    plt.savefig(f'i2b2_tsne_{round_idx}-tsne.png', dpi=300, bbox_inches='tight')
    plt.close()
# # save_features_and_labels(all_data=all_train_data, round_idx=iteration,data_name="train",downsample_factor=0.1)
# # save_features_and_labels(all_data=[dataloader_test_cumul],round_idx=iteration,data_name="test",downsample_factor=0.1)

###############################################################################对挑选出来的数据进行轮廓可视化#########################################################################################################
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from scipy.spatial import ConvexHull
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap
import torch
from collections import defaultdict
import os

def save_features_and_labels_with_selection_contour(all_data, round_idx, data_name="train", 
                                                   downsample_factor=0.1, trainer=None, 
                                                   selected_embeddings=None, selected_labels=None,
                                                   save_dir="tsne_with_selection"):
    """
    保存特征和标签的t-SNE可视化，并在图上标出每轮挑选的数据轮廓
    
    Args:
        all_data: 所有轮次的数据
        round_idx: 当前轮次
        data_name: 数据名称
        downsample_factor: 下采样因子
        trainer: 训练器
        selected_embeddings: 当前轮次挑选的样本embeddings
        selected_labels: 当前轮次挑选的样本labels
        save_dir: 保存目录
    """
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # 收集所有数据的特征和标签
    all_features = []
    all_y = []
    all_round_info = []  # 记录每个样本来自哪一轮
    
    with torch.no_grad():
        trainer.model.eval()
        
        for data_round, dataloader in enumerate(all_data[:round_idx+1]):
            round_features = []
            round_labels = []
            
            for X, y in dataloader:
                X, y = X.cuda(), y.cuda()
                trainer.batch_forward(X)
                
                # 获取特征
                features = trainer.all_features[1][-1]  # [batch_size, seq_len, hidden_dim]
                
                # 展平
                batch_size, seq_len, hidden_dim = features.shape
                features_flat = features.view(-1, hidden_dim).cpu().numpy()
                y_flat = y.view(-1).cpu().numpy()
                
                # 过滤有效标签
                valid_mask = (y_flat != -100)
                features_valid = features_flat[valid_mask]
                y_valid = y_flat[valid_mask]
                
                if len(features_valid) > 0:
                    round_features.append(features_valid)
                    round_labels.append(y_valid)
            
            if round_features:
                round_features = np.concatenate(round_features, axis=0)
                round_labels = np.concatenate(round_labels, axis=0)
                
                # 下采样
                if downsample_factor < 1.0:
                    n_samples = int(len(round_features) * downsample_factor)
                    indices = np.random.choice(len(round_features), n_samples, replace=False)
                    round_features = round_features[indices]
                    round_labels = round_labels[indices]
                
                all_features.append(round_features)
                all_y.append(round_labels)
                all_round_info.extend([data_round] * len(round_features))
    
    if not all_features:
        print("没有找到有效的特征数据")
        return
    
    # 合并所有特征和标签
    all_features = np.concatenate(all_features, axis=0)
    all_y = np.concatenate(all_y, axis=0)
    all_round_info = np.array(all_round_info)
    
    # 标准化特征
    scaler = StandardScaler()
    all_features_scaled = scaler.fit_transform(all_features)
    
    # 处理挑选的数据
    selected_features_scaled = None
    if selected_embeddings is not None and selected_labels is not None:
        # 将选中的embedding转换为特征
        selected_features = []
        with torch.no_grad():
            trainer.model.eval()
            for embedding in selected_embeddings:
                # 转换为tensor
                if isinstance(embedding, list):
                    embedding_tensor = torch.tensor([embedding]).cuda()
                else:
                    embedding_tensor = embedding.unsqueeze(0).cuda()
                
                # 获取特征
                trainer.batch_forward(embedding_tensor)
                features = trainer.all_features[1][-1]  # [1, seq_len, hidden_dim]
                features_flat = features.view(-1, features.shape[-1]).cpu().numpy()
                
                # 只取有效部分（根据labels长度）
                if isinstance(selected_labels[len(selected_features)], list):
                    valid_len = len([l for l in selected_labels[len(selected_features)] if l != -100])
                    features_valid = features_flat[:valid_len]
                    selected_features.append(features_valid)
        
        if selected_features:
            selected_features = np.concatenate(selected_features, axis=0)
            selected_features_scaled = scaler.transform(selected_features)
    
    # 执行t-SNE
    print(f"正在执行t-SNE降维，数据点数量: {len(all_features_scaled)}")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(all_features_scaled)//4))
    
    # 如果有选中的数据，一起降维
    if selected_features_scaled is not None:
        combined_features = np.concatenate([all_features_scaled, selected_features_scaled], axis=0)
        combined_tsne = tsne.fit_transform(combined_features)
        
        # 分离结果
        all_tsne = combined_tsne[:len(all_features_scaled)]
        selected_tsne = combined_tsne[len(all_features_scaled):]
    else:
        all_tsne = tsne.fit_transform(all_features_scaled)
        selected_tsne = None
    
    # 创建图形
    plt.figure(figsize=(15, 12))
    
    # 定义颜色
    unique_labels = np.unique(all_y)
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
    color_map = dict(zip(unique_labels, colors))
    
    # 绘制所有数据点，按轮次用不同透明度
    for round_num in range(round_idx + 1):
        round_mask = all_round_info == round_num
        round_tsne = all_tsne[round_mask]
        round_labels = all_y[round_mask]
        
        # 透明度随轮次递减
        alpha = 0.3 + 0.4 * (round_num / max(1, round_idx))
        
        for label in unique_labels:
            label_mask = round_labels == label
            if np.any(label_mask):
                label_points = round_tsne[label_mask]
                plt.scatter(label_points[:, 0], label_points[:, 1], 
                          c=[color_map[label]], alpha=alpha, s=20,
                          label=f'Label {label} (Round {round_num+1})' if round_num == round_idx else "")
    
    # 如果有选中的数据，画出轮廓
    if selected_tsne is not None and len(selected_tsne) > 0:
        # 画选中数据的点
        plt.scatter(selected_tsne[:, 0], selected_tsne[:, 1], 
                   c='red', s=100, alpha=0.8, marker='*', 
                   label=f'Selected in Round {round_idx+1}', edgecolor='black', linewidth=1)
        
        # 画凸包轮廓
        if len(selected_tsne) >= 3:  # 至少需要3个点才能形成凸包
            try:
                hull = ConvexHull(selected_tsne)
                # 画凸包边界
                for simplex in hull.simplices:
                    plt.plot(selected_tsne[simplex, 0], selected_tsne[simplex, 1], 
                           'r-', linewidth=2, alpha=0.8)
                
                # 填充凸包区域
                hull_points = selected_tsne[hull.vertices]
                hull_polygon = patches.Polygon(hull_points, alpha=0.2, facecolor='red', 
                                             edgecolor='red', linewidth=2)
                plt.gca().add_patch(hull_polygon)
                
            except Exception as e:
                print(f"无法绘制凸包: {e}")
                # 如果凸包失败，画一个圆形轮廓
                center = np.mean(selected_tsne, axis=0)
                distances = np.linalg.norm(selected_tsne - center, axis=1)
                radius = np.max(distances) * 1.1
                circle = patches.Circle(center, radius, alpha=0.2, facecolor='red', 
                                      edgecolor='red', linewidth=2, fill=False)
                plt.gca().add_patch(circle)
        
        elif len(selected_tsne) >= 1:
            # 如果点太少，画圆圈标记
            for point in selected_tsne:
                circle = patches.Circle(point, radius=2, alpha=0.3, facecolor='red', 
                                      edgecolor='red', linewidth=2)
                plt.gca().add_patch(circle)
    
    plt.title(f't-SNE visualization - Round {round_idx+1}\n'
              f'Total samples: {len(all_features_scaled)}, '
              f'Selected: {len(selected_tsne) if selected_tsne is not None else 0}')
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    
    # 图例
    handles, labels = plt.gca().get_legend_handles_labels()
    # 只保留最新轮次的标签和选中数据的标签
    unique_labels_legend = []
    unique_handles_legend = []
    for handle, label in zip(handles, labels):
        if 'Selected' in label or f'Round {round_idx+1}' in label:
            if label not in unique_labels_legend:
                unique_labels_legend.append(label)
                unique_handles_legend.append(handle)
    
    if unique_handles_legend:
        plt.legend(unique_handles_legend, unique_labels_legend, bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    
    # 保存图片
    filename = f'{data_name}_tsne_round_{round_idx+1}_with_selection.png'
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"t-SNE图已保存到: {save_path}")
    
    # 保存选中数据的统计信息
    if selected_labels is not None:
        stats_file = os.path.join(save_dir, f'selection_stats_round_{round_idx+1}.txt')
        with open(stats_file, 'w', encoding='utf-8') as f:
            f.write(f"Round {round_idx+1} Selection Statistics\n")
            f.write("="*50 + "\n\n")
            
            # 统计选中数据的标签分布
            selected_flat_labels = []
            for labels in selected_labels:
                if isinstance(labels, list):
                    selected_flat_labels.extend([l for l in labels if l != -100 and l != 0])
                else:
                    if labels != -100 and labels != 0:
                        selected_flat_labels.append(labels)
            
            label_counts = defaultdict(int)
            for label in selected_flat_labels:
                label_counts[label] += 1
            
            f.write(f"Selected samples: {len(selected_embeddings) if selected_embeddings else 0}\n")
            f.write(f"Selected tokens: {len(selected_flat_labels)}\n")
            f.write(f"Label distribution: {dict(label_counts)}\n")
            
        print(f"选择统计已保存到: {stats_file}")


def save_selection_evolution(all_selections_by_round, all_data, trainer, save_dir="selection_evolution"):
    """
    保存所有轮次选择数据的演化过程
    
    Args:
        all_selections_by_round: 每轮选择的数据 {round_idx: (embeddings, labels)}
        all_data: 所有轮次的数据
        trainer: 训练器
        save_dir: 保存目录
    """
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # 为每一轮创建包含所有历史选择的图
    for current_round in range(len(all_selections_by_round)):
        plt.figure(figsize=(18, 12))
        
        # 创建子图网格
        n_rounds = current_round + 1
        cols = min(3, n_rounds)
        rows = (n_rounds + cols - 1) // cols
        
        for round_idx in range(n_rounds):
            plt.subplot(rows, cols, round_idx + 1)
            
            # 获取该轮的选择数据
            if round_idx in all_selections_by_round:
                selected_embeddings, selected_labels = all_selections_by_round[round_idx]
                
                # 简化版本的单轮可视化
                save_features_and_labels_with_selection_contour(
                    all_data, round_idx, f"evolution_round_{round_idx+1}", 
                    downsample_factor=0.05, trainer=trainer,
                    selected_embeddings=selected_embeddings, 
                    selected_labels=selected_labels,
                    save_dir=save_dir
                )
        
        plt.suptitle(f'Selection Evolution - Up to Round {current_round+1}')
        plt.tight_layout()
        
        evolution_path = os.path.join(save_dir, f'evolution_up_to_round_{current_round+1}.png')
        plt.savefig(evolution_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"演化图已保存到: {evolution_path}")