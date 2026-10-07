import h5py
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


def kabsch_alignment(P, Q):
    """使用 Kabsch 算法将 P 对齐到 Q"""
    # 中心化
    P_centered = P - np.mean(P, axis=0)
    Q_centered = Q - np.mean(Q, axis=0)
    # 计算旋转矩阵
    V, S, Wt = np.linalg.svd(np.dot(P_centered.T, Q_centered))
    d = np.linalg.det(np.dot(Wt.T, V.T))
    if d < 0:
        Wt[2, :] *= -1
    R = np.dot(Wt.T, V.T)
    return np.dot(P_centered, R) + np.mean(Q, axis=0)


def calculate_rmsd(P, Q):
    """计算两组坐标间的 RMSD"""
    return np.sqrt(np.mean(np.sum((P - Q) ** 2, axis=1)))


def cluster_frames_misato(h5_path, struct_id, n_clusters=5):
    """Return representative frames without assuming exactly 100 snapshots."""

    with h5py.File(h5_path, 'r') as f:
        group = f[struct_id]
        # 1. 提取坐标与分子边界
        coords = group['trajectory_coordinates'][()]  # (100, N, 3)
        mol_begins = group['molecules_begin_atom_index'][()]

        # 确定配体索引 (通常是最后一个分子)
        lig_start = mol_begins[-1]
        lig_coords = coords[:, lig_start:, :]  # (100, N_lig, 3)

        # 2. 对齐：将所有帧的配体对齐到第一帧 (或活性位点)
        # 这里的简化处理：仅对齐配体本身以观察其内部柔性
        # 在严谨实验中，建议先根据口袋对齐全局坐标，再提取配体坐标
        n_frames = int(lig_coords.shape[0])
        if n_frames < 1:
            raise ValueError(f"{struct_id} has no trajectory frames")
        n_clusters = max(1, min(int(n_clusters), n_frames))
        ref_frame = lig_coords[0]
        aligned_lig = np.zeros_like(lig_coords)
        for i in range(n_frames):
            aligned_lig[i] = kabsch_alignment(lig_coords[i], ref_frame)

        # 3. 计算成对 RMSD 矩阵 (100x100)
        dist_matrix = np.zeros((n_frames, n_frames))
        for i in range(n_frames):
            for j in range(i + 1, n_frames):
                d = calculate_rmsd(aligned_lig[i], aligned_lig[j])
                dist_matrix[i, j] = dist_matrix[j, i] = d

        # 4. 层次聚类 (Ward's method)
        condensed_dist = squareform(dist_matrix)
        Z = linkage(condensed_dist, method='ward')
        clusters = fcluster(Z, t=n_clusters, criterion='maxclust')

        # 5. 寻找每个簇的代表帧 (离簇中心最近的一帧)
        representative_indices = []
        for c in range(1, n_clusters + 1):
            cluster_indices = np.where(clusters == c)[0]
            # 计算该簇内哪一帧到其他帧的距离之和最小 (Medoid)
            sub_dist = dist_matrix[cluster_indices][:, cluster_indices]
            medoid_idx_in_cluster = np.argmin(np.sum(sub_dist, axis=1))
            representative_indices.append(cluster_indices[medoid_idx_in_cluster])

        return sorted(representative_indices), clusters
