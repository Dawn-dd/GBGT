import os
import numpy as np
from omegaconf import DictConfig
from alter.dataset.abide import load_abide_data
from .granular_brain_constructor import GranularBrainConstructor

def load_abide_granules(cfg: DictConfig, cache_path: str = "ABIDE_granules.npy"):
    """加载预计算的ABIDE粒球"""
    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            f"粒球文件不存在: {cache_path}\n"
            f"请先运行: python -m alter.dataset.abide_granules"
        )
    
    granule_data = np.load(cache_path, allow_pickle=True).item()
    
    if isinstance(granule_data, dict) and 'granules' in granule_data:
        return granule_data 
    else:
        return {
            'granules': granule_data,
            'sample_ids': list(range(len(granule_data))),
            'metadata': {}
        }


def build_and_save_granules(cfg: DictConfig, 
                            output_path: str = "ABIDE_granules.npy",
                            homogeneity_threshold: float = 0.70,
                            max_split_depth: int = 4,
                            min_granule_size: int = 5):
    """构建并保存ABIDE粒球数据"""
    

    
    # 加载数据
    print(f"加载 ABIDE 数据...")
    final_timeseires, final_pearson, labels, site = load_abide_data(cfg)
    N, node_num, T = final_timeseires.shape
    print(f"样本数: {N}, ROI数: {node_num}, 时间点: {T}")
    
    # 初始化构造器
    constructor = GranularBrainConstructor(
        homogeneity_threshold=homogeneity_threshold,
        max_split_depth=max_split_depth,
        min_granule_size=min_granule_size
    )
    
    # 构建粒球
    granule_data = {
        'granules': {},
        'sample_ids': [],
        'metadata': {
            'num_samples': N,
            'num_nodes': node_num,
            'num_timepoints': T,
            'homogeneity_threshold': homogeneity_threshold,
            'max_split_depth': max_split_depth,
            'min_granule_size': min_granule_size
        }
    }
    
    print(f"构建 {N} 个样本的粒球 (threshold={homogeneity_threshold}, depth={max_split_depth})...")
    granule_counts = []
    
    for sid in range(N):
        try:
            ts_np = final_timeseires[sid].numpy()
            corr_np = final_pearson[sid].numpy()
            granules = constructor.build_granules(ts_np, corr_np)
            granule_data['granules'][sid] = granules
            granule_data['sample_ids'].append(sid)
            granule_counts.append(len(granules))
            
            # 每100个样本打印一次进度
            if (sid + 1) % 100 == 0:
                avg_count = np.mean(granule_counts[-100:])
                print(f"  进度: {sid+1}/{N}, 平均粒球数: {avg_count:.1f}")
                
        except Exception as e:
            print(f"  [警告] 样本 {sid} 失败: {e}, 使用全图")
            granule_data['granules'][sid] = [list(range(node_num))]
            granule_data['sample_ids'].append(sid)
            granule_counts.append(1)
    
    # 统计
    granule_counts = np.array(granule_counts)
    all_sizes = []
    for g in granule_data['granules'].values():
        all_sizes.extend([len(granule) for granule in g])
    all_sizes = np.array(all_sizes)
    
    print(f"\n粒球统计:")
    print(f"  粒球数量 - 平均: {granule_counts.mean():.2f}, "
          f"范围: [{granule_counts.min()}, {granule_counts.max()}], "
          f"中位数: {np.median(granule_counts):.0f}")
    print(f"  粒球大小 - 平均: {all_sizes.mean():.1f} ROI, "
          f"范围: [{all_sizes.min()}, {all_sizes.max()}], "
          f"中位数: {np.median(all_sizes):.0f}")
    
    # 保存
    np.save(output_path, granule_data, allow_pickle=True)
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\n保存至: {os.path.abspath(output_path)} ({file_size:.2f} MB)")
    
    # 验证
    loaded = np.load(output_path, allow_pickle=True).item()
    print(f"验证成功: {len(loaded['granules'])} 个样本")
    print(f"示例 - 样本 0: {len(loaded['granules'][0])} 个粒球\n")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    from omegaconf import OmegaConf
    
    project_root = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    # 加载配置
    base_cfg = OmegaConf.load(project_root / "alter" / "conf" / "config.yaml")
    dataset_cfg = OmegaConf.load(project_root / "alter" / "conf" / "dataset" / "ABIDE.yaml")
    cfg = OmegaConf.merge(base_cfg, {"dataset": dataset_cfg})
    
    # 构建并保存
    output_file = str(project_root / "ABIDE_granules.npy")
    build_and_save_granules(
        cfg,
        output_path=output_file,
        homogeneity_threshold=0.70,
        max_split_depth=4,
        min_granule_size=4
    )