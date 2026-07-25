# RAPT-GNN Experimental Results (auto-generated / 自动生成)


Demo scale: 3,000 nodes / 100,000 events / 365 days; 3 seeds {42, 2023, 2024}; temporal splits 1–240/241–300/301–365; leakage-free (A_r from train window only).


## Table 5 (planned): Detection results on ASC-Sim
| Method | Accuracy | Precision | Recall | F1 | AUC |
| --- | --- | --- | --- | --- | --- |
| IF | 0.729 | 0.380 | 0.242 | 0.296 | 0.625 |
| LSTM-AE | 0.775 | 0.533 | 0.340 | 0.415 | 0.707 |
| GCN | 0.763 ± 0.032 | 0.507 ± 0.050 | 0.608 ± 0.061 | 0.548 ± 0.011 | 0.786 ± 0.009 |
| GAT | 0.741 ± 0.014 | 0.462 ± 0.021 | 0.593 ± 0.027 | 0.519 ± 0.011 | 0.785 ± 0.006 |
| TGAT | 0.782 ± 0.047 | 0.570 ± 0.097 | 0.560 ± 0.091 | 0.549 ± 0.012 | 0.804 ± 0.005 |
| TGN | 0.779 ± 0.022 | 0.535 ± 0.046 | 0.548 ± 0.023 | 0.540 ± 0.023 | 0.800 ± 0.008 |
| DySAT | 0.741 ± 0.014 | 0.462 ± 0.021 | 0.593 ± 0.027 | 0.519 ± 0.011 | 0.785 ± 0.006 |
| DyGFormer | 0.393 ± 0.029 | 0.270 ± 0.005 | 0.928 ± 0.039 | 0.418 ± 0.003 | 0.625 ± 0.029 |
| GraphMixer | 0.793 ± 0.132 | 0.626 ± 0.218 | 0.688 ± 0.065 | 0.641 ± 0.156 | 0.830 ± 0.143 |
| RAPT-GNN | **0.886 ± 0.003** | **0.760 ± 0.033** | **0.757 ± 0.042** | **0.757 ± 0.006** | **0.936 ± 0.001** |

Significance: RAPT-GNN vs GraphMixer (strongest baseline): paired t-test t=1.09, p=0.3891


## Table 7 (planned): Risk path recall and early-warning lead time
| Method | RPR-F1 | Avg. lead time (h) |
| --- | --- | --- |
| GCN | 0.024 | 558.627 |
| TGAT | 0.020 | 568.794 |
| DyGFormer | 0.065 | 514.915 |
| RAPT-GNN | **0.041** | **503.467** |


## Table 8 (planned): Ablation results
| Variant | Accuracy | F1 | AUC |
| --- | --- | --- | --- |
| RAPT-GNN | **0.885 ± 0.003** | **0.756 ± 0.006** | **0.936 ± 0.001** |
| w/o RPEM | 0.885 ± 0.001 | 0.754 ± 0.012 | 0.934 ± 0.003 |
| w/o time decay | 0.885 ± 0.002 | 0.764 ± 0.004 | 0.935 ± 0.002 |
| w/o risk weight | 0.886 ± 0.005 | 0.758 ± 0.001 | 0.934 ± 0.001 |
| post-hoc weighting | 0.816 ± 0.061 | 0.607 ± 0.107 | 0.799 ± 0.081 |


## Efficiency (demo scale)
| Method | Train time (s, 3 seeds) |
| --- | --- |
| GCN | 72 |
| GAT | 85 |
| TGAT | 77 |
| TGN | 112 |
| DySAT | 88 |
| DyGFormer | 292 |
| GraphMixer | 30 |
| RAPT-GNN | 514 |