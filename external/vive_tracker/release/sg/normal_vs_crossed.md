# Normal vs Crossed（Sandbox 摆放/数据映射约定）

这里的 **normal / crossed** 是指 Step2（`process_data_enhanced3.py`）里把 LiDAR 两路距离数据映射到 `laser_x/laser_z` 的方式。

- **normal（正常摆放）**：不交换两路距离与轴的对应
  - `distance_2 -> laser_z`
  - `distance_3 -> laser_x`
  - 配置：`release/sg/process_config_normal.json`
  - 输出目录：`release/processed_data_normal/run_*/final_coordinates.csv`

- **crossed（交叉摆放）**：交换两路距离与轴的对应（等价于 normal 的 x/z 对调）
  - `distance_2 -> laser_x`
  - `distance_3 -> laser_z`
  - 配置：`release/sg/process_config_crossed.json`
  - 输出目录：`release/processed_data_crossed/run_*/final_coordinates.csv`

## 与 merge 的关系

`release/sg/merge.sh` 需要这两个导出的文件：
- `release/processed_data/final_coordinates_normal.csv`
- `release/processed_data/final_coordinates_crossed.csv`

它们由 `release/sg/normal.sh` 和 `release/sg/crossed.sh` 在 Step2 完成后自动从对应的 `processed_data_normal/processed_data_crossed` 最新 `run_*` 目录复制出来。
