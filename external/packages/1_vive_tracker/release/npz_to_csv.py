#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import sys
import os

def npz_to_csv(npz_path, output_csv=None):
    data = np.load(npz_path, allow_pickle=True)
    if output_csv is None:
        output_csv = os.path.splitext(npz_path)[0] + ".csv"
    
    for key in data.files:
        arr = data[key]
        # 处理标量object
        if arr.shape == ():
            val = arr.item()
            csv_name = f"{os.path.splitext(output_csv)[0]}_{key}.csv"
            with open(csv_name, 'w', encoding='utf-8') as f:
                f.write(str(val))
            print(f"Saved scalar {key} to {csv_name}")
        # 1维或2维直接保存（不使用pandas）
        elif arr.ndim == 1 or arr.ndim == 2:
            csv_name = output_csv if len(data.files) == 1 else f"{os.path.splitext(output_csv)[0]}_{key}.csv"
            np.savetxt(csv_name, arr, delimiter=',', fmt='%s')
            print(f"Saved {key} to {csv_name}")
        # object类型的数组
        elif arr.dtype == object:
            csv_name = f"{os.path.splitext(output_csv)[0]}_{key}_object.csv"
            with open(csv_name, 'w', encoding='utf-8') as f:
                for i, item in enumerate(arr):
                    f.write(f"{i},{repr(item)}\n")
            print(f"Saved object array {key} to {csv_name}")
        else:
            print(f"跳过 {key}，维度为{arr.ndim}，请手动处理。")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python npz_to_csv.py <npz文件路径> [输出csv路径]")
        sys.exit(1)
    npz_path = sys.argv[1]
    output_csv = sys.argv[2] if len(sys.argv) > 2 else None
    npz_to_csv(npz_path, output_csv)