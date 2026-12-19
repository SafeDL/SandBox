#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime

# ===== 在这里用相对路径指明你的三份 CSV =====
GT_CSV_REL = "./data/ground_truth_poses_20250808_211307.csv"
OFF_CSV_REL = "./data/offline_ndt_poses_20250809_165310.csv"
ON_CSV_REL  = "./data/online_ndt_poses_20250808_211307.csv"   # 若没有在线，可留空字符串 ""

# 对齐容忍窗口（毫秒）
TOL_WINDOWS_MS = [10, 20, 50, 100, 200, 500, 1000, 1500, 2500]

# 是否导出 JSON 报告
EXPORT_JSON = True
RESULTS_DIR = "./results"


def human_time(ns):
    s = ns / 1e9
    if abs(s) >= 60:
        return f"{s/60:.3f} min"
    if abs(s) >= 1:
        return f"{s:.3f} s"
    ms = ns / 1e6
    if abs(ms) >= 1:
        return f"{ms:.3f} ms"
    return f"{ns:.0f} ns"


def load_ts(csv_path):
    """
    只读取 timestamp_ns 列，返回如下字典：
    {
        'path': ...,
        'exists': True/False,
        'raw_len': Nraw,
        'is_monotonic': True/False,
        'dup_count': number_of_duplicate_timestamps,
        'ts_sorted': np.ndarray (去重且升序的时间戳，单位 ns),
        't0': 最小 ns,
        't1': 最大 ns,
        'span_ns': t1-t0,
        'median_dt_ns': 中位采样周期,
        'hz_est': 频率估计
    }
    """
    info = {'path': csv_path, 'exists': os.path.exists(csv_path)}
    if not info['exists']:
        return info

    df = pd.read_csv(csv_path)
    if 'timestamp_ns' not in df.columns:
        raise ValueError(f"{csv_path} 缺少列: timestamp_ns")

    ts_raw = df['timestamp_ns'].to_numpy(dtype=np.int64)
    info['raw_len'] = len(ts_raw)
    info['is_monotonic'] = pd.Series(ts_raw).is_monotonic_increasing

    # 升序+去重（保留最后一次，离线情况下较合理）
    ts_sorted = np.sort(ts_raw, kind='mergesort')
    ts_sorted_unique = pd.Series(ts_sorted).drop_duplicates(keep='last').to_numpy(dtype=np.int64)
    info['dup_count'] = len(ts_sorted) - len(ts_sorted_unique)

    info['ts_sorted'] = ts_sorted_unique
    if len(ts_sorted_unique) == 0:
        info.update({'t0': None, 't1': None, 'span_ns': 0, 'median_dt_ns': None, 'hz_est': None})
        return info

    t0 = int(ts_sorted_unique[0]); t1 = int(ts_sorted_unique[-1])
    info['t0'] = t0
    info['t1'] = t1
    info['span_ns'] = t1 - t0

    if len(ts_sorted_unique) >= 3:
        dts = np.diff(ts_sorted_unique)
        med_dt = float(np.median(dts))
        info['median_dt_ns'] = med_dt
        info['hz_est'] = (1e9 / med_dt) if med_dt > 0 else None
    else:
        info['median_dt_ns'] = None
        info['hz_est'] = None

    return info


def overlap_stats(a, b):
    """
    返回两段时间序列的重叠情况（基于各自 t0/t1）
    """
    if a.get('t0') is None or b.get('t0') is None:
        return {'has_overlap': False}
    lo = max(a['t0'], b['t0'])
    hi = min(a['t1'], b['t1'])
    ov = max(0, hi - lo)
    return {
        'has_overlap': ov > 0,
        'overlap_ns': ov,
        'overlap_ratio_a': (ov / a['span_ns']) if a['span_ns'] > 0 else 0.0,
        'overlap_ratio_b': (ov / b['span_ns']) if b['span_ns'] > 0 else 0.0,
        'overlap_window': (lo, hi)
    }


def nearest_diffs_ns(ts_a, ts_b):
    """
    对于 a 中每个时间戳，找 b 中最近的时间戳，返回差值数组 diff = a - b_nearest（单位 ns）。
    要求 ts_a, ts_b 已升序且去重。
    """
    if len(ts_a) == 0 or len(ts_b) == 0:
        return np.array([], dtype=np.int64)

    # 二分查找找到插入位置
    idx = np.searchsorted(ts_b, ts_a, side='left')
    idx0 = np.clip(idx - 1, 0, len(ts_b) - 1)
    idx1 = np.clip(idx,     0, len(ts_b) - 1)

    diff0 = ts_a - ts_b[idx0]
    diff1 = ts_a - ts_b[idx1]
    # 选更近的
    choose_left = np.abs(diff0) <= np.abs(diff1)
    nearest = np.where(choose_left, diff0, diff1)
    return nearest


def estimate_offset_ns(ts_a, ts_b):
    """
    估计固定时间偏移：以 a 相对 b 的偏移（a - b），返回 (median_ns, mad_ns)。
    """
    diffs = nearest_diffs_ns(ts_a, ts_b)
    if diffs.size == 0:
        return None, None
    med = np.median(diffs.astype(np.float64))
    mad = np.median(np.abs(diffs - med))
    return float(med), float(mad)


def alignment_rates(diffs_ns, tol_windows_ms):
    """
    给定 nearest diffs（单位 ns），计算每个容忍窗口内的覆盖率（%）
    """
    if diffs_ns.size == 0:
        return {w: 0.0 for w in tol_windows_ms}
    absd = np.abs(diffs_ns.astype(np.int64))
    rates = {}
    for w in tol_windows_ms:
        thr = int(w * 1e6)  # ms -> ns
        hit = np.count_nonzero(absd <= thr)
        rates[w] = 100.0 * hit / len(absd)
    return rates


def pairwise_report(name_a, a, name_b, b):
    """
    打印 a vs b 的对齐分析（原始、应用偏移、相对时间、相对时间+公共区间截取）
    同时返回一个结构化字典用于 JSON 导出。
    """
    result = {
        'pair': f'{name_a}_vs_{name_b}',
        'raw': {},
        'offset_applied': {},
        'relative': {},
        'relative_clipped': {},
        'overlap': {}
    }

    print("\n" + "-"*80)
    print(f"[{name_a} vs {name_b}] 时间轴分析")
    if a.get('t0') is None or b.get('t0') is None:
        print("  其中一方为空，跳过。")
        result['skipped'] = True
        return result

    # 1) 原始时间轴
    diffs_raw = nearest_diffs_ns(a['ts_sorted'], b['ts_sorted'])
    rates_raw = alignment_rates(diffs_raw, TOL_WINDOWS_MS)
    med_raw = np.median(diffs_raw) if diffs_raw.size else None
    mad_raw = np.median(np.abs(diffs_raw - med_raw)) if diffs_raw.size else None
    print("  原始最近邻时间差（a-b，ns）")
    if diffs_raw.size:
        print(f"    中位数: {human_time(med_raw)}，MAD: {human_time(mad_raw)}")
    print("  原始匹配率（容忍窗口）:")
    print("    " + " | ".join([f"{w}ms: {rates_raw[w]:5.1f}%" for w in TOL_WINDOWS_MS]))
    result['raw'] = {
        'median_diff_ns': None if med_raw is None else float(med_raw),
        'mad_ns': None if mad_raw is None else float(mad_raw),
        'rates_percent': rates_raw
    }

    # 2) 估计固定偏移并修正
    off_ns, mad_ns = estimate_offset_ns(a['ts_sorted'], b['ts_sorted'])
    if off_ns is not None:
        print(f"  估计固定偏移 a-b ≈ {human_time(off_ns)}（MAD≈{human_time(mad_ns)}）")
        diffs_off = nearest_diffs_ns(a['ts_sorted'] - int(round(off_ns)), b['ts_sorted'])
        rates_off = alignment_rates(diffs_off, TOL_WINDOWS_MS)
        print("  应用该偏移后的匹配率：")
        print("    " + " | ".join([f"{w}ms: {rates_off[w]:5.1f}%" for w in TOL_WINDOWS_MS]))
        result['offset_applied'] = {
            'offset_ns': float(off_ns),
            'mad_ns': float(mad_ns),
            'rates_percent': rates_off
        }
    else:
        print("  无法估计偏移（可能为空序列）。")
        result['offset_applied'] = None

    # 3) 相对时间对齐（各自减首帧）
    rel_a = a['ts_sorted'] - a['ts_sorted'][0]
    rel_b = b['ts_sorted'] - b['ts_sorted'][0]
    diffs_rel = nearest_diffs_ns(rel_a, rel_b)
    rates_rel = alignment_rates(diffs_rel, TOL_WINDOWS_MS)
    med_rel = np.median(diffs_rel) if diffs_rel.size else None
    mad_rel = np.median(np.abs(diffs_rel - med_rel)) if diffs_rel.size else None
    print("  相对时间（t' = t - t0）最近邻时间差：")
    if diffs_rel.size:
        print(f"    中位数: {human_time(med_rel)}，MAD: {human_time(mad_rel)}")
    print("  相对时间匹配率（容忍窗口）：")
    print("    " + " | ".join([f"{w}ms: {rates_rel[w]:5.1f}%" for w in TOL_WINDOWS_MS]))
    result['relative'] = {
        'median_diff_ns': None if med_rel is None else float(med_rel),
        'mad_ns': None if mad_rel is None else float(mad_rel),
        'rates_percent': rates_rel
    }

    # 4) 相对时间 + 公共区间截取（clip 到两者共同的相对时间窗口）
    span_a = rel_a[-1]
    span_b = rel_b[-1]
    hi = min(span_a, span_b)
    mask_a = (rel_a >= 0) & (rel_a <= hi)
    mask_b = (rel_b >= 0) & (rel_b <= hi)
    rel_a_clip = rel_a[mask_a]
    rel_b_clip = rel_b[mask_b]
    diffs_rel_clip = nearest_diffs_ns(rel_a_clip, rel_b_clip)
    rates_rel_clip = alignment_rates(diffs_rel_clip, TOL_WINDOWS_MS)
    med_rel_clip = np.median(diffs_rel_clip) if diffs_rel_clip.size else None
    mad_rel_clip = np.median(np.abs(diffs_rel_clip - med_rel_clip)) if diffs_rel_clip.size else None
    print("  相对时间 + 公共区间截取：")
    if diffs_rel_clip.size:
        print(f"    窗口: [0 .. {human_time(hi)}]，src样本={len(rel_a_clip)}，ref样本={len(rel_b_clip)}")
        print(f"    最近邻差中位数: {human_time(med_rel_clip)}，MAD: {human_time(mad_rel_clip)}")
    print("  相对时间（截取）匹配率（容忍窗口）：")
    print("    " + " | ".join([f"{w}ms: {rates_rel_clip[w]:5.1f}%" for w in TOL_WINDOWS_MS]))
    result['relative_clipped'] = {
        'clip_hi_ns': int(hi),
        'src_rows': int(len(rel_a_clip)),
        'ref_rows': int(len(rel_b_clip)),
        'median_diff_ns': None if med_rel_clip is None else float(med_rel_clip),
        'mad_ns': None if mad_rel_clip is None else float(mad_rel_clip),
        'rates_percent': rates_rel_clip
    }

    # 5) 重叠统计（原始时间轴）
    ov = overlap_stats(a, b)
    if ov['has_overlap']:
        print(f"  时间范围重叠: 是，重叠时长 {human_time(ov['overlap_ns'])}；"
              f"覆盖率 a: {ov['overlap_ratio_a']*100:.1f}% / b: {ov['overlap_ratio_b']*100:.1f}%")
    else:
        print("  时间范围重叠: 否（或几乎为 0）")
    result['overlap'] = {
        'has_overlap': bool(ov['has_overlap']),
        'overlap_ns': int(ov['overlap_ns']) if ov.get('overlap_ns') is not None else None,
        'overlap_ratio_a': float(ov['overlap_ratio_a']) if ov.get('overlap_ratio_a') is not None else None,
        'overlap_ratio_b': float(ov['overlap_ratio_b']) if ov.get('overlap_ratio_b') is not None else None,
        'overlap_window': [int(x) for x in ov['overlap_window']] if ov.get('overlap_window') else None
    }

    return result


def print_seq_info(tag, info):
    print("\n" + "="*80)
    print(f"[{tag}] 文件: {info.get('path')}")
    if not info.get('exists', False):
        print("  文件不存在")
        return
    n = info.get('raw_len', 0)
    print(f"  行数(原始): {n}")
    print(f"  是否按到达顺序单调递增: {info.get('is_monotonic')}")
    print(f"  重复时间戳数量: {info.get('dup_count')}")
    if info.get('t0') is not None:
        print(f"  t0: {info['t0']} ({human_time(info['t0'])})")
        print(f"  t1: {info['t1']} ({human_time(info['t1'])})")
        print(f"  跨度: {human_time(info['span_ns'])}")
    med_dt = info.get('median_dt_ns')
    if med_dt:
        print(f"  中位采样周期: {human_time(med_dt)}  (~{1e9/med_dt:.2f} Hz)")
    else:
        print("  中位采样周期: 无法估计（样本过少）")


def recommend_mode(report_pair):
    """
    根据相对时间 + 截取的匹配率给出建议
    规则：看 20/50/100ms 窗口的匹配率是否显著高于原始的。
    """
    rel_clip_rates = report_pair['relative_clipped']['rates_percent']
    raw_rates = report_pair['raw']['rates_percent']
    # 取 50ms 作为主参考
    rel50 = rel_clip_rates.get(50, 0.0)
    raw50 = raw_rates.get(50, 0.0)
    if rel50 - raw50 > 30.0:
        return "relative+clip", {
            'reason': f"相对时间（截取）在50ms窗的匹配率提升显著: {rel50:.1f}% vs 原始 {raw50:.1f}%"
        }
    # 否则再看 100ms
    rel100 = rel_clip_rates.get(100, 0.0)
    raw100 = raw_rates.get(100, 0.0)
    if rel100 - raw100 > 30.0:
        return "relative+clip", {
            'reason': f"相对时间（截取）在100ms窗的匹配率提升显著: {rel100:.1f}% vs 原始 {raw100:.1f}%"
        }
    return "absolute", {'reason': "原始时间轴匹配率已可接受，或两者差距不大"}


def ensure_results_dir():
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR, exist_ok=True)


def main():
    gt = load_ts(GT_CSV_REL)
    off = load_ts(OFF_CSV_REL)
    on  = load_ts(ON_CSV_REL) if ON_CSV_REL else {'path': ON_CSV_REL, 'exists': False}

    print_seq_info("GT", gt)
    print_seq_info("OFF", off)
    print_seq_info("ON",  on)

    # 成对分析
    reports = {}
    if gt.get('exists') and off.get('exists'):
        reports['OFF_vs_GT'] = pairwise_report("OFF", off, "GT", gt)
    if gt.get('exists') and on.get('exists'):
        reports['ON_vs_GT']  = pairwise_report("ON",  on,  "GT", gt)

    # 建议
    suggestions = {}
    if 'OFF_vs_GT' in reports and not reports['OFF_vs_GT'].get('skipped', False):
        mode, detail = recommend_mode(reports['OFF_vs_GT'])
        suggestions['OFF_vs_GT'] = {'suggest_mode': mode, **detail}
    if 'ON_vs_GT' in reports and not reports['ON_vs_GT'].get('skipped', False):
        mode, detail = recommend_mode(reports['ON_vs_GT'])
        suggestions['ON_vs_GT'] = {'suggest_mode': mode, **detail}

    print("\n" + "="*80)
    print("建议解读：")
    for k, v in suggestions.items():
        if v['suggest_mode'] == 'relative+clip':
            print(f"- {k}: 建议使用“相对时间对齐 + 公共区间截取”。原因：{v['reason']}")
        else:
            print(f"- {k}: 原始时间轴也可以（或差距不大）。原因：{v['reason']}")
    print("- 估计的固定偏移（raw offset 的中位数）仅在两侧本就同一时间基（都用 /clock 或都用 wall-time）时有意义；"
          "若两侧时间基不同，则优先采用“相对时间对齐”。")

    # 导出 JSON 报告
    if EXPORT_JSON:
        ensure_results_dir()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(RESULTS_DIR, f"time_axis_diagnosis_{ts}.json")
        out_json = {
            'metadata': {
                'generated_at': ts,
                'files': {
                    'gt': GT_CSV_REL,
                    'off': OFF_CSV_REL,
                    'on': ON_CSV_REL if ON_CSV_REL else None
                },
                'tolerance_windows_ms': TOL_WINDOWS_MS
            },
            'sequences': {
                'GT': gt,
                'OFF': off,
                'ON': on
            },
            'pairwise': reports,
            'suggestions': suggestions
        }
        # 将 numpy 类型转为原生类型
        def make_jsonable(obj):
            if isinstance(obj, dict):
                return {k: make_jsonable(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [make_jsonable(v) for v in obj]
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, (np.ndarray,)):
                return obj.tolist()
            return obj

        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(make_jsonable(out_json), f, indent=2, ensure_ascii=False)
        print(f"\nJSON 报告已保存: {out_path}")


if __name__ == "__main__":
    main()