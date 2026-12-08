"""
LaMa ONNX + 亚像素重复水印反混合剥离引擎（本地离线推理）
- 针对重复/平铺出现的半透明水印（无论暗色或浅白色，是否压在身份证文字/人像/底纹上方）：
  先提取紧凑单条水印模板，做全图亚像素级对齐与周期网格外推，再通过背景对比度比值反演
  与 1px 轮廓边缘微修直接剥离水印，100% 保留底层原图文字、国徽/人像及防伪底纹清晰度。
- 针对不透明水印、边角标志（repeat_corner 模式）、或用户手动涂抹/框选区域：
  自动衔接 LaMa ONNX 上下文推理与羽化融合擦除。
"""

import os
import sys
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort


def _find_model_file(filename: str) -> str:
    candidates = []
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        candidates.append(Path(sys._MEIPASS) / "models" / filename)
    here = Path(__file__).resolve().parent
    candidates.append(here / "models" / filename)
    candidates.append(Path.cwd() / "models" / filename)
    for p in candidates:
        if p.exists():
            return str(p)
    return str(candidates[0])


def get_default_model_path() -> str:
    """定位内置的 lama_fp32.onnx 修复模型路径"""
    return _find_model_file("lama_fp32.onnx")


def get_detector_model_path() -> str:
    """定位内置的 wm_det_yolo11.onnx 水印检测模型路径"""
    return _find_model_file("wm_det_yolo11.onnx")


def _build_feature_maps(image_rgb: np.ndarray, proc_scale: float):
    """构建多尺度色彩高通特征图、无光晕形态学锐化笔画图与 RGB 梯度图"""
    h, w = image_rgb.shape[:2]
    pw = max(32, int(round(w * proc_scale)))
    ph = max(32, int(round(h * proc_scale)))
    small = cv2.resize(
        image_rgb,
        (pw, ph),
        interpolation=cv2.INTER_AREA if proc_scale < 1.0 else cv2.INTER_LINEAR,
    )
    rgb_f = small.astype(np.float32)

    sigma_match = max(3.5, min(7.5, 5.5 * proc_scale + 1.5))
    hp_rgb = rgb_f - cv2.GaussianBlur(rgb_f, (0, 0), sigmaX=sigma_match)
    hp_rgb_soft = np.tanh(hp_rgb / 22.0) * 22.0

    yy, xx = np.meshgrid(np.arange(ph), np.arange(pw), indexing="ij")
    dom_idx = np.argmax(np.abs(hp_rgb_soft), axis=2)
    hp_dom = hp_rgb_soft[yy, xx, dom_idx]

    k_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    hp_sharp_rgb = (
        cv2.morphologyEx(rgb_f, cv2.MORPH_TOPHAT, k_morph)
        - cv2.morphologyEx(rgb_f, cv2.MORPH_BLACKHAT, k_morph)
    )
    abs_sh_rgb = np.max(np.abs(hp_sharp_rgb), axis=2)
    sh_dom_idx = np.argmax(np.abs(hp_sharp_rgb), axis=2)
    hp_sharp = hp_sharp_rgb[yy, xx, sh_dom_idx]

    gx_r = cv2.Sobel(hp_rgb_soft, cv2.CV_32F, 1, 0, ksize=3)
    gy_r = cv2.Sobel(hp_rgb_soft, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.max(np.sqrt(gx_r * gx_r + gy_r * gy_r), axis=2).astype(np.float32)

    return hp_dom, hp_sharp, abs_sh_rgb, gmag, pw, ph


def _is_2d_structured(abs_patch: np.ndarray, threshold: float) -> bool:
    """过滤卡片边缘/纯横竖线条等 1D 结构，只保留具备 2D 笔画变化的文字/图标候选"""
    gx = np.abs(cv2.Sobel(abs_patch, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(abs_patch, cv2.CV_32F, 0, 1, ksize=3))
    sx, sy = float(np.sum(gx)), float(np.sum(gy))
    if sx + sy < 1e-3:
        return False
    if min(sx, sy) / (sx + sy) < 0.17:
        return False
    bw = (abs_patch >= threshold).astype(np.uint8)
    row_trans = float(np.mean(np.sum(np.abs(np.diff(bw, axis=1)), axis=1)))
    col_trans = float(np.mean(np.sum(np.abs(np.diff(bw, axis=0)), axis=0)))
    return max(row_trans, col_trans) >= 1.8 and min(row_trans, col_trans) >= 0.9


def _tighten_box_on_hp(abs_hp: np.ndarray, x0: int, y0: int, x1: int, y1: int):
    ph, pw = abs_hp.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(pw, x1), min(ph, y1)
    if x1 - x0 < 12 or y1 - y0 < 8:
        return None
    sub = abs_hp[y0:y1, x0:x1]
    peak = float(np.percentile(sub, 95))
    if peak < 3.5:
        return None
    thresh = max(3.0, peak * 0.25)
    ys, xs = np.where(sub >= thresh)
    if len(xs) < 12:
        return None
    tx0 = max(x0, x0 + int(xs.min()) - 2)
    tx1 = min(x1, x0 + int(xs.max()) + 3)
    ty0 = max(y0, y0 + int(ys.min()) - 2)
    ty1 = min(y1, y0 + int(ys.max()) + 3)
    tw, th = tx1 - tx0, ty1 - ty0
    if tw < 16 or th < 8:
        return None
    patch = abs_hp[ty0:ty1, tx0:tx1]
    ink_ratio = float(np.mean(patch >= thresh))
    if ink_ratio < 0.02 or ink_ratio > 0.78:
        return None
    if not _is_2d_structured(patch, thresh):
        return None
    return (tx0, ty0, tx1, ty1)


def _propose_classical_boxes(abs_sharp: np.ndarray, pw: int, ph: int):
    """使用紧凑 7x7 闭运算提取单条独立词组级水印候选，避免把多行平铺水印粘连成一个大框"""
    med = float(np.median(abs_sharp))
    mad = float(np.median(np.abs(abs_sharp - med)))
    thr = max(4.2, med + max(3.4, 3.8 * mad))
    bw_img = (abs_sharp >= thr).astype(np.uint8) * 255
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(bw_img, cv2.MORPH_CLOSE, k_close)
    num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    props = []
    for lbl in range(1, num_lbl):
        x, y, w, h, area = stats[lbl]
        if x <= 2 or y <= 2 or (x + w) >= pw - 2 or (y + h) >= ph - 2:
            continue
        if max(w, h) < 34 or min(w, h) < 14 or w > min(340, int(pw * 0.50)) or h > min(240, int(ph * 0.35)) or area < 140:
            continue
        tb = _tighten_box_on_hp(abs_sharp, x, y, x + w, y + h)
        if tb is None:
            continue
        tx0, ty0, tx1, ty1 = tb
        if max(tx1 - tx0, ty1 - ty0) < 34:
            continue
        props.append(((tx1 - tx0) * (ty1 - ty0), (tx0, ty0, tx1, ty1)))
    props.sort(key=lambda t: t[0], reverse=True)
    return [b for _, b in props[:22]]


def _match_template_peaks(
    hp_dom: np.ndarray,
    gmag: np.ndarray,
    tpl_hp: np.ndarray,
    tpl_gm: np.ndarray,
    corr_thresh: float,
    tpl_mask: np.ndarray | None = None,
    pad_frac: float = 0.0,
):
    th, tw = tpl_hp.shape[:2]
    ph, pw = hp_dom.shape[:2]
    if tw >= pw - 4 or th >= ph - 4 or tw < 16 or th < 8:
        return [], None, 0, 0
    if float(np.std(tpl_hp)) < 1.4:
        return [], None, 0, 0

    pad_x = max(0, int(tw * pad_frac)) if pad_frac > 0 else 0
    pad_y = max(0, int(th * pad_frac)) if pad_frac > 0 else 0
    if pad_x > 0 or pad_y > 0:
        s_hp = cv2.copyMakeBorder(hp_dom, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0.0)
        s_gm = cv2.copyMakeBorder(gmag, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0.0)
    else:
        s_hp, s_gm = hp_dom, gmag

    if tpl_mask is not None and np.sum(tpl_mask > 0) >= 20:
        res_hp = np.nan_to_num(
            cv2.matchTemplate(s_hp, tpl_hp, cv2.TM_CCOEFF_NORMED, mask=tpl_mask),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        res_gm = np.nan_to_num(
            cv2.matchTemplate(s_gm, tpl_gm, cv2.TM_CCOEFF_NORMED, mask=tpl_mask),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
    else:
        res_hp = cv2.matchTemplate(s_hp, tpl_hp, cv2.TM_CCOEFF_NORMED)
        res_gm = cv2.matchTemplate(s_gm, tpl_gm, cv2.TM_CCOEFF_NORMED)

    score_same = np.where(res_hp >= 0.28, 0.72 * res_hp + 0.28 * res_gm, -1.0)
    score_inv = np.where((-res_hp) >= 0.36, 0.68 * (-res_hp) + 0.32 * res_gm, -1.0)
    score_map = np.maximum(score_same, score_inv)

    work = score_map.copy()
    peaks = []
    supp_x = max(12, int(tw * 0.62))
    supp_y = max(10, int(th * 0.62))

    while len(peaks) < 80:
        _, max_val, _, max_loc = cv2.minMaxLoc(work)
        if max_val < corr_thresh:
            break
        lx, ly = max_loc
        sx0, sy0 = max(0, lx - supp_x), max(0, ly - supp_y)
        sx1, sy1 = min(work.shape[1], lx + supp_x + 1), min(work.shape[0], ly + supp_y + 1)
        work[sy0:sy1, sx0:sx1] = -1.0

        px = lx - pad_x
        py = ly - pad_y
        ix0, iy0 = max(0, px), max(0, py)
        ix1, iy1 = min(pw, px + tw), min(ph, py + th)
        if tpl_mask is not None:
            m_sub = tpl_mask[(iy0 - py):(iy1 - py), (ix0 - px):(ix1 - px)]
            if np.sum(m_sub > 0) < max(22, 0.18 * np.sum(tpl_mask > 0)):
                continue
            gm_sub = tpl_gm[(iy0 - py):(iy1 - py), (ix0 - px):(ix1 - px)]
            sel = m_sub > 0
            p_std = float(np.std(gmag[iy0:iy1, ix0:ix1][sel]))
            t_std = float(np.std(gm_sub[sel]))
        else:
            if ix1 - ix0 < tw * 0.55 or iy1 - iy0 < th * 0.55:
                continue
            p_std = float(np.std(gmag[iy0:iy1, ix0:ix1]))
            t_std = float(np.std(tpl_gm))

        if p_std < 2.8:
            continue
        ratio = p_std / max(t_std, 1e-3)
        if ratio < 0.14 or ratio > 7.5:
            continue
        peaks.append((px, py, px + tw, py + th, float(max_val)))
    return peaks, score_map, pad_x, pad_y


def _extract_clean_median_template(hp_dom: np.ndarray, hp_sharp: np.ndarray, gmag: np.ndarray, peaks):
    """从多个已对齐副本的中值里剥离非重复底图，配合 minAreaRect 紧致斜框彻底杜绝空白角杂点"""
    if len(peaks) < 2:
        return None
    ph, pw = hp_dom.shape[:2]
    tw = peaks[0][2] - peaks[0][0]
    th = peaks[0][3] - peaks[0][1]

    sorted_peaks = sorted(peaks, key=lambda p: p[4], reverse=True)
    if len(sorted_peaks) > 2:
        min_keep = max(0.34, sorted_peaks[1][4] * 0.72)
        kept = [p for p in sorted_peaks if p[4] >= min_keep]
        if len(kept) >= 2:
            sorted_peaks = kept

    hp_stack, sh_stack, gm_stack = [], [], []
    for px, py, _, _, _ in sorted_peaks[:18]:
        if px < 0 or py < 0 or px + tw > pw or py + th > ph:
            continue
        hp_stack.append(hp_dom[py:py + th, px:px + tw])
        sh_stack.append(hp_sharp[py:py + th, px:px + tw])
        gm_stack.append(gmag[py:py + th, px:px + tw])
    if len(hp_stack) < 2:
        return None

    hp_arr = np.stack(hp_stack, axis=0)
    sh_arr = np.stack(sh_stack, axis=0)
    gm_arr = np.stack(gm_stack, axis=0)

    if len(hp_stack) == 2:
        a, b = hp_arr[0], hp_arr[1]
        med_hp = np.where((a * b) > 0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0).astype(np.float32)
        sa, sb = sh_arr[0], sh_arr[1]
        med_sh = np.where((sa * sb) > 0, np.sign(sa) * np.minimum(np.abs(sa), np.abs(sb)), 0.0).astype(np.float32)
        med_gm = np.minimum(gm_arr[0], gm_arr[1]).astype(np.float32)
    else:
        med_hp = np.median(hp_arr, axis=0).astype(np.float32)
        med_sh = np.median(sh_arr, axis=0).astype(np.float32)
        med_gm = np.median(gm_arr, axis=0).astype(np.float32)

    abs_sh = np.abs(med_sh)
    p15 = float(np.percentile(abs_sh, 15))
    bg_tail = abs_sh[abs_sh <= float(np.percentile(abs_sh, 35))]
    mad_n = float(np.median(np.abs(bg_tail - p15))) if bg_tail.size else 0.0
    p985 = float(np.percentile(abs_sh, 98.5))
    if p985 < 2.8:
        return None
    thr = min(p985 * 0.48, max(4.5, p15 + 4.5 * mad_n, p985 * 0.27))
    raw_bin = (abs_sh >= thr).astype(np.uint8)
    nl, lm, st, _ = cv2.connectedComponentsWithStats(raw_bin, connectivity=8)
    stroke_bin = np.zeros_like(raw_bin)
    for l in range(1, nl):
        if st[l, cv2.CC_STAT_AREA] >= 3:
            stroke_bin[lm == l] = 1

    ys, xs = np.where(stroke_bin > 0)
    if len(xs) < 16:
        return None
    x0, x1 = max(0, int(xs.min()) - 4), min(tw, int(xs.max()) + 5)
    y0, y1 = max(0, int(ys.min()) - 4), min(th, int(ys.max()) + 5)
    cw_c, ch_c = x1 - x0, y1 - y0
    if cw_c < 16 or ch_c < 8:
        return None

    sub_stroke = stroke_bin[y0:y1, x0:x1]
    pts = np.column_stack([xs - x0, ys - y0]).astype(np.float32)
    (rcx, rcy), (rw, rh), r_ang = cv2.minAreaRect(pts)
    box_pts = cv2.boxPoints(((rcx, rcy), (rw + 10, rh + 10), r_ang))
    hull_mask = np.zeros((ch_c, cw_c), dtype=np.uint8)
    cv2.fillPoly(hull_mask, [np.int32(np.round(box_pts))], 255)

    clean_stroke = sub_stroke & (hull_mask > 0).astype(np.uint8)
    fill_ratio = float(np.mean(clean_stroke > 0))
    if fill_ratio < 0.015 or fill_ratio > 0.78:
        return None
    if not _is_2d_structured(abs_sh[y0:y1, x0:x1], thr):
        return None

    clean_hp = med_hp[y0:y1, x0:x1]
    clean_gm = med_gm[y0:y1, x0:x1]
    tpl_mask = cv2.dilate(clean_stroke * 255, np.ones((3, 3), np.uint8), iterations=1) & hull_mask
    return clean_hp, clean_gm, clean_stroke, tpl_mask, hull_mask


def _fast_nanmedian_axis0(arr_2d: np.ndarray) -> np.ndarray:
    """基于单次排序的向量化 axis=0 nanmedian，比 np.nanmedian 快 5~10 倍"""
    valid_cnt = np.sum(~np.isnan(arr_2d), axis=0)
    filled = np.where(np.isnan(arr_2d), np.inf, arr_2d)
    sorted_a = np.sort(filled, axis=0)
    cols = np.arange(arr_2d.shape[1])
    med = 0.5 * (
        sorted_a[np.maximum(0, (valid_cnt - 1) // 2), cols]
        + sorted_a[np.maximum(0, valid_cnt // 2), cols]
    )
    med[valid_cnt == 0] = np.nan
    return med


def _fast_nanpercentile_axis0(arr_2d: np.ndarray, q: float) -> np.ndarray:
    """基于单次排序的向量化 axis=0 nanpercentile (q in [0, 100])"""
    valid_cnt = np.sum(~np.isnan(arr_2d), axis=0)
    filled = np.where(np.isnan(arr_2d), np.inf, arr_2d)
    sorted_a = np.sort(filled, axis=0)
    cols = np.arange(arr_2d.shape[1])
    pos = np.maximum(0.0, (valid_cnt - 1) * (q / 100.0))
    lo = np.floor(pos).astype(np.int64)
    hi = np.ceil(pos).astype(np.int64)
    frac = (pos - lo).astype(np.float32)
    res = sorted_a[lo, cols] * (1.0 - frac) + sorted_a[hi, cols] * frac
    res[valid_cnt == 0] = np.nan
    return res


def _find_2d_lattice_coords(coords_in: list, fw: int, fh: int, w: int, h: int, refine_fn):
    """
    通用 2D 晶格基向量拟合（同时支持正交平铺、错行砖墙平铺与倾斜剪切网格），
    并用最小二乘仿射拟合补全画面四边被裁切的半截水印副本。
    """
    if len(coords_in) < 4:
        return coords_in

    pts = np.array([[c[0], c[1]] for c in coords_in], dtype=np.float64)
    diffs = []
    for i in range(len(pts)):
        for j in range(len(pts)):
            if i == j:
                continue
            dv = pts[j] - pts[i]
            if dv[0] > 10.0 or (abs(dv[0]) <= 10.0 and dv[1] > 10.0):
                diffs.append(dv)
    if len(diffs) < 3:
        return coords_in

    diffs_arr = np.array(diffs, dtype=np.float64)
    lens = np.linalg.norm(diffs_arr, axis=1)
    min_step = max(20.0, min(fw, fh) * 0.35)
    clusters = []
    for idx in np.argsort(lens):
        if lens[idx] < min_step:
            continue
        v = diffs_arr[idx]
        matched = False
        for cl in clusters:
            if np.linalg.norm(v - cl[0]) < 14.0:
                cl[1].append(v)
                cl[0] = np.mean(cl[1], axis=0)
                matched = True
                break
        if not matched:
            clusters.append([v.copy(), [v]])

    min_cnt = max(2, len(pts) // 4)
    freq = [(len(cl[1]), cl[0]) for cl in clusters if len(cl[1]) >= min_cnt]
    freq.sort(key=lambda t: np.linalg.norm(t[1]))
    if len(freq) < 2:
        return coords_in

    v1 = freq[0][1]
    v2 = None
    for _, cand in freq[1:]:
        cross = abs(v1[0] * cand[1] - v1[1] * cand[0])
        if cross / (np.linalg.norm(v1) * np.linalg.norm(cand) + 1e-6) > 0.35:
            v2 = cand
            break
    if v2 is None:
        return coords_in

    anchor = pts[int(np.argmax([c[2] for c in coords_in]))]
    try:
        B_inv = np.linalg.inv(np.column_stack([v1, v2]))
    except np.linalg.LinAlgError:
        return coords_in

    hi_pts = []
    for ex, ey, mv in coords_in:
        if mv < 0.55:
            continue
        k_vec = B_inv @ (np.array([ex, ey], dtype=np.float64) - anchor)
        k_int = np.round(k_vec)
        if np.max(np.abs(k_vec - k_int)) < 0.22:
            hi_pts.append((k_int[0], k_int[1], ex, ey))
    if len(hi_pts) < 4:
        return coords_in

    A = np.array([[k1, k2, 1.0] for k1, k2, _, _ in hi_pts], dtype=np.float64)
    cx_fit, _, _, _ = np.linalg.lstsq(A, np.array([ex for _, _, ex, _ in hi_pts], dtype=np.float64), rcond=None)
    cy_fit, _, _, _ = np.linalg.lstsq(A, np.array([ey for _, _, _, ey in hi_pts], dtype=np.float64), rcond=None)
    v1_f = np.array([cx_fit[0], cy_fit[0]], dtype=np.float64)
    v2_f = np.array([cx_fit[1], cy_fit[1]], dtype=np.float64)
    o_f = np.array([cx_fit[2], cy_fit[2]], dtype=np.float64)

    try:
        B_f_inv = np.linalg.inv(np.column_stack([v1_f, v2_f]))
    except np.linalg.LinAlgError:
        return coords_in

    corners = np.array([[-fw, -fh], [w, -fh], [-fw, h], [w, h]], dtype=np.float64)
    ks = (B_f_inv @ (corners - o_f).T).T
    k1_min, k1_max = int(np.floor(ks[:, 0].min())) - 1, int(np.ceil(ks[:, 0].max())) + 1
    k2_min, k2_max = int(np.floor(ks[:, 1].min())) - 1, int(np.ceil(ks[:, 1].max())) + 1
    # 防止异常小基向量爆炸生成过多格点
    if (k1_max - k1_min + 1) * (k2_max - k2_min + 1) > 400:
        return coords_in

    out_c = []
    for k1 in range(k1_min, k1_max + 1):
        for k2 in range(k2_min, k2_max + 1):
            p_g = o_f + k1 * v1_f + k2 * v2_f
            gx, gy = float(p_g[0]), float(p_g[1])
            if gx + fw <= 2 or gy + fh <= 2 or gx >= w - 2 or gy >= h - 2:
                continue
            ex, ey, mv = refine_fn(gx, gy, search=4)
            if mv >= 0.72 and abs(ex - gx) < 2.2 and abs(ey - gy) < 2.2:
                out_c.append((ex, ey, mv))
            else:
                out_c.append((gx, gy, mv))
    return out_c if len(out_c) >= len(coords_in) else coords_in


def apply_subpixel_deblend_plans(image_rgb: np.ndarray, plans: list) -> tuple[np.ndarray, np.ndarray]:
    """
    对重复出现的半透明水印执行：
    1) 形态学黑帽/顶帽无环晕紧致笔画提取 + 通用 2D 仿射晶格拟合（兼容正交/错行砖墙/斜排网格）
    2) 逐副本 0.2px 粗到细亚像素对齐 + 仅对平坦背景样本求解初始全彩 (C_wm, alpha)
    3) 2 轮闭环牛顿迭代残差反演（p97/p03 跨色域色彩自校准，消除红底/深色区偏色与笔画轮廓残影）
    4) 周期性 JPEG 8x8 DCT 振铃抵消 + 1px 保边双边微修（严格保护底层正文文字、底纹与木纹清晰度）
    仅对真正实心不透明水印（alpha_p90 >= 0.84）回退至 LaMa 修复，彻底避免误伤原图或二次点击破坏。
    """
    h, w = image_rgb.shape[:2]
    fallback_mask = np.zeros((h, w), dtype=np.uint8)
    if not plans:
        return image_rgb.copy(), fallback_mask

    cur_rgb_f = image_rgb.astype(np.float32).copy()

    for plan in plans:
        proc_scale = plan["proc_scale"]
        tw_s, th_s = plan["tw_s"], plan["th_s"]
        fw = max(1, int(round(tw_s / proc_scale)))
        fh = max(1, int(round(th_s / proc_scale)))
        if fw >= w - 4 or fh >= h - 4:
            continue

        cur_u8 = np.clip(cur_rgb_f, 0, 255).astype(np.uint8)
        gray_f = cv2.cvtColor(cur_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hp_gray = gray_f - cv2.GaussianBlur(gray_f, (0, 0), sigmaX=2.4)

        hull_full = cv2.resize(plan["hull_mask"], (fw, fh), interpolation=cv2.INTER_NEAREST) > 0
        hull_full = cv2.dilate(hull_full.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

        peaks_s = plan["peaks_small"]
        pts_full = [(px / proc_scale, py / proc_scale) for px, py, _, _, _ in peaks_s]
        ref_boxes = [
            (int(round(x)), int(round(y)))
            for x, y in pts_full
            if 8 <= x and 8 <= y and x + fw <= w - 8 and y + fh <= h - 8
        ]
        if len(ref_boxes) < 2:
            ref_boxes = [
                (int(round(x)), int(round(y)))
                for x, y in pts_full
                if 0 <= int(round(x)) and 0 <= int(round(y))
                and int(round(x)) + fw <= w and int(round(y)) + fh <= h
            ]
        if len(ref_boxes) < 2:
            continue

        ref_hp0 = np.median(
            np.stack([hp_gray[y:y + fh, x:x + fw] for x, y in ref_boxes[:12]], axis=0),
            axis=0,
        ).astype(np.float32)

        k_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        bh_stks = [cv2.morphologyEx(cur_u8[y:y + fh, x:x + fw], cv2.MORPH_BLACKHAT, k_s) for x, y in ref_boxes[:12]]
        th_stks = [cv2.morphologyEx(cur_u8[y:y + fh, x:x + fw], cv2.MORPH_TOPHAT, k_s) for x, y in ref_boxes[:12]]
        med_bh = np.max(np.median(np.stack(bh_stks, axis=0), axis=0), axis=2).astype(np.float32)
        med_th = np.max(np.median(np.stack(th_stks, axis=0), axis=0), axis=2).astype(np.float32)
        pol_neg = float(np.percentile(med_bh[hull_full], 99)) if np.any(hull_full) else 0.0
        pol_pos = float(np.percentile(med_th[hull_full], 99)) if np.any(hull_full) else 0.0
        signed_ref = med_bh if pol_neg >= pol_pos else med_th
        signed_ref[~hull_full] = 0.0
        p985_s = float(np.percentile(signed_ref[hull_full], 98.5)) if np.any(hull_full) else 0.0
        if p985_s < 4.5:
            continue
        thr_s = max(3.5, p985_s * 0.16)
        clean_st = (signed_ref >= thr_s).astype(np.uint8)
        if np.sum(clean_st) < 24:
            continue
        match_msk_full = cv2.dilate(clean_st, np.ones((3, 3), np.uint8), iterations=1)

        def refine_pt(fx: float, fy: float, search: int = 6):
            fxi, fyi = int(round(fx)), int(round(fy))
            ix0, iy0 = max(0, -fxi), max(0, -fyi)
            ix1, iy1 = min(fw, w - fxi), min(fh, h - fyi)
            if ix1 - ix0 < 24 or iy1 - iy0 < 20:
                return fx, fy, 0.0
            sub_tpl = ref_hp0[iy0:iy1, ix0:ix1]
            sub_msk = match_msk_full[iy0:iy1, ix0:ix1]
            if np.sum(sub_msk > 0) < 36:
                return fx, fy, 0.0
            cx0, cy0 = max(0, fxi + ix0 - search), max(0, fyi + iy0 - search)
            cx1, cy1 = min(w, fxi + ix1 + search), min(h, fyi + iy1 + search)
            crop = hp_gray[cy0:cy1, cx0:cx1]
            if crop.shape[0] < sub_tpl.shape[0] or crop.shape[1] < sub_tpl.shape[1]:
                return fx, fy, 0.0
            res = cv2.matchTemplate(crop, sub_tpl, cv2.TM_CCOEFF_NORMED, mask=sub_msk)
            res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, mv, _, (mx, my) = cv2.minMaxLoc(res)
            dx_sub, dy_sub = 0.0, 0.0
            if 0 < mx < res.shape[1] - 1:
                denom = 2.0 * (res[my, mx - 1] - 2.0 * res[my, mx] + res[my, mx + 1])
                if abs(denom) > 1e-6:
                    dx_sub = float(np.clip((res[my, mx - 1] - res[my, mx + 1]) / denom, -0.5, 0.5))
            if 0 < my < res.shape[0] - 1:
                denom = 2.0 * (res[my - 1, mx] - 2.0 * res[my, mx] + res[my + 1, mx])
                if abs(denom) > 1e-6:
                    dy_sub = float(np.clip((res[my - 1, mx] - res[my + 1, mx]) / denom, -0.5, 0.5))
            return (cx0 + mx + dx_sub) - ix0, (cy0 + my + dy_sub) - iy0, float(mv)

        coords_init = [refine_pt(x, y, search=6) for x, y in pts_full]
        coords = _find_2d_lattice_coords(coords_init, fw, fh, w, h, refine_pt)
        if len(coords) < 2:
            continue

        stroke_dil = cv2.dilate(clean_st, np.ones((5, 5), np.uint8), iterations=1)
        non_stroke = (stroke_dil == 0).astype(np.float32)
        hull_ys, hull_xs = np.where(hull_full)
        n_hull = len(hull_ys)
        if n_hull < 32:
            continue

        def extract_hull_stacks(img_f: np.ndarray, coord_list: list, use_mask_pre=None, fast_bg: bool = False):
            P_l, B_l, S_l = [], [], []
            sigmas = [(2.6, 0.08), (8.5, 0.015)] if fast_bg else [(2.6, 0.08), (5.5, 0.04), (12.0, 0.01)]
            for ex, ey, _mv in coord_list:
                M = np.float32([[1.0, 0.0, -ex], [0.0, 1.0, -ey]])
                p = cv2.warpAffine(
                    img_f, M, (fw, fh),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(-999.0, -999.0, -999.0),
                )
                valid = (p[:, :, 0] > -100.0).astype(np.float32)
                if float(np.mean(valid)) < 0.12:
                    continue
                p_pos = np.clip(p, 0.0, 255.0)
                w_bg = valid * non_stroke
                bg = np.full((fh, fw, 3), np.nan, dtype=np.float32)
                for sig, min_d in sigmas:
                    num = cv2.GaussianBlur(p_pos * w_bg[..., None], (0, 0), sigmaX=sig)
                    den = cv2.GaussianBlur(w_bg, (0, 0), sigmaX=sig)
                    fill = np.isnan(bg[:, :, 0]) & (den >= min_d)
                    if np.any(fill):
                        bg[fill] = (num / np.maximum(den, min_d)[..., None])[fill]
                if use_mask_pre is None:
                    den_s = cv2.GaussianBlur(w_bg, (0, 0), sigmaX=5.0)
                    m1 = cv2.GaussianBlur(p_pos * w_bg[..., None], (0, 0), sigmaX=5.0) / np.maximum(den_s, 0.04)[..., None]
                    m2 = cv2.GaussianBlur((p_pos * p_pos) * w_bg[..., None], (0, 0), sigmaX=5.0) / np.maximum(den_s, 0.04)[..., None]
                    bg_std = np.where(den_s >= 0.04, np.sqrt(np.maximum(0.0, m2 - m1 * m1)).max(axis=2), 10.0)
                    S_l.append(bg_std[hull_ys, hull_xs])
                p_h = p[hull_ys, hull_xs].copy()
                bg_h = bg[hull_ys, hull_xs].copy()
                v_h = valid[hull_ys, hull_xs] == 0
                p_h[v_h] = np.nan
                bg_h[v_h] = np.nan
                P_l.append(p_h)
                B_l.append(bg_h)
            if len(P_l) < 2:
                return None, None, None
            P_h_arr = np.stack(P_l, axis=0)
            B_h_arr = np.stack(B_l, axis=0)
            if use_mask_pre is None:
                S_h_arr = np.stack(S_l, axis=0)
                sm = S_h_arr < 18.0
                any_sm = np.any(sm & (~np.isnan(B_h_arr[:, :, 0])), axis=0)
                use_mask_pre = np.where(any_sm[None, :], sm, ~np.isnan(B_h_arr[:, :, 0]))
            return (
                np.where(use_mask_pre[..., None], P_h_arr, np.nan),
                np.where(use_mask_pre[..., None], B_h_arr, np.nan),
                use_mask_pre,
            )

        P_h, B_h, use_h = extract_hull_stacks(cur_rgb_f, coords)
        if P_h is None:
            continue

        K_eff = P_h.shape[0]
        med_d_h = _fast_nanmedian_axis0((P_h - B_h).reshape(K_eff, -1)).reshape(n_hull, 3)
        d_mag_h = np.linalg.norm(np.nan_to_num(med_d_h), axis=1)
        clean_st_h = clean_st[hull_ys, hull_xs] > 0
        bg_zone_h = stroke_dil[hull_ys, hull_xs] == 0
        bg_noise = float(np.percentile(d_mag_h[bg_zone_h], 95)) if np.any(bg_zone_h) else 4.0

        st_mags = d_mag_h[clean_st_h]
        if len(st_mags) == 0 or float(np.percentile(st_mags, 92)) < 5.5:
            continue

        # 向量化跨背景色彩极值回归，快速求解初始全彩水印色 C_wm
        strong_h = (d_mag_h > max(12.0, bg_noise * 2.2)) & clean_st_h
        C_init = np.full(3, np.nan, dtype=np.float32)
        if np.sum(strong_h) >= 16:
            for min_spread in (42.0, 24.0):
                if np.any(~np.isnan(C_init)):
                    break
                for c in range(3):
                    bv = B_h[:, strong_h, c]
                    pv = P_h[:, strong_h, c]
                    b_lo_v = _fast_nanpercentile_axis0(bv, 5.0)
                    b_hi_v = _fast_nanpercentile_axis0(bv, 95.0)
                    good = (~np.isnan(b_lo_v)) & ((b_hi_v - b_lo_v) > min_spread)
                    if np.sum(good) >= 12:
                        b_g = bv[:, good]
                        p_g = pv[:, good]
                        p15 = _fast_nanpercentile_axis0(b_g, 15.0)[None, :]
                        p85 = _fast_nanpercentile_axis0(b_g, 85.0)[None, :]
                        lo_m = (~np.isnan(b_g)) & (b_g <= p15)
                        hi_m = (~np.isnan(b_g)) & (b_g >= p85)
                        lo_cnt = np.sum(lo_m, axis=0)
                        hi_cnt = np.sum(hi_m, axis=0)
                        bh = np.where(hi_cnt > 0, np.sum(np.where(hi_m, b_g, 0.0), axis=0) / np.maximum(hi_cnt, 1), np.nan)
                        bl = np.where(lo_cnt > 0, np.sum(np.where(lo_m, b_g, 0.0), axis=0) / np.maximum(lo_cnt, 1), np.nan)
                        ph = np.where(hi_cnt > 0, np.sum(np.where(hi_m, p_g, 0.0), axis=0) / np.maximum(hi_cnt, 1), np.nan)
                        pl_v = np.where(lo_cnt > 0, np.sum(np.where(lo_m, p_g, 0.0), axis=0) / np.maximum(lo_cnt, 1), np.nan)
                        ok_s = (~np.isnan(bh)) & (~np.isnan(bl)) & ((bh - bl) > min_spread * 0.9)
                        if np.sum(ok_s) >= 12:
                            av = 1.0 - (ph[ok_s] - pl_v[ok_s]) / (bh[ok_s] - bl[ok_s])
                            ok_a = (av >= 0.10) & (av <= 0.85)
                            if np.sum(ok_a) >= 16:
                                cv_e = (ph[ok_s][ok_a] - (1.0 - av[ok_a]) * bh[ok_s][ok_a]) / av[ok_a]
                                cv_e = cv_e[(cv_e >= -15.0) & (cv_e <= 270.0)]
                                if len(cv_e) >= 16:
                                    C_init[c] = float(np.clip(np.median(cv_e), 0.0, 255.0))

        valid_c = C_init[~np.isnan(C_init)]
        has_bg_variety = len(valid_c) >= 1
        if has_bg_variety:
            C_wm = np.where(np.isnan(C_init), float(np.median(valid_c)), C_init).astype(np.float32)
            em_iters = 3
        else:
            st_deltas = med_d_h[clean_st_h]
            med_sign = float(np.nanmedian(st_deltas)) if np.any(~np.isnan(st_deltas)) else -10.0
            C_wm = np.array([255.0, 255.0, 255.0], dtype=np.float32) if med_sign > 0 else np.array([0.0, 0.0, 0.0], dtype=np.float32)
            em_iters = 1

        alpha_h = np.zeros(n_hull, dtype=np.float32)
        for _it in range(em_iters):
            denom = C_wm[None, None, :] - B_h
            num_d = P_h - B_h
            valid_a = (~np.isnan(denom)) & (~np.isnan(num_d)) & (np.abs(denom) > 28.0)
            a_kc = np.where(valid_a, num_d / np.where(valid_a, denom, 1.0), np.nan)
            alpha_h = np.nan_to_num(
                _fast_nanmedian_axis0(a_kc.transpose(0, 2, 1).reshape(K_eff * 3, n_hull)),
                nan=0.0,
            )
            if has_bg_variety:
                rel = (alpha_h >= 0.16) & clean_st_h
                if np.sum(rel) > 40:
                    a_rel = alpha_h[rel][None, :]
                    for c in range(3):
                        b_r = B_h[:, rel, c]
                        p_r = P_h[:, rel, c]
                        ok = (~np.isnan(b_r)) & (~np.isnan(p_r))
                        if np.sum(ok) > 80:
                            a_b = np.broadcast_to(a_rel, b_r.shape)[ok]
                            cv_v = (p_r[ok] - (1.0 - a_b) * b_r[ok]) / a_b
                            cv_v = cv_v[(cv_v >= -20.0) & (cv_v <= 275.0)]
                            if len(cv_v) > 40:
                                C_wm[c] = float(np.clip(np.median(cv_v), 0.0, 255.0))

        # 真正 100% 实心不透明水印才回退到 LaMa
        alpha_st_vals = alpha_h[clean_st_h]
        if len(alpha_st_vals) > 0 and float(np.percentile(alpha_st_vals, 90)) >= 0.84:
            hp_post_in = gray_f - cv2.GaussianBlur(gray_f, (0, 0), sigmaX=4.0)
            orig_guard = cv2.dilate((np.abs(hp_post_in) > 36.0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            opaque_tpl = np.zeros((fh, fw), dtype=np.uint8)
            opaque_tpl[hull_ys, hull_xs] = (alpha_h >= 0.65).astype(np.uint8) * 255
            for ex, ey, _mv in coords:
                fx0, fy0 = int(round(ex)), int(round(ey))
                ix0, iy0 = max(0, fx0), max(0, fy0)
                ix1, iy1 = min(w, fx0 + fw), min(h, fy0 + fh)
                if ix1 > ix0 and iy1 > iy0:
                    sub_fb = opaque_tpl[(iy0 - fy0):(iy1 - fy0), (ix0 - fx0):(ix1 - fx0)].copy()
                    sub_fb[orig_guard[iy0:iy1, ix0:ix1]] = 0
                    fallback_mask[iy0:iy1, ix0:ix1] = np.maximum(fallback_mask[iy0:iy1, ix0:ix1], sub_fb)
            continue

        a_floor = max(0.02, float(np.percentile(np.maximum(0.0, alpha_h[bg_zone_h]), 95)) * 1.1) if np.any(bg_zone_h) else 0.025
        alpha_h = np.where(alpha_h >= a_floor, np.clip(alpha_h, 0.0, 0.80), 0.0).astype(np.float32)
        if float(np.percentile(alpha_h, 99.5)) < 0.05:
            continue

        alpha_u = np.zeros((fh, fw), dtype=np.float32)
        alpha_u[hull_ys, hull_xs] = alpha_h

        # 逐副本 0.2px 粗到细快速亚像素对齐优化
        c_luma = float(np.mean(C_wm))
        ys_a, xs_a = np.where(alpha_u > 0.12)
        if len(xs_a) >= 20:
            mx_a, my_a = int(np.median(xs_a)), int(np.median(ys_a))
            ax0 = max(0, min(fw - 112, mx_a - 56))
            ay0 = max(0, min(fh - 112, my_a - 56))
            ax1 = min(fw, ax0 + 112)
            ay1 = min(fh, ay0 + 112)
        else:
            ax0, ay0, ax1, ay1 = 0, 0, min(fw, 112), min(fh, 112)

        def eval_shift(sub_g, bx: float, by: float, ix0: int, iy0: int, sw: int, sh: int, ox: float, oy: float):
            M_s = np.float32([[1.0, 0.0, (bx + ox) - ix0], [0.0, 1.0, (by + oy) - iy0]])
            a_sub = np.clip(
                cv2.warpAffine(alpha_u, M_s, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0),
                0.0, 0.80,
            )
            rest = (sub_g - a_sub * c_luma) / np.maximum(0.20, 1.0 - a_sub)
            hp_r = rest - cv2.GaussianBlur(rest, (0, 0), sigmaX=2.0)
            band = (a_sub > 0.04) & (rest > 70.0) & (rest < 248.0)
            if np.sum(band) < 20:
                return 1e18
            return float(np.mean(np.abs(hp_r[band])))

        opt_coords = []
        for ex, ey, mv in coords:
            ix0 = max(0, int(np.floor(ex + ax0)))
            iy0 = max(0, int(np.floor(ey + ay0)))
            ix1 = min(w, int(np.ceil(ex + ax1)))
            iy1 = min(h, int(np.ceil(ey + ay1)))
            if ix1 - ix0 < 24 or iy1 - iy0 < 20:
                ix0, iy0 = max(0, int(np.floor(ex))), max(0, int(np.floor(ey)))
                ix1, iy1 = min(w, int(np.ceil(ex + fw))), min(h, int(np.ceil(ey + fh)))
            best_ox, best_oy = 0.0, 0.0
            if ix1 - ix0 >= 24 and iy1 - iy0 >= 20:
                sub_g = gray_f[iy0:iy1, ix0:ix1]
                best_sc = 1e18
                for ox in (-0.4, 0.0, 0.4):
                    for oy in (-0.4, 0.0, 0.4):
                        sc = eval_shift(sub_g, ex, ey, ix0, iy0, ix1 - ix0, iy1 - iy0, ox, oy)
                        if sc < best_sc:
                            best_sc = sc
                            best_ox, best_oy = ox, oy
                cx_o, cy_o = best_ox, best_oy
                for ox in (cx_o - 0.2, cx_o, cx_o + 0.2):
                    for oy in (cy_o - 0.2, cy_o, cy_o + 0.2):
                        if ox == cx_o and oy == cy_o:
                            continue
                        sc = eval_shift(sub_g, ex, ey, ix0, iy0, ix1 - ix0, iy1 - iy0, ox, oy)
                        if sc < best_sc:
                            best_sc = sc
                            best_ox, best_oy = ox, oy
            opt_coords.append((ex + best_ox, ey + best_oy, mv))

        def project_and_deblend(a_map_3ch: np.ndarray, C_vec: np.ndarray, ring_map=None):
            M_pad = 4
            a_pad = cv2.copyMakeBorder(a_map_3ch, M_pad, M_pad, M_pad, M_pad, cv2.BORDER_CONSTANT, value=(0.0, 0.0, 0.0))
            r_pad = (
                cv2.copyMakeBorder(ring_map, M_pad, M_pad, M_pad, M_pad, cv2.BORDER_CONSTANT, value=(0.0, 0.0, 0.0))
                if ring_map is not None
                else None
            )
            fw_p, fh_p = fw + 2 * M_pad, fh + 2 * M_pad
            full_a = np.zeros((h, w, 3), dtype=np.float32)
            full_r = np.zeros((h, w, 3), dtype=np.float32) if ring_map is not None else None
            best_mag = np.zeros((h, w), dtype=np.float32)

            for ex, ey, _mv in opt_coords:
                ex_p, ey_p = ex - M_pad, ey - M_pad
                fx_i, fy_i = int(np.floor(ex_p)), int(np.floor(ey_p))
                dx, dy = ex_p - fx_i, ey_p - fy_i
                M_b = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
                sh_a = np.clip(
                    cv2.warpAffine(a_pad, M_b, (fw_p + 2, fh_p + 2), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 0.0)),
                    0.0, 0.80,
                )
                jx0, jy0 = max(0, fx_i), max(0, fy_i)
                jx1, jy1 = min(w, fx_i + fw_p + 2), min(h, fy_i + fh_p + 2)
                if jx1 <= jx0 or jy1 <= jy0:
                    continue
                mx0, my0 = jx0 - fx_i, jy0 - fy_i
                mx1, my1 = mx0 + (jx1 - jx0), my0 + (jy1 - jy0)
                full_a[jy0:jy1, jx0:jx1] = np.maximum(full_a[jy0:jy1, jx0:jx1], sh_a[my0:my1, mx0:mx1])
                if ring_map is not None:
                    sh_r = cv2.warpAffine(r_pad, M_b, (fw_p + 2, fh_p + 2), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 0.0))
                    sub_r = sh_r[my0:my1, mx0:mx1]
                    mag_r = np.max(np.abs(sub_r), axis=2)
                    pick = mag_r > best_mag[jy0:jy1, jx0:jx1]
                    best_mag[jy0:jy1, jx0:jx1] = np.where(pick, mag_r, best_mag[jy0:jy1, jx0:jx1])
                    full_r[jy0:jy1, jx0:jx1] = np.where(pick[..., None], sub_r, full_r[jy0:jy1, jx0:jx1])

            out = (cur_rgb_f - full_a * C_vec[None, None, :]) / np.maximum(0.20, 1.0 - full_a)
            if full_r is not None:
                out_u = np.clip(out, 0, 255).astype(np.uint8)
                g_o = cv2.cvtColor(out_u, cv2.COLOR_RGB2GRAY).astype(np.float32)
                hp_o = np.abs(g_o - cv2.GaussianBlur(g_o, (0, 0), sigmaX=3.5))
                orig_text = cv2.dilate((hp_o > 26.0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                out = out - full_r * (~orig_text).astype(np.float32)[..., None]
            return np.clip(out, 0.0, 255.0), full_a

        # 闭环牛顿迭代残差反演：同步微调 3 通道 alpha_3 与跨色域水印色 C_wm
        alpha_3 = np.repeat(alpha_u[..., None], 3, axis=2)
        ring_zone = (cv2.dilate((alpha_u > 0.02).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & hull_full
        ring_h = ring_zone[hull_ys, hull_xs]

        # 若副本数 >= 4，执行 2 轮闭环残差修正与周期性振铃抵消
        if len(opt_coords) >= 4:
            for _cl in range(2):
                out_cur, _ = project_and_deblend(alpha_3, C_wm)
                O_h, OB_h, _ = extract_hull_stacks(out_cur, opt_coords, use_mask_pre=use_h, fast_bg=True)
                if O_h is None:
                    break
                R_h = O_h - OB_h
                K_o = O_h.shape[0]
                a3_h = alpha_3[hull_ys, hull_xs]
                denom_n = O_h - C_wm[None, None, :]
                valid_n = (~np.isnan(R_h)) & (~np.isnan(denom_n)) & (np.abs(denom_n) > 35.0)
                da_kc = np.where(valid_n, -R_h * (1.0 - a3_h[None, ...]) / np.where(valid_n, denom_n, 1.0), np.nan)
                da_h = np.nan_to_num(_fast_nanmedian_axis0(da_kc.reshape(K_o, -1)).reshape(n_hull, 3), nan=0.0)
                da_h[~ring_h] = 0.0
                a3_h = np.clip(a3_h + 0.85 * da_h, 0.0, 0.80)
                a_med = np.median(a3_h, axis=1, keepdims=True)
                a3_h = np.clip(a3_h, np.maximum(0.0, a_med - 0.07), np.minimum(0.80, a_med + 0.07))
                a3_h[np.max(a3_h, axis=1) < 0.015] = 0.0
                alpha_3[hull_ys, hull_xs] = a3_h

                if has_bg_variety:
                    strong_a = (np.mean(a3_h, axis=1) >= 0.20) & clean_st_h
                    if np.sum(strong_a) > 40:
                        for c in range(3):
                            r_s = R_h[:, strong_a, c]
                            b_s = OB_h[:, strong_a, c]
                            a_s = a3_h[strong_a, c][None, :]
                            ok = (~np.isnan(r_s)) & (~np.isnan(b_s))
                            if np.sum(ok) > 100:
                                bv = b_s[ok]
                                rv = r_s[ok]
                                av = np.broadcast_to(a_s, r_s.shape)[ok]
                                p03, p97 = float(np.percentile(bv, 3)), float(np.percentile(bv, 97))
                                if p97 - p03 > 45.0:
                                    lo = bv <= float(np.percentile(bv, 5))
                                    hi = bv >= float(np.percentile(bv, 95))
                                    if np.sum(lo) >= 30 and np.sum(hi) >= 30:
                                        b_lo, b_hi = float(np.median(bv[lo])), float(np.median(bv[hi]))
                                        r_lo, r_hi = float(np.median(rv[lo])), float(np.median(rv[hi]))
                                        a_m = float(np.median(av))
                                        slope = (r_hi - r_lo) / (b_hi - b_lo)
                                        r_at_C = r_lo + slope * (C_wm[c] - b_lo)
                                        dC = float(np.clip(r_at_C * (1.0 - a_m) / max(a_m, 0.15), -15.0, 15.0))
                                        C_wm[c] = float(np.clip(C_wm[c] + 0.72 * dC, 0.0, 255.0))

            out_pre, _ = project_and_deblend(alpha_3, C_wm)
            O_f, OB_f, _ = extract_hull_stacks(out_pre, opt_coords, use_mask_pre=use_h, fast_bg=True)
            if O_f is not None:
                r_ring_h = np.nan_to_num(_fast_nanmedian_axis0((O_f - OB_f).reshape(O_f.shape[0], -1)).reshape(n_hull, 3), nan=0.0)
                r_ring_h[~ring_h] = 0.0
                r_ring_h = np.clip(r_ring_h, -12.0, 12.0)
                r_ring_h[np.abs(r_ring_h) < 1.2] = 0.0
                r_ring = np.zeros((fh, fw, 3), dtype=np.float32)
                r_ring[hull_ys, hull_xs] = r_ring_h
            else:
                r_ring = None
        else:
            r_ring = None

        out_pass, full_a = project_and_deblend(alpha_3, C_wm, ring_map=r_ring)

        # 1px 弱边界保边双边微修：仅柔化 JPEG DCT 振铃微弱浮雕边缘，不糊化正文文字、防伪底纹或木纹
        out_u8_pre = np.clip(out_pass, 0, 255).astype(np.uint8)
        a_max = np.max(full_a, axis=2)
        rim_px = (cv2.dilate((a_max > 0.06).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (a_max < 0.36)
        g_o = cv2.cvtColor(out_u8_pre, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hp_o = np.abs(g_o - cv2.GaussianBlur(g_o, (0, 0), sigmaX=3.5))
        orig_guard = cv2.dilate((hp_o > 24.0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        polish_mask = rim_px & (~orig_guard)
        if np.any(polish_mask):
            bil = cv2.bilateralFilter(out_u8_pre, d=5, sigmaColor=14, sigmaSpace=3)
            out_pass = np.where(
                polish_mask[..., None],
                0.65 * bil.astype(np.float32) + 0.35 * out_pass,
                out_pass,
            )

        cur_rgb_f = np.clip(out_pass, 0.0, 255.0)

    return np.clip(cur_rgb_f, 0, 255).astype(np.uint8), fallback_mask


def build_post_deblend_lama_mask(cur_img_u8: np.ndarray, orig_img_u8: np.ndarray, extra_boxes: list) -> np.ndarray:
    """
    在无损反混合剥离重复水印之后，校验剩余边角/单处水印候选框：
    - 若候选框原本只是重复平铺水印的一部分，剥离后该区域高频残差会大幅下降，自动跳过不送 LaMa；
    - 若候选框确实是独立角标/单处水印（如 B612 / 平台角标 / 居中单水印），紧致收束到实际笔画范围再交给 LaMa。
    """
    h, w = cur_img_u8.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if not extra_boxes:
        return mask

    cur_gray = cv2.cvtColor(cur_img_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    orig_gray = cv2.cvtColor(orig_img_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    cur_hp = np.abs(cur_gray - cv2.GaussianBlur(cur_gray, (0, 0), sigmaX=4.0))
    orig_hp = np.abs(orig_gray - cv2.GaussianBlur(orig_gray, (0, 0), sigmaX=4.0))
    changed_px = np.max(np.abs(cur_img_u8.astype(np.int16) - orig_img_u8.astype(np.int16)), axis=2) > 10

    for item in extra_boxes:
        x0, y0, x1, y1, sc = item[:5]
        is_corner = bool(item[5]) if len(item) > 5 else False
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w, int(x1)), min(h, int(y1))
        if x1 - x0 < 10 or y1 - y0 < 10:
            continue

        c_sub = cur_hp[y0:y1, x0:x1]
        o_sub = orig_hp[y0:y1, x0:x1]
        ch_sub = changed_px[y0:y1, x0:x1]
        # 若该候选框内原本的高对比笔画已有 >22% 被反混合清掉，或整体改动显著且高频大幅下降，说明属重复水印边界而非独立角标
        orig_fg = o_sub >= 10.0
        n_orig_fg = int(np.sum(orig_fg))
        r_ch = (float(np.sum(orig_fg & ch_sub)) / n_orig_fg) if n_orig_fg >= 16 else 0.0
        tot_ch = float(np.mean(ch_sub))
        c_p95 = float(np.percentile(c_sub, 95))
        o_p95 = float(np.percentile(o_sub, 95))
        if r_ch > 0.22 or (tot_ch > 0.05 and o_p95 > 12.0 and c_p95 < o_p95 * 0.72):
            continue
        if c_p95 < 10.0 or (o_p95 > 12.0 and c_p95 < o_p95 * 0.58):
            continue

        thr = max(5.0, c_p95 * 0.35)
        if is_corner and sc < 0.34 and not _is_2d_structured(c_sub, thr):
            continue

        # 收束到实际可见笔画紧致边界，避免大矩形误伤附近边缘/正文
        ys, xs = np.where(c_sub >= max(6.0, c_p95 * 0.30))
        if len(xs) >= 16:
            pad = 6
            tx0 = max(x0, x0 + int(xs.min()) - pad)
            ty0 = max(y0, y0 + int(ys.min()) - pad)
            tx1 = min(x1, x0 + int(xs.max()) + pad + 1)
            ty1 = min(y1, y0 + int(ys.max()) + pad + 1)
            cv2.rectangle(mask, (tx0, ty0), (tx1, ty1), 255, -1)
        else:
            cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)

    return mask


class WatermarkDetector:
    """基于 YOLO11 候选 + 紧凑重复文字模板提取的智能水印检测器"""

    def __init__(self, model_path: str | None = None):
        self.model_path = model_path or get_detector_model_path()
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"未找到水印检测模型: {self.model_path}")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.session = ort.InferenceSession(
            self.model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def _infer_crop(self, crop_rgb: np.ndarray, offset_x: int, offset_y: int, conf_thresh: float):
        ch, cw = crop_rgb.shape[:2]
        if ch < 8 or cw < 8:
            return [], []
        scale = 640.0 / max(ch, cw)
        nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
        resized = cv2.resize(crop_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((640, 640, 3), dtype=np.uint8)
        canvas[:nh, :nw] = resized
        tensor = (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

        out = self.session.run(None, {self.input_name: tensor})[0][0].T
        hits = out[out[:, 4] >= conf_thresh]
        boxes, scores = [], []
        for r in hits:
            cx, cy, bw, bh, sc = float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4])
            x0 = (cx - bw / 2.0) / scale + offset_x
            y0 = (cy - bh / 2.0) / scale + offset_y
            w_orig = bw / scale
            h_orig = bh / scale
            if w_orig >= 6 and h_orig >= 6:
                boxes.append([x0, y0, w_orig, h_orig])
                scores.append(sc)
        return boxes, scores

    def detect(self, image_rgb: np.ndarray, conf_thresh: float = 0.22):
        """原始全图 + 2x2 重叠分块 YOLO 检测，返回 (mask_u8, boxes_xyxy_score)"""
        img_h, img_w = image_rgb.shape[:2]
        regions = [(0, 0, img_w, img_h)]

        if max(img_w, img_h) >= 700:
            mid_x, mid_y = img_w // 2, img_h // 2
            ov_x, ov_y = max(40, int(img_w * 0.1)), max(40, int(img_h * 0.1))
            regions.extend([
                (0, 0, min(img_w, mid_x + ov_x), min(img_h, mid_y + ov_y)),
                (max(0, mid_x - ov_x), 0, img_w, min(img_h, mid_y + ov_y)),
                (0, max(0, mid_y - ov_y), min(img_w, mid_x + ov_x), img_h),
                (max(0, mid_x - ov_x), max(0, mid_y - ov_y), img_w, img_h),
            ])

        all_boxes, all_scores = [], []
        for tx0, ty0, tx1, ty1 in regions:
            b, s = self._infer_crop(image_rgb[ty0:ty1, tx0:tx1], tx0, ty0, conf_thresh)
            all_boxes.extend(b)
            all_scores.extend(s)

        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        if not all_boxes:
            return mask, []

        keep = cv2.dnn.NMSBoxes(all_boxes, all_scores, conf_thresh, 0.42)
        if len(keep) == 0:
            return mask, []

        final_boxes = []
        pad = max(6, int(min(img_w, img_h) * 0.008))
        for idx in keep.flatten():
            x, y, bw, bh = all_boxes[idx]
            sc = all_scores[idx]
            x0 = max(0, int(round(x)) - pad)
            y0 = max(0, int(round(y)) - pad)
            x1 = min(img_w, int(round(x + bw)) + pad)
            y1 = min(img_h, int(round(y + bh)) + pad)
            if x1 > x0 and y1 > y0:
                cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
                final_boxes.append((x0, y0, x1, y1, sc))

        return mask, final_boxes

    def detect_smart(self, image_rgb: np.ndarray, mode: str = "repeat_corner", sensitivity: str = "standard"):
        """
        多因子智能水印识别：
        - 任何模式下均优先识别重复平铺水印并生成 deblend_plans 走无损闭环反混合（保护底层正文、人像与底纹）。
        - mode='repeat': 仅保留全图重复出现（>=2 处自相似匹配）的文字/图标水印
        - mode='repeat_corner': 额外纳入四角/外缘的单次品牌角标/Logo（例如 B612 / 抖音 / 相机水印），并在反混合后二次校验去重
        - mode='all': 先无损剥离重复水印，其余未消除的单处/居中水印交由紧致 LaMa 擦除
        """
        h, w = image_rgb.shape[:2]
        yolo_thresh = 0.12 if sensitivity == "high" else 0.16
        _, raw_yolo = self.detect(image_rgb, conf_thresh=yolo_thresh)

        proc_scale = min(1.0, 960.0 / max(h, w))
        hp_dom, hp_sharp, abs_sh_rgb, gmag, pw, ph = _build_feature_maps(image_rgb, proc_scale)

        # 1. 紧凑单条局部候选（经典残差连通块），与紧凑 YOLO 框并行校验，避免大框跨多行
        classical_boxes = _propose_classical_boxes(abs_sh_rgb, pw, ph)
        yolo_compact = []
        for x0, y0, x1, y1, sc in raw_yolo:
            sx0, sy0 = int(round(x0 * proc_scale)), int(round(y0 * proc_scale))
            sx1, sy1 = int(round(x1 * proc_scale)), int(round(y1 * proc_scale))
            tb = _tighten_box_on_hp(abs_sh_rgb, sx0, sy0, sx1, sy1)
            if tb is not None:
                bw_t, bh_t = tb[2] - tb[0], tb[3] - tb[1]
                # 优先排紧凑单条水印，过大的多行方框放到后面
                if bw_t <= 360 and bh_t <= 260:
                    yolo_compact.append((tb, sc, True))

        # 给紧凑经典短语框和紧凑 YOLO 框按初步重复匹配数挑优
        all_cands = [(tb, 0.0, False) for tb in classical_boxes[:16]] + yolo_compact

        yolo_init_thr = 0.30 if sensitivity == "high" else 0.34
        yolo_ref_thr = 0.39 if sensitivity == "high" else 0.43
        cls_init_thr = 0.38 if sensitivity == "high" else 0.40
        cls_ref_thr = 0.46 if sensitivity == "high" else 0.48

        stroke_mask_small = np.zeros((ph, pw), dtype=np.uint8)
        covered_mask = np.zeros((ph, pw), dtype=np.uint8)
        confirmed_boxes_orig = []
        deblend_plans = []

        # 预评估紧凑候选的匹配副本数，优先处理覆盖最完整、重复数最多的单条模板家族
        scored_cands = []
        for tb, y_sc, is_yolo in all_cands:
            tx0, ty0, tx1, ty1 = tb
            bw_c, bh_c = tx1 - tx0, ty1 - ty0
            c_init = yolo_init_thr if is_yolo else cls_init_thr
            peaks1, _, _, _ = _match_template_peaks(
                hp_dom, gmag, hp_dom[ty0:ty1, tx0:tx1], gmag[ty0:ty1, tx0:tx1],
                corr_thresh=c_init, pad_frac=0.0,
            )
            if len(peaks1) >= 2:
                # 超过 6 处即已确认属平铺重复，不再让半截碎片模板借数量优势压过完整短语模板
                size_score = float(np.sqrt(max(1, bw_c * bh_c)))
                compact_penalty = 1.0 if (bw_c * bh_c <= 52000) else 0.45
                rank_val = min(len(peaks1), 6) * size_score * compact_penalty + (4.0 if is_yolo else 0.0)
                scored_cands.append((rank_val, tb, is_yolo, peaks1))

        scored_cands.sort(key=lambda item: item[0], reverse=True)

        for _, tb, is_yolo, peaks1 in scored_cands:
            tx0, ty0, tx1, ty1 = tb
            area = max(1, (tx1 - tx0) * (ty1 - ty0))
            if np.sum(covered_mask[ty0:ty1, tx0:tx1] > 0) / area > 0.40:
                continue

            recovered = _extract_clean_median_template(hp_dom, hp_sharp, gmag, peaks1)
            if recovered is None:
                continue
            clean_hp, clean_gm, clean_stroke, tpl_mask, hull_mask = recovered

            c_ref = yolo_ref_thr if is_yolo else cls_ref_thr
            peaks2, _, _, _ = _match_template_peaks(
                hp_dom, gmag, clean_hp, clean_gm,
                corr_thresh=c_ref, tpl_mask=tpl_mask, pad_frac=0.82,
            )
            if len(peaks2) < 2:
                continue

            if not is_yolo:
                sorted_sc = sorted([p[4] for p in peaks2], reverse=True)
                if len(sorted_sc) < 2 or sorted_sc[1] < 0.50:
                    continue

            ch, cw = clean_stroke.shape[:2]
            centers_x = [0.5 * (p[0] + p[2]) for p in peaks2]
            centers_y = [0.5 * (p[1] + p[3]) for p in peaks2]
            span_x = max(centers_x) - min(centers_x)
            span_y = max(centers_y) - min(centers_y)
            if not is_yolo and max(cw, ch) < 52 and (span_x < 22 or span_y < 22):
                continue
            if not is_yolo and len(peaks2) == 2 and max(span_x / pw, span_y / ph) < 0.20:
                continue

            stamp = cv2.dilate(clean_stroke * 255, np.ones((3, 3), np.uint8), iterations=1) & hull_mask
            # 防止子短语模板（同一网格切片）与已覆盖计划重复生成冗余 plan
            hit_total = 0
            hit_covered = 0
            for px0, py0, _px1, _py1, _m_sc in peaks2:
                ix0, iy0 = max(0, px0), max(0, py0)
                ix1, iy1 = min(pw, px0 + cw), min(ph, py0 + ch)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                st_sub = stamp[(iy0 - py0):(iy1 - py0), (ix0 - px0):(ix1 - px0)] > 0
                n_st = int(np.sum(st_sub))
                if n_st > 0:
                    hit_total += n_st
                    hit_covered += int(np.sum(st_sub & (covered_mask[iy0:iy1, ix0:ix1] > 0)))
            if hit_total > 0 and (hit_covered / hit_total) > 0.35:
                continue

            fw = max(1, int(round(cw / proc_scale)))
            fh = max(1, int(round(ch / proc_scale)))
            boxes_full = []

            for px0, py0, _px1, _py1, m_sc in peaks2:
                ix0, iy0 = max(0, px0), max(0, py0)
                ix1, iy1 = min(pw, px0 + cw), min(ph, py0 + ch)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                st_sub = stamp[(iy0 - py0):(iy1 - py0), (ix0 - px0):(ix1 - px0)]
                stroke_mask_small[iy0:iy1, ix0:ix1] = np.maximum(stroke_mask_small[iy0:iy1, ix0:ix1], st_sub)
                cv2.rectangle(covered_mask, (ix0, iy0), (ix1, iy1), 255, -1)

                fx0 = int(round(px0 / proc_scale))
                fy0 = int(round(py0 / proc_scale))
                boxes_full.append((fx0, fy0, fx0 + fw, fy0 + fh))
                confirmed_boxes_orig.append((max(0, fx0), max(0, fy0), min(w, fx0 + fw), min(h, fy0 + fh), m_sc))

            deblend_plans.append({
                "proc_scale": proc_scale,
                "tw_s": cw,
                "th_s": ch,
                "tpl_mask": tpl_mask,
                "hull_mask": hull_mask,
                "peaks_small": peaks2,
                "boxes_full": boxes_full,
            })

        mask = cv2.resize(stroke_mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
        extra_lama_mask = np.zeros((h, w), dtype=np.uint8)
        extra_lama_boxes = []

        # 用于低置信度角标的 2D 结构快速过滤，避免把纯阴影边缘误判成角标
        gray_orig = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hp_orig = np.abs(gray_orig - cv2.GaussianBlur(gray_orig, (0, 0), sigmaX=4.0))

        filtered_non_repeat = 0
        for x0, y0, x1, y1, sc in raw_yolo:
            sub_hit = float(np.mean(mask[y0:y1, x0:x1] > 0)) if (x1 > x0 and y1 > y0) else 0.0
            if sub_hit > 0.18:
                continue

            if mode == "all":
                all_thr = 0.14 if sensitivity == "high" else 0.22
                if sc >= all_thr:
                    cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
                    cv2.rectangle(extra_lama_mask, (x0, y0), (x1, y1), 255, -1)
                    extra_lama_boxes.append((x0, y0, x1, y1, sc, False))
                    confirmed_boxes_orig.append((x0, y0, x1, y1, sc))
                    continue

            if mode == "repeat_corner" and sc >= (0.12 if sensitivity == "high" else 0.17):
                cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                bw_orig, bh_orig = x1 - x0, y1 - y0
                near_lr = (cx < w * 0.20) or (cx > w * 0.80)
                near_tb = (cy < h * 0.18) or (cy > h * 0.82)
                is_strict_corner = near_tb and near_lr
                is_edge_hi = near_tb and (cy > h * 0.88 or cy < h * 0.12) and sc >= 0.34
                if (is_strict_corner or is_edge_hi) and bw_orig < w * 0.32 and bh_orig < h * 0.20:
                    c_sub = hp_orig[y0:y1, x0:x1]
                    c_p95 = float(np.percentile(c_sub, 95)) if c_sub.size else 0.0
                    thr_c = max(5.0, c_p95 * 0.35)
                    if c_p95 >= 12.0 and (sc >= 0.34 or _is_2d_structured(c_sub, thr_c)):
                        cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
                        cv2.rectangle(extra_lama_mask, (x0, y0), (x1, y1), 255, -1)
                        extra_lama_boxes.append((x0, y0, x1, y1, sc, True))
                        confirmed_boxes_orig.append((x0, y0, x1, y1, sc))
                        continue
            if sc >= 0.18:
                filtered_non_repeat += 1

        meta = {
            "raw_yolo": len(raw_yolo),
            "confirmed": len(confirmed_boxes_orig),
            "filtered_non_repeat": filtered_non_repeat,
            "deblend_plans": deblend_plans,
            "extra_lama_mask": extra_lama_mask,
            "extra_lama_boxes": extra_lama_boxes,
            "is_fine_mask": (len(extra_lama_boxes) == 0 and len(deblend_plans) > 0),
        }
        return mask, confirmed_boxes_orig, meta


def _merge_boxes(boxes):
    """合并重叠度较高的裁剪区域，减少重复推理并保持邻近笔画上下文一致"""
    if not boxes:
        return []
    merged = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        next_boxes = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            ax0, ay0, ax1, ay1 = merged[i]
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                bx0, by0, bx1, by1 = merged[j]
                ix0, iy0 = max(ax0, bx0), max(ay0, by0)
                ix1, iy1 = min(ax1, bx1), min(ay1, by1)
                if ix1 > ix0 and iy1 > iy0:
                    inter = (ix1 - ix0) * (iy1 - iy0)
                    area_a = (ax1 - ax0) * (ay1 - ay0)
                    area_b = (bx1 - bx0) * (by1 - by0)
                    if inter / max(1, min(area_a, area_b)) > 0.35:
                        ax0, ay0 = min(ax0, bx0), min(ay0, by0)
                        ax1, ay1 = max(ax1, bx1), max(ay1, by1)
                        used[j] = True
                        changed = True
            next_boxes.append([ax0, ay0, ax1, ay1])
        merged = next_boxes
    return [tuple(b) for b in merged]


def _extract_context_boxes(mask_bin: np.ndarray, img_h: int, img_w: int):
    """
    为遮罩连通域计算高分辨率上下文裁剪窗口：
    - 常规/中小水印：尽量保持 512 像素 1:1 近原分辨率，避免过度缩放糊化细节；
    - 长条形大水印（例如横向底栏/长手动涂抹）：切分为重叠 512x512 高清瓦片逐块修复（不重新合并成大图）。
    """
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)
    normal_boxes = []
    tiled_boxes = []
    for lbl in range(1, num_labels):
        x, y, w, h, area = stats[lbl]
        if area <= 0:
            continue
        if max(w, h) > 360 and min(w, h) <= 280 and (img_w >= 512 or img_h >= 512):
            tile = 512
            stride = 340
            xs = list(range(max(0, x - 80), max(1, x + w - tile + 80) + 1, stride))
            if not xs or xs[-1] + tile < min(img_w, x + w + 48):
                xs.append(max(0, min(img_w - tile, x + w + 48 - tile)))
            ys = list(range(max(0, y - 80), max(1, y + h - tile + 80) + 1, stride))
            if not ys or ys[-1] + tile < min(img_h, y + h + 48):
                ys.append(max(0, min(img_h - tile, y + h + 48 - tile)))
            tiled = []
            valid_all = True
            for tx0 in xs:
                tx0 = max(0, min(img_w - min(img_w, tile), tx0))
                tx1 = min(img_w, tx0 + tile)
                for ty0 in ys:
                    ty0 = max(0, min(img_h - min(img_h, tile), ty0))
                    ty1 = min(img_h, ty0 + tile)
                    sub_m = mask_bin[ty0:ty1, tx0:tx1]
                    hit_ratio = float(np.mean(sub_m > 0))
                    if hit_ratio > 0.0:
                        if hit_ratio > 0.68:
                            valid_all = False
                        tiled.append((tx0, ty0, tx1, ty1))
            if valid_all and tiled:
                tiled_boxes.extend(tiled)
                continue

        side = max(512, int(max(w, h) * 2.0))
        side_w = min(img_w, side)
        side_h = min(img_h, side)
        cx = x + w // 2
        cy = y + h // 2
        x0 = max(0, min(img_w - side_w, cx - side_w // 2))
        y0 = max(0, min(img_h - side_h, cy - side_h // 2))
        x1 = min(img_w, x0 + side_w)
        y1 = min(img_h, y0 + side_h)
        normal_boxes.append((x0, y0, x1, y1))
    return _merge_boxes(normal_boxes) + tiled_boxes


class LamaInpainter:
    def __init__(self, model_path: str | None = None):
        self.model_path = model_path or get_default_model_path()
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"未找到模型文件: {self.model_path}")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.session = ort.InferenceSession(
            self.model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inputs = self.session.get_inputs()
        self.img_input_name = inputs[0].name
        self.mask_input_name = inputs[1].name
        for inp in inputs:
            if "mask" in inp.name.lower():
                self.mask_input_name = inp.name
            elif "image" in inp.name.lower() or "img" in inp.name.lower():
                self.img_input_name = inp.name

    def _run_patch_512(self, patch_rgb: np.ndarray, patch_mask: np.ndarray) -> np.ndarray:
        """对单个裁剪块执行 512x512 LaMa 推理（自动方形填充保持比例）"""
        h, w = patch_rgb.shape[:2]
        max_dim = max(h, w)
        pad_bottom = max_dim - h
        pad_right = max_dim - w

        if pad_bottom > 0 or pad_right > 0:
            sq_img = cv2.copyMakeBorder(patch_rgb, 0, pad_bottom, 0, pad_right, cv2.BORDER_REFLECT_101)
            sq_mask = cv2.copyMakeBorder(patch_mask, 0, pad_bottom, 0, pad_right, cv2.BORDER_CONSTANT, value=0)
        else:
            sq_img = patch_rgb
            sq_mask = patch_mask

        interp_img = cv2.INTER_AREA if max_dim > 512 else cv2.INTER_LANCZOS4
        in_img = cv2.resize(sq_img, (512, 512), interpolation=interp_img)
        in_mask = cv2.resize(sq_mask, (512, 512), interpolation=cv2.INTER_NEAREST)

        img_tensor = (in_img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        mask_tensor = np.where(in_mask > 127, 1.0, 0.0).astype(np.float32)[None, None, ...]

        out_tensor = self.session.run(
            None,
            {self.img_input_name: img_tensor, self.mask_input_name: mask_tensor},
        )[0]

        out_512 = np.clip(out_tensor[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)
        out_sq = cv2.resize(
            out_512,
            (max_dim, max_dim),
            interpolation=cv2.INTER_LANCZOS4 if max_dim > 512 else cv2.INTER_AREA,
        )
        return out_sq[:h, :w]

    def inpaint(self, image_rgb: np.ndarray, mask_u8: np.ndarray, progress_cb=None, fine_mask: bool = False) -> np.ndarray:
        """对 RGB uint8 原图执行局部 AI 修复擦除，未涂抹区域 100% 保持原像素。"""
        if image_rgb is None or mask_u8 is None:
            raise ValueError("图片或遮罩数据为空")

        mask_bin = (mask_u8 > 0).astype(np.uint8)
        if not np.any(mask_bin):
            return image_rgb.copy()

        k_size = 7 if fine_mask else 15
        f_dil = 3 if fine_mask else 5
        f_blur = 5 if fine_mask else 9

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        mask_dilated = cv2.dilate(mask_bin, kernel, iterations=1) * 255

        img_h, img_w = image_rgb.shape[:2]
        boxes = _extract_context_boxes(mask_dilated // 255, img_h, img_w)
        if not boxes:
            return image_rgb.copy()

        result = image_rgb.copy()
        total = len(boxes)

        for idx, (x0, y0, x1, y1) in enumerate(boxes):
            if progress_cb:
                progress_cb(idx, total)

            crop_img = result[y0:y1, x0:x1]
            crop_mask = mask_dilated[y0:y1, x0:x1]
            inpainted_crop = self._run_patch_512(crop_img, crop_mask)

            core_alpha = (crop_mask > 127).astype(np.float32)
            feather_mask = cv2.dilate(crop_mask, np.ones((f_dil, f_dil), np.uint8), iterations=1)
            feather_alpha = cv2.GaussianBlur(feather_mask.astype(np.float32) / 255.0, (f_blur, f_blur), 0)
            alpha = np.maximum(core_alpha, feather_alpha)[..., None]

            blended = inpainted_crop.astype(np.float32) * alpha + crop_img.astype(np.float32) * (1.0 - alpha)
            result[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)

        if progress_cb:
            progress_cb(total, total)

        return result
