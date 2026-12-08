"""
万能Box · AI 图片去水印（重复水印智能识别 + 手动擦除 · Windows 离线桌面版）
- 内置 YOLO11 检测模型 + 重复纹理自相似校验引擎 + LaMa 图像修复模型，全本地 CPU 离线运行
- 默认采用「仅去重复水印（保原文）」模式：自动识别重复文字/图标/平铺水印，并保护图片原本正文与人像不被误删
- 同时支持「重复 + 边角标志」「全图无差别检测」与「画笔涂抹 / 框选矩形」精准处理
"""

import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from PIL import Image, ImageTk, ImageGrab, ImageDraw

try:
    from ctypes import windll
    windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

from watermark_engine import (
    LamaInpainter,
    WatermarkDetector,
    apply_subpixel_deblend_plans,
    build_post_deblend_lama_mask,
)


class WatermarkRemoverApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("万能Box · AI 图片去水印（智能防误删 + 离线桌面版）")
        self.root.geometry("1120x760")
        self.root.minsize(840, 580)
        self.root.configure(bg="#0f172a")

        self.detector = None
        self.detector_error = ""
        self.detector_ready_event = threading.Event()

        self.inpainter = None
        self.model_error = ""
        self.model_ready_event = threading.Event()
        self.is_busy = False

        self.file_path = ""
        self.orig_pil = None
        self.work_pil = None
        self.mask_pil = None
        self.pending_deblend_plans = []
        self.pending_extra_lama_mask = None
        self.pending_extra_lama_boxes = []
        self.pending_auto_mask = None
        self.pending_is_fine_mask = False
        self.undo_history = []

        self.disp_photo = None
        self.disp_scale = 1.0
        self.disp_ox = 0
        self.disp_oy = 0
        self.disp_w = 0
        self.disp_h = 0

        self.tool_mode = tk.StringVar(value="brush")          # 'brush' | 'rect'
        self.mode_choices = {
            "智能去水印(重复+角标)": "repeat_corner",
            "仅重复水印(严格保原文)": "repeat",
            "全图检测(含单处水印)": "all",
        }
        self.detect_mode_label = tk.StringVar(value="智能去水印(重复+角标)")
        self.high_sens = tk.BooleanVar(value=False)           # False='standard' | True='high'
        self.brush_size = tk.IntVar(value=28)
        self.show_original = False
        self.last_pt = None
        self.erase_last_pt = None
        self.rect_start = None
        self.rect_preview_id = None

        self._init_styles()
        self._build_ui()
        self._bind_events()
        self._load_models_async()

    def _init_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background="#0f172a", foreground="#f8fafc", font=("Microsoft YaHei UI", 9))
        style.configure("TLabel", background="#0f172a", foreground="#f8fafc")
        style.configure("Primary.TButton", font=("Microsoft YaHei UI", 10, "bold"), background="#0284c7", foreground="#ffffff", borderwidth=0, padding=(16, 9))
        style.map("Primary.TButton", background=[("active", "#0369a1"), ("disabled", "#334155")])
        style.configure("Action.TButton", font=("Microsoft YaHei UI", 9), background="#334155", foreground="#f8fafc", borderwidth=0, padding=(10, 6))
        style.map("Action.TButton", background=[("active", "#475569"), ("disabled", "#1e293b")])
        style.configure("Detect.TButton", font=("Microsoft YaHei UI", 9, "bold"), background="#4f46e5", foreground="#ffffff", borderwidth=0, padding=(12, 6))
        style.map("Detect.TButton", background=[("active", "#4338ca"), ("disabled", "#334155")])
        style.configure("Success.TButton", font=("Microsoft YaHei UI", 10, "bold"), background="#059669", foreground="#ffffff", borderwidth=0, padding=(16, 9))
        style.map("Success.TButton", background=[("active", "#047857"), ("disabled", "#334155")])
        style.configure("Dark.TCombobox", fieldbackground="#0f172a", background="#334155", foreground="#f8fafc", arrowcolor="#38bdf8", padding=5)
        style.map("Dark.TCombobox", fieldbackground=[("readonly", "#0f172a")], foreground=[("readonly", "#f8fafc")])

    def _build_ui(self):
        # 1. 顶部工具栏
        top = tk.Frame(self.root, bg="#1e293b", padx=16, pady=10)
        top.pack(fill="x", side="top")

        title_row = tk.Frame(top, bg="#1e293b")
        title_row.pack(fill="x", pady=(0, 8))
        tk.Label(
            title_row,
            text="万能Box · AI 图片去水印（重复水印智能识别 + 保原文）",
            bg="#1e293b",
            fg="#38bdf8",
            font=("Microsoft YaHei UI", 12, "bold"),
        ).pack(side="left")

        self.status_var = tk.StringVar(value="正在准备检测与修复模型...")
        tk.Label(
            title_row,
            textvariable=self.status_var,
            bg="#1e293b",
            fg="#cbd5e1",
            font=("Microsoft YaHei UI", 9),
        ).pack(side="right")

        ctrl_row = tk.Frame(top, bg="#1e293b")
        ctrl_row.pack(fill="x")

        ttk.Button(ctrl_row, text="打开图片", style="Action.TButton", command=self._open_file).pack(side="left", padx=(0, 6))
        ttk.Button(ctrl_row, text="粘贴截图 (Ctrl+V)", style="Action.TButton", command=self._paste_clipboard).pack(side="left", padx=(0, 10))

        self.btn_detect = ttk.Button(ctrl_row, text="自动识别水印", style="Detect.TButton", command=self._run_auto_detect, state="disabled")
        self.btn_detect.pack(side="left", padx=(0, 12))

        tk.Radiobutton(
            ctrl_row, text="画笔", variable=self.tool_mode, value="brush",
            bg="#1e293b", fg="#f8fafc", selectcolor="#0f172a", activebackground="#1e293b", activeforeground="#38bdf8"
        ).pack(side="left", padx=(0, 4))
        tk.Radiobutton(
            ctrl_row, text="框选", variable=self.tool_mode, value="rect",
            bg="#1e293b", fg="#f8fafc", selectcolor="#0f172a", activebackground="#1e293b", activeforeground="#38bdf8"
        ).pack(side="left", padx=(0, 8))

        tk.Label(ctrl_row, text="笔刷:", bg="#1e293b", fg="#cbd5e1").pack(side="left", padx=(0, 4))
        self.brush_scale = tk.Scale(
            ctrl_row, from_=8, to=90, orient="horizontal", variable=self.brush_size,
            bg="#1e293b", fg="#f8fafc", troughcolor="#0f172a", highlightthickness=0, length=95, showvalue=True
        )
        self.brush_scale.pack(side="left", padx=(0, 10))

        self.btn_undo = ttk.Button(ctrl_row, text="撤销", style="Action.TButton", command=self._undo)
        self.btn_undo.pack(side="left", padx=(0, 6))

        self.btn_clear = ttk.Button(ctrl_row, text="清空标记", style="Action.TButton", command=self._clear_mask)
        self.btn_clear.pack(side="left", padx=(0, 6))

        self.btn_compare = ttk.Button(ctrl_row, text="按住看原图", style="Action.TButton")
        self.btn_compare.pack(side="left")
        self.btn_compare.bind("<ButtonPress-1>", lambda _e: self._toggle_compare(True))
        self.btn_compare.bind("<ButtonRelease-1>", lambda _e: self._toggle_compare(False))

        # 2. 底部固定操作栏
        bottom = tk.Frame(self.root, bg="#1e293b", padx=16, pady=10)
        bottom.pack(fill="x", side="bottom")

        mode_box = tk.Frame(bottom, bg="#1e293b")
        mode_box.pack(side="left")
        tk.Label(mode_box, text="识别策略:", bg="#1e293b", fg="#cbd5e1").pack(side="left", padx=(0, 6))
        self.mode_combo = ttk.Combobox(
            mode_box,
            textvariable=self.detect_mode_label,
            values=list(self.mode_choices.keys()),
            state="readonly",
            width=19,
            style="Dark.TCombobox",
        )
        self.mode_combo.pack(side="left", padx=(0, 10))
        tk.Checkbutton(
            mode_box, text="高灵敏(淡水印)", variable=self.high_sens,
            bg="#1e293b", fg="#f8fafc", selectcolor="#0f172a", activebackground="#1e293b", activeforeground="#38bdf8"
        ).pack(side="left")

        self.btn_save = ttk.Button(bottom, text="保存图片", style="Success.TButton", command=self._save_file, state="disabled")
        self.btn_save.pack(side="right", padx=(8, 0))

        self.btn_run_manual = ttk.Button(bottom, text="擦除当前标记", style="Action.TButton", command=self._run_inpaint_current, state="disabled")
        self.btn_run_manual.pack(side="right", padx=(8, 0))

        self.btn_auto_remove = ttk.Button(bottom, text="一键自动去水印", style="Primary.TButton", command=self._run_auto_remove_all, state="disabled")
        self.btn_auto_remove.pack(side="right")

        # 3. 中间画布区
        canvas_wrap = tk.Frame(self.root, bg="#0b1120", padx=12, pady=10)
        canvas_wrap.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(canvas_wrap, bg="#0b1120", highlightthickness=1, highlightbackground="#334155", cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)

    def _bind_events(self):
        self.canvas.bind("<Configure>", lambda _e: self._render_canvas())
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<ButtonPress-3>", self._on_erase_press)
        self.canvas.bind("<B3-Motion>", self._on_erase_drag)
        self.canvas.bind("<ButtonRelease-3>", self._on_erase_release)
        self.root.bind("<Control-v>", lambda _e: self._paste_clipboard())
        self.root.bind("<Control-V>", lambda _e: self._paste_clipboard())
        self.root.bind("<Control-z>", lambda _e: self._undo())
        self.root.bind("<Control-Z>", lambda _e: self._undo())

    def _safe_ui(self, fn):
        try:
            self.root.after(0, fn)
        except Exception:
            pass

    def _load_models_async(self):
        def det_worker():
            try:
                self.detector = WatermarkDetector()
            except Exception as exc:
                self.detector_error = str(exc)
            finally:
                self.detector_ready_event.set()
                self._safe_ui(self._refresh_ready_status)

        def lama_worker():
            try:
                self.inpainter = LamaInpainter()
            except Exception as exc:
                self.model_error = str(exc)
            finally:
                self.model_ready_event.set()
                self._safe_ui(self._refresh_ready_status)

        threading.Thread(target=det_worker, daemon=True).start()
        threading.Thread(target=lama_worker, daemon=True).start()

    def _refresh_ready_status(self):
        if self.is_busy:
            return
        if self.model_error:
            self.status_var.set(f"修复模型加载失败: {self.model_error}")
            return
        if self.inpainter is not None:
            if self.work_pil is None:
                self.status_var.set("全部模型已就绪 · 请打开或粘贴图片")
            else:
                self.status_var.set("全部模型已就绪 · 默认「仅重复水印(保原文)」")
        elif self.detector is not None and self.work_pil is None:
            self.status_var.set("检测模型就绪（修复模型初始化中，已可打开图片）")

    def _set_image(self, pil_img: Image.Image, path: str = ""):
        rgb = pil_img.convert("RGB")
        self.file_path = path
        self.orig_pil = rgb.copy()
        self.work_pil = rgb
        self.mask_pil = Image.new("L", rgb.size, 0)
        self.pending_deblend_plans = []
        self.pending_extra_lama_mask = None
        self.pending_extra_lama_boxes = []
        self.pending_is_fine_mask = False
        self.undo_history.clear()
        self.btn_save.config(state="normal")
        if not self.is_busy:
            self.btn_detect.config(state="normal")
            self.btn_auto_remove.config(state="normal")
            self.btn_run_manual.config(state="normal")
        w, h = rgb.size
        if self.inpainter is not None:
            self.status_var.set(f"已载入 ({w}×{h}) · 左键涂抹 / 右键擦除红标 · 默认智能去除重复+角标")
        else:
            self.status_var.set(f"已载入 ({w}×{h}) · 可先点「自动识别水印」，修复模型后台加载中")
        self._render_canvas()

    def _open_file(self):
        if self.is_busy:
            return
        path = filedialog.askopenfilename(
            title="选择需要处理的图片",
            filetypes=[("图片文件", "*.png;*.jpg;*.jpeg;*.webp;*.bmp"), ("所有文件", "*.*")],
        )
        if not path:
            return
        try:
            img = Image.open(path)
            self._set_image(img, path)
        except Exception as exc:
            messagebox.showerror("打开失败", f"无法读取该图片文件:\n{exc}")

    def _paste_clipboard(self):
        if self.is_busy:
            return
        try:
            clip = ImageGrab.grabclipboard()
        except Exception:
            clip = None

        if isinstance(clip, Image.Image):
            self._set_image(clip, "")
        elif isinstance(clip, list) and clip:
            first = clip[0]
            if isinstance(first, str) and os.path.isfile(first):
                try:
                    self._set_image(Image.open(first), first)
                    return
                except Exception:
                    pass
            messagebox.showinfo("提示", "剪贴板里没有图片内容。")
        else:
            messagebox.showinfo("提示", "剪贴板里没有图片内容，请先截图或复制图片。")

    def _render_canvas(self):
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 10 or ch < 10:
            return

        self.canvas.delete("all")
        if self.work_pil is None:
            self.canvas.create_text(
                cw // 2,
                ch // 2,
                text="点击此处选择图片，或按 Ctrl + V 粘贴截图\n\n默认「仅重复水印(保原文)」：自动清理平铺/重复文字与图标水印，保留正文与人像",
                fill="#94a3b8",
                font=("Microsoft YaHei UI", 11),
                justify="center",
            )
            return

        base_pil = self.orig_pil if self.show_original else self.work_pil
        iw, ih = base_pil.size
        scale = min((cw - 16) / iw, (ch - 16) / ih)
        scale = max(scale, 0.05)
        dw, dh = max(1, int(iw * scale)), max(1, int(ih * scale))
        ox, oy = (cw - dw) // 2, (ch - dh) // 2

        self.disp_scale = scale
        self.disp_ox = ox
        self.disp_oy = oy
        self.disp_w = dw
        self.disp_h = dh

        disp_img = base_pil.resize((dw, dh), Image.Resampling.LANCZOS)
        if not self.show_original and self.mask_pil is not None:
            mask_small = self.mask_pil.resize((dw, dh), Image.Resampling.NEAREST)
            mask_arr = np.array(mask_small)
            if np.any(mask_arr > 0):
                disp_arr = np.array(disp_img, dtype=np.float32)
                hit = mask_arr > 0
                disp_arr[hit, 0] = disp_arr[hit, 0] * 0.45 + 244 * 0.55
                disp_arr[hit, 1] = disp_arr[hit, 1] * 0.45 + 63 * 0.55
                disp_arr[hit, 2] = disp_arr[hit, 2] * 0.45 + 94 * 0.55
                disp_img = Image.fromarray(np.clip(disp_arr, 0, 255).astype(np.uint8))

        self.disp_photo = ImageTk.PhotoImage(disp_img)
        self.canvas.create_image(ox, oy, anchor="nw", image=self.disp_photo)

    def _canvas_to_img(self, cx: int, cy: int):
        ix = (cx - self.disp_ox) / self.disp_scale
        iy = (cy - self.disp_oy) / self.disp_scale
        return ix, iy

    def _draw_mask_segment(self, p0, p1, fill_val: int = 255):
        if self.mask_pil is None:
            return
        draw = ImageDraw.Draw(self.mask_pil)
        radius = max(2, int((self.brush_size.get() / self.disp_scale) / 2))
        x0, y0 = p0
        x1, y1 = p1
        draw.line([(x0, y0), (x1, y1)], fill=fill_val, width=radius * 2)
        draw.ellipse([x1 - radius, y1 - radius, x1 + radius, y1 + radius], fill=fill_val)

    def _on_erase_press(self, event):
        if self.work_pil is None or self.is_busy or self.show_original:
            return
        self.undo_history.append((self.work_pil.copy(), self.mask_pil.copy()))
        if len(self.undo_history) > 20:
            self.undo_history.pop(0)
        pt = self._canvas_to_img(event.x, event.y)
        self.erase_last_pt = pt
        self._draw_mask_segment(pt, pt, fill_val=0)
        self._render_canvas()

    def _on_erase_drag(self, event):
        if self.is_busy or self.show_original or self.erase_last_pt is None:
            return
        pt = self._canvas_to_img(event.x, event.y)
        self._draw_mask_segment(self.erase_last_pt, pt, fill_val=0)
        self.erase_last_pt = pt
        self._render_canvas()

    def _on_erase_release(self, _event):
        if self.erase_last_pt is not None:
            self.erase_last_pt = None
            self._render_canvas()

    def _on_press(self, event):
        if self.work_pil is None:
            self._open_file()
            return
        if self.is_busy or self.show_original:
            return
        self.undo_history.append((self.work_pil.copy(), self.mask_pil.copy()))
        if len(self.undo_history) > 20:
            self.undo_history.pop(0)

        if self.tool_mode.get() == "rect":
            self.rect_start = (event.x, event.y)
            self.rect_preview_id = self.canvas.create_rectangle(
                event.x, event.y, event.x, event.y,
                outline="#f43f5e", width=2, dash=(4, 2)
            )
            return

        pt = self._canvas_to_img(event.x, event.y)
        self.last_pt = pt
        self._draw_mask_segment(pt, pt)
        self._draw_preview_dot(event.x, event.y)

    def _on_drag(self, event):
        if self.is_busy or self.show_original:
            return
        if self.tool_mode.get() == "rect" and self.rect_start is not None:
            x0, y0 = self.rect_start
            if self.rect_preview_id is not None:
                self.canvas.coords(self.rect_preview_id, x0, y0, event.x, event.y)
            return

        if self.last_pt is None:
            return
        pt = self._canvas_to_img(event.x, event.y)
        self._draw_mask_segment(self.last_pt, pt)
        self._draw_preview_line(
            self.last_pt[0] * self.disp_scale + self.disp_ox,
            self.last_pt[1] * self.disp_scale + self.disp_oy,
            event.x,
            event.y,
        )
        self.last_pt = pt

    def _on_release(self, event):
        if self.tool_mode.get() == "rect" and self.rect_start is not None:
            x0, y0 = self.rect_start
            self.rect_start = None
            self.rect_preview_id = None
            p0 = self._canvas_to_img(x0, y0)
            p1 = self._canvas_to_img(event.x, event.y)
            rx0, rx1 = min(p0[0], p1[0]), max(p0[0], p1[0])
            ry0, ry1 = min(p0[1], p1[1]), max(p0[1], p1[1])
            if (rx1 - rx0) >= 2 and (ry1 - ry0) >= 2 and self.mask_pil is not None:
                ImageDraw.Draw(self.mask_pil).rectangle([rx0, ry0, rx1, ry1], fill=255)
            self._render_canvas()
            return

        if self.last_pt is not None:
            self.last_pt = None
            self._render_canvas()

    def _draw_preview_dot(self, cx, cy):
        r = max(2, self.brush_size.get() // 2)
        self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill="#f43f5e", outline="")

    def _draw_preview_line(self, x0, y0, x1, y1):
        w = max(4, self.brush_size.get())
        self.canvas.create_line(x0, y0, x1, y1, fill="#f43f5e", width=w, capstyle="round", joinstyle="round")

    def _undo(self):
        if self.is_busy or not self.undo_history:
            return
        prev_work, prev_mask = self.undo_history.pop()
        self.work_pil = prev_work
        self.mask_pil = prev_mask
        self.pending_deblend_plans = []
        self.pending_extra_lama_mask = None
        self.pending_extra_lama_boxes = []
        self.pending_is_fine_mask = False
        self._render_canvas()

    def _clear_mask(self):
        if self.is_busy or self.work_pil is None:
            return
        self.undo_history.append((self.work_pil.copy(), self.mask_pil.copy()))
        self.mask_pil = Image.new("L", self.work_pil.size, 0)
        self.pending_deblend_plans = []
        self.pending_extra_lama_mask = None
        self.pending_extra_lama_boxes = []
        self.pending_is_fine_mask = False
        self._render_canvas()

    def _toggle_compare(self, show_orig: bool):
        if self.orig_pil is None:
            return
        self.show_original = show_orig
        self._render_canvas()

    def _set_busy(self, busy: bool):
        self.is_busy = busy
        state = "disabled" if busy else "normal"
        self.btn_detect.config(state=state)
        self.btn_auto_remove.config(state=state)
        self.btn_run_manual.config(state=state)
        self.btn_save.config(state=state)

    def _get_detect_params(self):
        mode = self.mode_choices.get(self.detect_mode_label.get(), "repeat")
        sens = "high" if self.high_sens.get() else "standard"
        return mode, sens

    def _run_auto_detect(self):
        """智能识别水印并展示红色标记区域（默认仅识别重复水印并保护原文）"""
        if self.is_busy or self.work_pil is None:
            return
        self.undo_history.append((self.work_pil.copy(), self.mask_pil.copy()))
        img_arr = np.array(self.work_pil, dtype=np.uint8)
        existing_mask = np.array(self.mask_pil, dtype=np.uint8)
        mode, sens = self._get_detect_params()

        self._set_busy(True)
        self.status_var.set("正在分析重复特征并识别水印...")

        def worker():
            try:
                self.detector_ready_event.wait()
                if self.detector is None:
                    raise RuntimeError(self.detector_error or "水印检测模型未能加载")
                det_mask, _boxes, meta = self.detector.detect_smart(img_arr, mode=mode, sensitivity=sens)
                combined = np.maximum(existing_mask, det_mask)
                self._safe_ui(lambda: self._on_detect_done(combined, meta))
            except Exception as exc:
                self._safe_ui(lambda e=exc: self._on_task_error("识别失败", e))

        threading.Thread(target=worker, daemon=True).start()

    def _on_detect_done(self, combined_mask: np.ndarray, meta: dict):
        self.mask_pil = Image.fromarray(combined_mask, mode="L")
        self.pending_deblend_plans = meta.get("deblend_plans", [])
        self.pending_extra_lama_mask = meta.get("extra_lama_mask", None)
        self.pending_extra_lama_boxes = meta.get("extra_lama_boxes", [])
        self.pending_auto_mask = combined_mask.copy()
        self.pending_is_fine_mask = bool(meta.get("is_fine_mask", False))
        self._set_busy(False)
        self._render_canvas()
        cnt = meta.get("confirmed", 0)
        filt = meta.get("filtered_non_repeat", 0)
        if cnt > 0:
            guard_note = f"（已保护 {filt} 处非重复原文）" if filt > 0 else ""
            self.status_var.set(f"已识别到 {cnt} 处水印{guard_note} · 可右键擦除误标后点「擦除当前标记」")
        else:
            self.status_var.set(f"未检测到水印（已保护 {filt} 处非重复文字）· 可换策略或手动涂抹")

    def _run_auto_remove_all(self):
        """一键自动识别水印：半透明重复水印走闭环亚像素无损反混合剥离，边角/不透明/单处水印二次校验后走高清 LaMa"""
        if self.is_busy or self.work_pil is None:
            return
        self.undo_history.append((self.work_pil.copy(), self.mask_pil.copy()))
        img_arr = np.array(self.work_pil, dtype=np.uint8)
        existing_mask = np.array(self.mask_pil, dtype=np.uint8)
        mode, sens = self._get_detect_params()

        self._set_busy(True)
        self.status_var.set("步骤 1/2：正在分析重复水印晶格与边角标志...")

        def worker():
            try:
                self.detector_ready_event.wait()
                if self.detector is None:
                    raise RuntimeError(self.detector_error or "水印检测模型未能加载")
                det_mask, _boxes, meta = self.detector.detect_smart(img_arr, mode=mode, sensitivity=sens)
                has_auto = np.any(det_mask > 0) or bool(meta.get("deblend_plans"))
                if not has_auto and not np.any(existing_mask > 0):
                    self._safe_ui(lambda m=meta: self._on_auto_none_found(m, mode))
                    return

                cnt = meta.get("confirmed", 0)
                plans = meta.get("deblend_plans", [])
                extra_boxes = meta.get("extra_lama_boxes", [])
                extra_arr = meta.get("extra_lama_mask", None)
                if plans:
                    self._safe_ui(lambda n=cnt: self.status_var.set(f"步骤 2/2：正在闭环反混合剥离 {n} 处水印并保护原文..."))
                    cur_img, fallback_mask = apply_subpixel_deblend_plans(img_arr, plans)
                    if extra_boxes:
                        post_extra = build_post_deblend_lama_mask(cur_img, img_arr, extra_boxes)
                    else:
                        post_extra = extra_arr if extra_arr is not None else np.zeros_like(fallback_mask)
                    has_extra = bool(np.any(post_extra > 0))
                    lama_mask = np.maximum(existing_mask, np.maximum(post_extra, fallback_mask))
                    use_fine = (not np.any(existing_mask > 0))
                else:
                    cur_img = img_arr
                    if extra_boxes:
                        post_extra = build_post_deblend_lama_mask(cur_img, img_arr, extra_boxes)
                    else:
                        post_extra = det_mask
                    lama_mask = np.maximum(existing_mask, post_extra)
                    use_fine = bool(meta.get("is_fine_mask", False)) and not np.any(existing_mask > 0)

                if np.any(lama_mask > 0):
                    self._safe_ui(lambda: self.status_var.set("步骤 2/2：正在高清修复边角标志/不透明或手动区域..."))
                    if self.inpainter is None:
                        self._safe_ui(lambda: self.status_var.set("正在等待修复模型加载完成，随后自动擦除..."))
                        self.model_ready_event.wait()
                    if self.inpainter is None:
                        raise RuntimeError(self.model_error or "修复模型未能加载")

                    def on_prog(done, total):
                        if total > 1:
                            self._safe_ui(lambda d=done, t=total: self.status_var.set(f"步骤 2/2：正在修复区域 {d}/{t}..."))

                    out_arr = self.inpainter.inpaint(cur_img, lama_mask, progress_cb=on_prog, fine_mask=use_fine)
                else:
                    out_arr = cur_img

                out_pil = Image.fromarray(out_arr)
                self._safe_ui(lambda p=out_pil, m=meta: self._on_inpaint_done(p, m))
            except Exception as exc:
                self._safe_ui(lambda e=exc: self._on_task_error("处理失败", e))

        threading.Thread(target=worker, daemon=True).start()

    def _on_auto_none_found(self, meta: dict, mode: str):
        self._set_busy(False)
        filt = meta.get("filtered_non_repeat", 0)
        if mode == "repeat":
            self.status_var.set(f"未发现重复水印（已自动保护 {filt} 处非重复文字）")
            messagebox.showinfo(
                "未发现重复水印",
                f"当前图片未检测到重复出现的文字或图标水印（已自动保护 {filt} 处原图独立文字）。\n\n"
                "如果水印只在边角或全图仅有一处：\n"
                "1. 可在左下角切换为「重复 + 边角标志」或「全图检测(无正文图)」后再试；\n"
                "2. 或者直接用鼠标画笔/框选涂抹水印后，点击「擦除当前标记」。",
            )
        else:
            self.status_var.set("未检测到明显水印 · 可勾选「高灵敏(淡水印)」或手动涂抹")
            messagebox.showinfo("未识别到水印", "当前图片未检测到明显水印。\n\n可勾选左下角「高灵敏(淡水印)」再试，或直接用鼠标画笔涂抹。")

    def _run_inpaint_current(self):
        """擦除当前标记区域：如有预识别的重复水印计划则优先无损反混合，补涂或角标交给 LaMa"""
        if self.is_busy or self.work_pil is None:
            return
        mask_arr = np.array(self.mask_pil)
        if not np.any(mask_arr > 0):
            messagebox.showinfo("提示", "当前没有标记区域，请先点击「自动识别水印」或用鼠标涂抹。")
            return

        self.undo_history.append((self.work_pil.copy(), self.mask_pil.copy()))
        img_arr = np.array(self.work_pil, dtype=np.uint8)
        plans = list(self.pending_deblend_plans)
        extra_lama = self.pending_extra_lama_mask
        extra_boxes = list(self.pending_extra_lama_boxes)
        auto_mask = self.pending_auto_mask
        use_fine = bool(self.pending_is_fine_mask)

        self._set_busy(True)
        self.status_var.set("正在擦除标记区域...")

        def worker():
            try:
                if plans and auto_mask is not None:
                    self._safe_ui(lambda: self.status_var.set("正在闭环反混合剥离重复水印并保护原文..."))
                    cur_img, fallback_mask = apply_subpixel_deblend_plans(img_arr, plans)
                    manual_added = np.where((mask_arr > 0) & (auto_mask == 0), 255, 0).astype(np.uint8)
                    if extra_boxes:
                        # 仅保留用户未用右键擦除掉的自动角标框
                        kept_extra = [b for b in extra_boxes if np.any(mask_arr[b[1]:b[3], b[0]:b[2]] > 0)]
                        post_extra = build_post_deblend_lama_mask(cur_img, img_arr, kept_extra)
                        post_extra = np.where(mask_arr > 0, post_extra, 0).astype(np.uint8)
                    else:
                        post_extra = np.where((mask_arr > 0) & (extra_lama > 0), 255, 0).astype(np.uint8) if extra_lama is not None else np.zeros_like(mask_arr)
                    lama_mask = np.maximum(post_extra, np.maximum(fallback_mask, manual_added))
                    use_fine_eff = not np.any(manual_added > 0)
                else:
                    cur_img = img_arr
                    lama_mask = mask_arr
                    use_fine_eff = use_fine

                if np.any(lama_mask > 0):
                    if self.inpainter is None:
                        self._safe_ui(lambda: self.status_var.set("正在等待修复模型加载完成，随后自动开始..."))
                        self.model_ready_event.wait()
                    if self.inpainter is None:
                        raise RuntimeError(self.model_error or "修复模型未能加载")

                    def on_prog(done, total):
                        if total > 1:
                            self._safe_ui(lambda d=done, t=total: self.status_var.set(f"正在处理区域 {d}/{t}..."))

                    out_arr = self.inpainter.inpaint(cur_img, lama_mask, progress_cb=on_prog, fine_mask=use_fine_eff)
                else:
                    out_arr = cur_img

                out_pil = Image.fromarray(out_arr)
                self._safe_ui(lambda p=out_pil: self._on_inpaint_done(p, None))
            except Exception as exc:
                self._safe_ui(lambda e=exc: self._on_task_error("处理失败", e))

        threading.Thread(target=worker, daemon=True).start()

    def _on_inpaint_done(self, out_pil: Image.Image, meta):
        self.work_pil = out_pil
        self.mask_pil = Image.new("L", out_pil.size, 0)
        self.pending_deblend_plans = []
        self.pending_extra_lama_mask = None
        self.pending_extra_lama_boxes = []
        self.pending_auto_mask = None
        self.pending_is_fine_mask = False
        self._set_busy(False)
        if meta is not None:
            cnt = meta.get("confirmed", 0)
            filt = meta.get("filtered_non_repeat", 0)
            guard_note = f"，已保护 {filt} 处原文" if filt > 0 else ""
            self.status_var.set(f"已完成：自动擦除 {cnt} 处水印{guard_note} · 误删可按 Ctrl+Z 撤销")
        else:
            self.status_var.set("擦除完成 · 若有残留可继续微调，满意后点「保存图片」")
        self._render_canvas()

    def _on_task_error(self, title: str, exc: Exception):
        self._set_busy(False)
        self.status_var.set(title)
        messagebox.showerror(title, f"{title}:\n{exc}")

    def _save_file(self):
        if self.work_pil is None or self.is_busy:
            return
        stem = os.path.splitext(os.path.basename(self.file_path))[0] if self.file_path else "cleaned_image"
        save_path = filedialog.asksaveasfilename(
            title="保存去水印后的图片",
            initialfile=f"{stem}_clean.png",
            defaultextension=".png",
            filetypes=[("PNG 无损图片", "*.png"), ("JPEG 图片", "*.jpg;*.jpeg"), ("WebP 图片", "*.webp")],
        )
        if not save_path:
            return
        try:
            ext = os.path.splitext(save_path)[1].lower()
            if ext in (".jpg", ".jpeg", ".webp"):
                self.work_pil.save(save_path, quality=95)
            else:
                self.work_pil.save(save_path)
            self.status_var.set(f"已保存至 {os.path.basename(save_path)}")
        except Exception as exc:
            messagebox.showerror("保存失败", f"无法保存文件:\n{exc}")


if __name__ == "__main__":
    root = tk.Tk()
    app = WatermarkRemoverApp(root)
    root.mainloop()
