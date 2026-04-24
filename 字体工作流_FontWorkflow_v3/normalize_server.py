"""
字体图片统一粗细/大小 本地服务
用法: python3 normalize_server.py
然后浏览器打开: http://localhost:8765
"""

import http.server
import socketserver
import json
import os
import io
import math
import zipfile
import base64
import traceback
import threading
import time
import uuid
import tempfile

import cv2
import numpy as np

PORT = 8767
CANVAS = 512
MIN_AREA = 10

# 思源字体参考 bbox 字典：{stem: (ref_w, ref_h)}
# stem = 文件名去掉扩展名，如 "手" "言"
REF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       '..', 'SourceHan_PNG_Standard')
_ref_bbox: dict = {}

def _load_ref_bboxes():
    """启动时扫描思源参考目录，建立 {stem: (w, h)} 字典"""
    global _ref_bbox
    ref_dir = os.path.normpath(REF_DIR)
    if not os.path.isdir(ref_dir):
        print(f'  [参考] 未找到思源参考目录: {ref_dir}')
        return
    count = 0
    for fname in os.listdir(ref_dir):
        if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        stem = os.path.splitext(fname)[0]
        path = os.path.join(ref_dir, fname)
        try:
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            _, mask = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY_INV)
            pts = cv2.findNonZero(mask)
            if pts is None:
                continue
            x, y, w, h = cv2.boundingRect(pts)
            if w > 0 and h > 0:
                _ref_bbox[stem] = (w, h)
                count += 1
        except Exception:
            pass
    print(f'  [参考] 加载思源参考字体 {count} 个字的 bbox')

# ────────────── 核心图像算法 ──────────────

def clean(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA:
            out[labels == i] = 255
    return out

def read_mask_from_bytes(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    _, mask = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY_INV)
    return clean(mask)

def bbox(mask):
    c = cv2.findNonZero(mask)
    return cv2.boundingRect(c) if c is not None else None

def calc_thickness(mask):
    if cv2.countNonZero(mask) == 0:
        return 0.0
    return cv2.mean(cv2.distanceTransform(mask, cv2.DIST_L2, 5), mask=mask)[0] * 2

def adjust(mask, delta):
    if abs(delta) < 0.02:
        return mask
    if delta < 0:
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        return clean((dist > -delta).astype(np.uint8) * 255)
    bg = cv2.bitwise_not(mask)
    dist = cv2.distanceTransform(bg, cv2.DIST_L2, 5)
    out = mask.copy()
    out[dist <= delta] = 255
    return clean(out)

def recenter(mask, offset_x=0, offset_y=0):
    """水平/垂直居中，支持全局偏移（正值=右/下，负值=左/上）"""
    b = bbox(mask)
    if not b:
        return mask
    x, y, w, h = b
    crop = mask[y:y+h, x:x+w]
    c = np.zeros((CANVAS, CANVAS), dtype=np.uint8)
    ox = max(0, min((CANVAS - w) // 2 + int(offset_x), CANVAS - w))
    oy = max(0, min((CANVAS - h) // 2 + int(offset_y), CANVAS - h))
    c[oy:oy+h, ox:ox+w] = crop
    return c

def normalize_one(raw_bytes: bytes, target_t: float, target_ink: float, target_max: float,
                  use_t: bool = True, use_m: bool = True, offset_x: int = 0, offset_y: int = 0,
                  ref_w: int = 0, ref_h: int = 0):
    """处理单张图，返回 png bytes 或 None
    ref_w/ref_h: 思源参考字体的 bbox 尺寸，若传入则按参考比例缩放，否则用 target_max
    """
    arr = np.frombuffer(raw_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    # Step0: 洗白+二值化
    _, thresh = cv2.threshold(img, 160, 255, cv2.THRESH_BINARY_INV)
    thresh[:2, :] = 0; thresh[-2:, :] = 0
    thresh[:, :2] = 0; thresh[:, -2:] = 0
    m = clean(thresh)
    b = bbox(m)
    if b is None:
        return None

    # 大小归一：按参考字的面积比例缩放，让视觉面积统一
    x, y, w, h = b
    if use_m:
        if ref_w > 0 and ref_h > 0:
            # 有思源参考：按面积比例缩放
            # ref_area = ref_w × ref_h，cur_area = w × h
            # scale = sqrt(ref_area / cur_area)
            ref_area = float(ref_w * ref_h)
            cur_area = float(w * h)
            scale = math.sqrt(ref_area / max(cur_area, 1))
        else:
            # 无参考：sqrt(w*h) 对齐 target_max
            scale = float(target_max) / math.sqrt(max(w * h, 1))
        scale = float(np.clip(scale, 0.1, 5.0))
    else:
        # 不做大小归一：超出 65% 则缩，否则保持原样
        scale = min(float(CANVAS * 0.65) / max(max(w, h), 1), 1.0)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(m[y:y+h, x:x+w], (nw, nh),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    _, resized = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)
    canvas = np.zeros((CANVAS, CANVAS), dtype=np.uint8)
    canvas[(CANVAS-nh)//2:(CANVAS-nh)//2+nh, (CANVAS-nw)//2:(CANVAS-nw)//2+nw] = resized
    m = clean(canvas)

    # Step2: 4轮粗细拉平（仅当 use_t=True）
    if use_t:
        for _ in range(4):
            best = m.copy()
            best_diff = abs(calc_thickness(m) - target_t)
            cur = m.copy()
            for __ in range(20):
                t = calc_thickness(cur)
                if t <= 0: break
                diff = target_t - t
                if abs(diff) <= 0.08:
                    best = cur.copy(); break
                step = float(np.clip(diff / 2.2, -1.15, 1.15))
                nxt = clean(adjust(cur, step))
                nd = abs(calc_thickness(nxt) - target_t)
                if nd < best_diff:
                    best = nxt.copy(); best_diff = nd
                cur = nxt
            m = best

    # Step3: 定向修正偏差>0.5（仅当 use_t=True）
    if use_t:
        t = calc_thickness(m)
        if abs(t - target_t) > 0.5:
            best = m.copy(); best_diff = abs(t - target_t)
            cur = m.copy()
            for _ in range(22):
                ct = calc_thickness(cur)
                if ct <= 0: break
                diff = target_t - ct
                if abs(diff) <= 0.08:
                    best = cur.copy(); break
                step = float(np.clip(diff / 2.0, -0.95, 0.95))
                nxt = clean(adjust(cur, step))
                nd = abs(calc_thickness(nxt) - target_t)
                if nd < best_diff:
                    best = nxt.copy(); best_diff = nd
                cur = nxt
            m = best

    out = cv2.bitwise_not(recenter(m, offset_x, offset_y))
    _, buf = cv2.imencode('.png', out)
    return buf.tobytes()


def analyze_batch(images: dict):
    ts, inks, maxsides = [], [], []
    for name, data in images.items():
        try:
            mask = read_mask_from_bytes(data)
            if mask is None: continue
            b = bbox(mask)
            if b is None: continue
            x, y, w, h = b
            t = calc_thickness(mask)
            if t > 0:
                ts.append(t)
                inks.append(int(np.count_nonzero(mask)))
                maxsides.append(math.sqrt(max(w * h, 1)))
        except Exception:
            pass
    if not ts:
        return None
    return {
        "count": len(ts),
        "target_t": float(np.mean(ts)),
        "target_t_std": float(np.std(ts)),
        "target_ink": float(np.median(inks)),
        "target_max": float(np.median(maxsides)),
    }


# ────────────── 异步任务管理 ──────────────

# 任务状态: {job_id: {total, done, errors, zip_path, status}}
_jobs = {}
_jobs_lock = threading.Lock()

# 最近一次完成的任务 ID（供旧 /download 接口兼容）
_last_job_id = None


def _worker(args):
    """多进程 worker，处理单张图"""
    fname, raw, target_t, target_ink, target_max, use_t, use_m, offset_x, offset_y, ref_w, ref_h = args
    try:
        out = normalize_one(raw, target_t, target_ink, target_max, use_t, use_m, offset_x, offset_y, ref_w, ref_h)
        return fname, out
    except Exception as e:
        return fname, None


def _process_job(job_id: str, items: list, target_t: float, target_ink: float, target_max: float,
                 use_t: bool = True, use_m: bool = True, offset_x: int = 0, offset_y: int = 0):
    """后台线程：多进程并行处理，写入临时 ZIP"""
    import multiprocessing
    global _last_job_id
    total = len(items)
    tmp_zip = tempfile.NamedTemporaryFile(suffix='.zip', delete=False)
    tmp_zip.close()

    with _jobs_lock:
        _jobs[job_id].update({'total': total, 'done': 0, 'errors': 0,
                               'zip_path': tmp_zip.name, 'status': 'running'})

    try:
        cpu = max(1, multiprocessing.cpu_count() - 1)
        def _get_ref(fname):
            stem = os.path.splitext(fname)[0]
            rw, rh = _ref_bbox.get(stem, (0, 0))
            return rw, rh

        args_list = [(fname, raw, target_t, target_ink, target_max, use_t, use_m, offset_x, offset_y,
                      *_get_ref(fname))
                     for fname, raw in items]

        print(f'  任务 {job_id} 启动，{total} 张，使用 {cpu} 个进程')
        with multiprocessing.Pool(processes=cpu) as pool:
            done_count = 0
            with zipfile.ZipFile(tmp_zip.name, 'w', zipfile.ZIP_DEFLATED) as zf:
                for fname, out_bytes in pool.imap_unordered(_worker, args_list, chunksize=8):
                    if out_bytes:
                        zf.writestr(fname, out_bytes)
                    else:
                        with _jobs_lock:
                            _jobs[job_id]['errors'] += 1
                    done_count += 1
                    with _jobs_lock:
                        _jobs[job_id]['done'] = done_count

        with _jobs_lock:
            _jobs[job_id]['status'] = 'done'
        _last_job_id = job_id
        print(f'  任务 {job_id} 完成，共 {total} 张')
    except Exception as e:
        print(f'  任务 {job_id} 失败: {e}')
        with _jobs_lock:
            _jobs[job_id]['status'] = 'error'
            _jobs[job_id]['error_msg'] = str(e)


# ────────────── multipart 解析 ──────────────

def _decode_param(raw: bytes) -> str:
    if not raw:
        return ''
    if isinstance(raw, str):
        try:
            return raw.encode('latin-1').decode('utf-8')
        except Exception:
            return raw
    try:
        return raw.decode('utf-8')
    except Exception:
        return raw.decode('latin-1', errors='replace')


def parse_multipart_form(body: bytes, content_type: str):
    boundary = None
    for seg in content_type.split(';'):
        seg = seg.strip()
        if seg.lower().startswith('boundary='):
            boundary = seg[len('boundary='):].strip('"\'')
            break
    if not boundary:
        return {}, {}

    png_files = {}
    fields = {}
    delimiter = ('--' + boundary).encode()

    parts = body.split(delimiter)
    for part in parts:
        if not part or part in (b'', b'--\r\n', b'--'):
            continue
        if part.startswith(b'--'):
            continue
        if part.startswith(b'\r\n'):
            part = part[2:]
        sep = part.find(b'\r\n\r\n')
        if sep == -1:
            continue
        header_raw = part[:sep]
        content = part[sep + 4:]
        if content.endswith(b'\r\n'):
            content = content[:-2]

        fname = None
        field_name = None
        for line in header_raw.split(b'\r\n'):
            if not line.lower().startswith(b'content-disposition'):
                continue
            segs = line.split(b';')
            for s in segs:
                s = s.strip()
                if s.lower().startswith(b'filename*='):
                    val = s[len(b'filename*='):].strip(b'"\'')
                    try:
                        from urllib.parse import unquote
                        charset, _, encoded = val.partition(b"''")
                        fname = unquote(encoded.decode('ascii'), encoding=charset.decode('ascii'))
                    except Exception:
                        fname = _decode_param(val)
                elif s.lower().startswith(b'filename=') and fname is None:
                    val = s[len(b'filename='):].strip(b'"\'')
                    fname = _decode_param(val)
                elif s.lower().startswith(b'name=') and field_name is None:
                    val = s[len(b'name='):].strip(b'"\'')
                    field_name = _decode_param(val)

        if not content:
            continue

        file_exts = ('.png', '.jpg', '.jpeg', '.zip')
        if fname and any(fname.lower().endswith(e) for e in file_exts):
            png_files[fname] = content
        elif field_name:
            if any(field_name.lower().endswith(e) for e in file_exts):
                png_files[field_name] = content
            else:
                try:
                    fields[field_name] = content.decode('utf-8').strip()
                except Exception:
                    fields[field_name] = content.decode('latin-1', errors='replace').strip()

    return png_files, fields


# ────────────── HTTP 服务 ──────────────

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        print(f"[{self.command}] {self.path}")

    def send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, code, data: bytes, content_type: str, filename: str = None):
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Cache-Control', 'no-store')
        if filename:
            self.send_header('Content-Disposition',
                             f"attachment; filename=\"normalized.zip\"")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'POST, GET, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def do_GET(self):
        if self.path in ('/', '/index.html'):
            html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'normalize_ui.html')
            with open(html_path, 'rb') as f:
                body = f.read()
            self.send_bytes(200, body, 'text/html; charset=utf-8')

        elif self.path.startswith('/progress'):
            # /progress?job=xxx
            job_id = self.path.split('job=')[-1] if 'job=' in self.path else ''
            with _jobs_lock:
                job = _jobs.get(job_id)
            if not job:
                self.send_json(404, {'error': 'job not found'})
                return
            self.send_json(200, {
                'status': job.get('status', 'pending'),
                'total':  job.get('total', 0),
                'done':   job.get('done', 0),
                'errors': job.get('errors', 0),
            })

        elif self.path.startswith('/results'):
            # /results?job=xxx&offset=0&limit=100
            from urllib.parse import urlparse, parse_qs
            qs = parse_qs(urlparse(self.path).query)
            job_id = (qs.get('job') or [''])[0]
            offset = int((qs.get('offset') or ['0'])[0])
            limit = int((qs.get('limit') or ['100'])[0])
            with _jobs_lock:
                job = _jobs.get(job_id) if job_id else None
            if not job or job.get('status') != 'done':
                self.send_json(404, {'error': '结果不存在或尚未完成'})
                return
            zip_path = job['zip_path']
            items = []
            with zipfile.ZipFile(zip_path, 'r') as zf:
                names = [n for n in zf.namelist() if n.lower().endswith('.png')]
                batch = names[offset:offset+limit]
                for name in batch:
                    items.append({
                        'name': os.path.basename(name),
                        'b64': base64.b64encode(zf.read(name)).decode('ascii')
                    })
            self.send_json(200, {
                'items': items,
                'offset': offset,
                'limit': limit,
                'count': len(items),
                'has_more': offset + len(items) < len(names),
                'total': len(names),
            })

        elif self.path.startswith('/download'):
            # /download?job=xxx 或 /download（兼容旧版）
            if 'job=' in self.path:
                job_id = self.path.split('job=')[-1]
            else:
                job_id = _last_job_id
            with _jobs_lock:
                job = _jobs.get(job_id) if job_id else None
            if not job or job.get('status') != 'done':
                self.send_json(404, {'error': '没有可下载的结果，请先处理'})
                return
            zip_path = job['zip_path']
            with open(zip_path, 'rb') as f:
                data = f.read()
            self.send_bytes(200, data, 'application/zip', 'normalized.zip')

        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        try:
            length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(length)
            ct = self.headers.get('Content-Type', '')

            # ── /unzip ──
            if self.path == '/unzip':
                all_files, _ = parse_multipart_form(body, ct)
                out_files = []
                for fname, data in all_files.items():
                    if not fname.lower().endswith('.zip'):
                        continue
                    try:
                        buf = io.BytesIO(data)
                        with zipfile.ZipFile(buf, 'r') as zf:
                            for zname in zf.namelist():
                                if any(zname.lower().endswith(e) for e in ('.png', '.jpg', '.jpeg')):
                                    img_data = zf.read(zname)
                                    basename = os.path.basename(zname)
                                    out_files.append({
                                        'name': basename,
                                        'b64': base64.b64encode(img_data).decode('ascii')
                                    })
                    except Exception as ze:
                        print(f'  unzip {fname} 失败: {ze}')
                self.send_json(200, {'files': out_files})
                return

            # ── 其他接口需要图片 ──
            png_files, fields = parse_multipart_form(body, ct)
            img_exts = ('.png', '.jpg', '.jpeg')
            png_files = {k: v for k, v in png_files.items()
                         if any(k.lower().endswith(e) for e in img_exts)}
            print(f'  解析: {len(png_files)} 张图, fields={list(fields.keys())}')

            if not png_files:
                self.send_json(400, {'error': f'未找到图片文件（body={len(body)}bytes）'})
                return

            if self.path == '/preview':
                # 同步处理最多 9 张，直接返回 base64 供前端预览
                target_t   = float(fields.get('target_t',   '12.0'))
                target_ink = float(fields.get('target_ink', '26000'))
                target_max = float(fields.get('target_max', '279'))
                use_t      = fields.get('use_t', '1') == '1'
                use_m      = fields.get('use_m', '1') == '1'
                offset_x   = int(fields.get('offset_x', '0'))
                offset_y   = int(fields.get('offset_y', '0'))
                items = list(png_files.items())[:9]
                results_b64 = {}
                for fname, raw in items:
                    try:
                        stem = os.path.splitext(fname)[0]
                        rw, rh = _ref_bbox.get(stem, (0, 0))
                        out_bytes = normalize_one(raw, target_t, target_ink, target_max,
                                                  use_t, use_m, offset_x, offset_y, rw, rh)
                        if out_bytes:
                            results_b64[fname] = base64.b64encode(out_bytes).decode('ascii')
                    except Exception as e:
                        print(f'  preview {fname} 失败: {e}')
                self.send_json(200, {'results': results_b64, 'count': len(results_b64)})

            elif self.path == '/analyze':
                stats = analyze_batch(png_files)
                self.send_json(200 if stats else 500,
                               stats if stats else {'error': '分析失败'})

            elif self.path == '/process':
                target_t   = float(fields.get('target_t',   '12.0'))
                target_ink = float(fields.get('target_ink', '26000'))
                target_max = float(fields.get('target_max', '279'))
                use_t      = fields.get('use_t', '1') == '1'
                use_m      = fields.get('use_m', '1') == '1'
                offset_x   = int(fields.get('offset_x', '0'))
                offset_y   = int(fields.get('offset_y', '0'))

                job_id = str(uuid.uuid4())
                items  = list(png_files.items())
                with _jobs_lock:
                    _jobs[job_id] = {'status': 'pending', 'total': len(items),
                                     'done': 0, 'errors': 0, 'zip_path': ''}

                t = threading.Thread(
                    target=_process_job,
                    args=(job_id, items, target_t, target_ink, target_max, use_t, use_m, offset_x, offset_y),
                    daemon=True
                )
                t.start()
                print(f'  任务 {job_id} 已启动，{len(items)} 张')
                self.send_json(200, {'job': job_id, 'total': len(items)})

            elif self.path == '/adjust':
                delta_t = float(fields.get('delta_t', '0'))
                delta_s = float(fields.get('delta_s', '0'))
                print(f'  /adjust: delta_t={delta_t}, delta_s={delta_s}')

                out_b64 = {}
                for fname, raw in png_files.items():
                    try:
                        arr = np.frombuffer(raw, np.uint8)
                        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
                        if img is None:
                            continue
                        _, mask = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)
                        mask = clean(mask)

                        if abs(delta_t) >= 0.05:
                            mask = adjust(mask, delta_t)

                        if abs(delta_s) >= 1:
                            b = bbox(mask)
                            if b:
                                x, y, w, h = b
                                cur_max = max(w, h)
                                if cur_max > 0:
                                    scale = float(np.clip((cur_max + delta_s) / cur_max, 0.5, 1.8))
                                    print(f'    {fname}: cur_max={cur_max}, delta_s={delta_s}, scale={scale:.3f}')
                                    crop = mask[y:y+h, x:x+w]
                                    nw = max(1, int(round(w * scale)))
                                    nh = max(1, int(round(h * scale)))
                                    resized = cv2.resize(crop, (nw, nh),
                                        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
                                    _, resized = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)
                                    resized = clean(resized)
                                    canvas = np.zeros((CANVAS, CANVAS), dtype=np.uint8)
                                    oy = max(0, (CANVAS - nh) // 2)
                                    ox = max(0, (CANVAS - nw) // 2)
                                    canvas[oy:oy+nh, ox:ox+nw] = resized[:CANVAS-oy, :CANVAS-ox]
                                    mask = clean(canvas)

                        mask = recenter(mask)
                        out_img = cv2.bitwise_not(mask)
                        _, buf = cv2.imencode('.png', out_img)
                        out_b64[fname] = base64.b64encode(buf.tobytes()).decode('ascii')
                    except Exception as e:
                        print(f'  adjust {fname} 失败: {e}')

                self.send_json(200, {'results': out_b64})

            else:
                self.send_json(404, {'error': 'Not Found'})

        except Exception as e:
            traceback.print_exc()
            self.send_json(500, {'error': str(e)})


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    _load_ref_bboxes()
    import socket
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(('', PORT), Handler) as httpd:
        try:
            hostname = socket.gethostname()
            lan_ip = socket.gethostbyname(hostname)
        except Exception:
            lan_ip = None
        print(f'✅ 字体统一服务已启动')
        print(f'   本机访问:  http://localhost:{PORT}')
        if lan_ip and not lan_ip.startswith('127.'):
            print(f'   局域网IP:  http://{lan_ip}:{PORT}')
        print(f'   局域网域名: http://{socket.gethostname()}.local:{PORT}')
        httpd.serve_forever()
