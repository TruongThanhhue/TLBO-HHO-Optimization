"""
BÀI 1 - HHO: Lập đường đi cho robot tránh vật cản

Chạy:
    python hho_path_planning.py                              # bản đồ mặc định, 30 lần chạy, 500 vòng lặp
    python hho_path_planning.py --runs 10 --iters 300 --m 6
    python hho_path_planning.py --map ban_do_mau.json        # bản đồ của bạn (file JSON)
    python hho_path_planning.py --map-image ban_do_mau.png --start 10 10 --goal 190 140   # bản đồ dạng ảnh

Định dạng bản đồ JSON (tọa độ x phải, y lên; gốc ở góc dưới trái):
    {"width": 120, "height": 80, "start": [5, 5], "goal": [115, 75], "margin": 1.0,
     "obstacles": [{"type": "circle", "x": 30, "y": 40, "r": 10},
                   {"type": "rect", "x": 60, "y": 10, "w": 15, "h": 40}]}
    (rect: (x, y) là góc dưới trái, w = rộng, h = cao)

Bản đồ dạng ảnh: pixel TỐI (độ sáng < --threshold, mặc định 70%) là vật cản, pixel SÁNG là chỗ đi được.
    Kích thước ảnh = kích thước bản đồ (1 pixel = 1 đơn vị), y tính từ đáy ảnh lên.
    Ảnh vẽ bằng Paint/PowerPoint thường có viền trắng và rất lớn -> dùng:
        python hho_path_planning.py --map-image anh.jpg --crop-auto --max-size 200 --start 8 8 --goal 192 97

Cần: pip install numpy scipy matplotlib pillow scikit-image
Kết quả: path_result.png, path_animation.gif, path_results.csv
"""
import argparse
import csv
import heapq
import math
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

# ======================================================================
# 1. BẢN ĐỒ CỐ ĐỊNH (INPUT)
# ======================================================================
W = H = 100.0
START = np.array([5.0, 5.0])
GOAL = np.array([95.0, 95.0])
# mỗi vật cản là hình tròn: (x tâm, y tâm, bán kính)
OBSTACLES = np.array([
    [30, 30, 12], [50, 55, 14], [72, 30, 10], [25, 72, 10],
    [78, 78, 12], [52, 18, 8], [88, 52, 8], [12, 48, 7],
], dtype=float)
MARGIN = 1.0          # khoảng an toàn quanh vật cản (bán kính robot)

# Các biến dưới đây chỉ dùng khi người dùng nạp bản đồ riêng (mặc định là None -> dùng 8 vật cản tròn ở trên)
SDF_FN = None      # hàm khoảng cách có dấu tới vật cản
SHAPES = None      # danh sách hình (JSON) để vẽ
BG_IMAGE = None    # ma trận vật cản (ảnh) để vẽ


def sdf(p):
    """Khoảng cách có dấu tới vật cản gần nhất, đã cộng vùng an toàn (âm = nằm trong vật cản). p: (..., 2)."""
    if SDF_FN is not None:
        return SDF_FN(p)
    d = np.full(p.shape[:-1], np.inf)
    for cx, cy, r in OBSTACLES:
        d = np.minimum(d, np.linalg.norm(p - np.array([cx, cy]), axis=-1) - (r + MARGIN))
    return d


def load_map_json(path):
    """Nạp bản đồ từ file JSON (vật cản hình tròn và chữ nhật)."""
    global W, H, START, GOAL, MARGIN, SDF_FN, SHAPES, BG_IMAGE
    import json
    with open(path, encoding="utf-8") as fh:
        spec = json.load(fh)
    W, H = float(spec.get("width", 100)), float(spec.get("height", 100))
    START, GOAL = np.array(spec["start"], float), np.array(spec["goal"], float)
    MARGIN = float(spec.get("margin", MARGIN))
    shapes = spec["obstacles"]

    def f(p):
        d = np.full(p.shape[:-1], np.inf)
        for o in shapes:
            if o["type"] == "circle":
                d = np.minimum(d, np.linalg.norm(p - np.array([o["x"], o["y"]]), axis=-1) - (o["r"] + MARGIN))
            elif o["type"] == "rect":
                c = np.array([o["x"] + o["w"] / 2, o["y"] + o["h"] / 2])
                q = np.abs(p - c) - (np.array([o["w"] / 2, o["h"] / 2]) + MARGIN)
                d = np.minimum(d, np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(np.max(q, axis=-1), 0))
            else:
                raise ValueError(f"loại vật cản không hợp lệ: {o['type']} (chỉ hỗ trợ circle, rect)")
        return d
    SDF_FN, SHAPES, BG_IMAGE = f, shapes, None


def load_map_image(path, threshold=0.7, crop_auto=False, crop_inset=4, max_size=None):
    """Nạp bản đồ từ ảnh: pixel tối = vật cản, pixel sáng = đi được.
    threshold : pixel có độ sáng < threshold (0-1) là vật cản. 0.7 giúp hình tô xám vẫn được tính là vật cản.
    crop_auto : tự cắt bỏ phần nền trắng quanh bản đồ (cắt theo khung ngoài cùng), rồi bỏ thêm crop_inset pixel để loại đường khung.
    max_size  : thu nhỏ ảnh sao cho cạnh dài nhất <= max_size (nên dùng 150-250 cho ảnh lớn)."""
    global W, H, SDF_FN, SHAPES, BG_IMAGE
    from skimage import io, color
    from skimage.transform import resize
    from scipy.ndimage import distance_transform_edt, map_coordinates
    img = io.imread(path)
    gray = color.rgb2gray(img[..., :3]) if img.ndim == 3 else img.astype(float) / 255.0
    if crop_auto:
        nz = gray < 0.95
        r, c = np.where(nz.any(axis=1))[0], np.where(nz.any(axis=0))[0]
        k = crop_inset
        gray = gray[r[0] + k:r[-1] + 1 - k, c[0] + k:c[-1] + 1 - k]
    obst = gray < threshold
    if max_size and max(obst.shape) > max_size:
        f = max_size / max(obst.shape)
        small = resize(obst.astype(float), (max(1, round(obst.shape[0] * f)), max(1, round(obst.shape[1] * f))),
                       anti_aliasing=True)
        obst = small >= 0.5                                     # đường rất mảnh sẽ biến mất khi thu nhỏ -> hãy vẽ vật cản đủ dày
    H, W = float(obst.shape[0]), float(obst.shape[1])
    grid = np.where(~obst, distance_transform_edt(~obst) - 0.5, -(distance_transform_edt(obst) - 0.5))

    def f(p):
        col, row = p[..., 0] - 0.5, H - p[..., 1] - 0.5          # y của ảnh hướng xuống, y của bản đồ hướng lên
        v = map_coordinates(grid, [row.ravel(), col.ravel()], order=1, mode="nearest")
        return v.reshape(p.shape[:-1]) - MARGIN
    SDF_FN, SHAPES, BG_IMAGE = f, None, obst.astype(float)


# ======================================================================
# 2. HÀM MỤC TIÊU: ĐỘ DÀI ĐƯỜNG ĐI + PHẠT VA CHẠM
# ======================================================================
def build_points(x):
    """Mã hóa nghiệm: x = (n, 2m) là độ LỆCH (dx, dy) của m waypoint so với các điểm chia đều
    trên đoạn thẳng S-G. Trả về (n, m+2, 2) gồm START, các waypoint, GOAL.
    Cách mã hóa này cho đường đi ban đầu gần đường thẳng và giữ thứ tự waypoint tự nhiên."""
    x = np.atleast_2d(x)
    n, m = x.shape[0], x.shape[1] // 2
    frac = (np.arange(1, m + 1) / (m + 1))[:, None]
    base = START + frac * (GOAL - START)                         # (m, 2) các điểm chia đều
    wp = np.clip(base[None] + x.reshape(n, m, 2), 0.0, [W, H])
    s = np.broadcast_to(START, (n, 1, 2))
    g = np.broadcast_to(GOAL, (n, 1, 2))
    return np.concatenate([s, wp, g], axis=1)


def path_length(points):
    return np.sum(np.linalg.norm(np.diff(points, axis=1), axis=-1), axis=1)


def violation(points, samples=None):
    """Tổng độ 'xuyên' vào vật cản (kể cả vùng an toàn) của mọi đoạn đường; 0 = không va chạm."""
    if SDF_FN is not None:                                       # bản đồ do người dùng nạp: lấy mẫu dọc đoạn đường
        T = samples or 60
        A, B = points[:, :-1, :], points[:, 1:, :]
        t = np.linspace(0, 1, T)[None, None, :, None]
        P = A[:, :, None, :] + t * (B - A)[:, :, None, :]        # (n, số đoạn, T, 2)
        pen = np.maximum(0.0, -sdf(P))                           # độ xuyên vào vật cản tại các điểm mẫu
        return np.sum(pen.mean(axis=2) * np.linalg.norm(B - A, axis=-1), axis=1)
    A, B = points[:, :-1, :], points[:, 1:, :]
    AB = B - A
    L2 = np.maximum(np.sum(AB ** 2, axis=-1), 1e-12)
    total = np.zeros(points.shape[0])
    for cx, cy, r in OBSTACLES:
        C = np.array([cx, cy])
        t = np.clip(np.sum((C - A) * AB, axis=-1) / L2, 0, 1)
        d = np.linalg.norm(A + t[..., None] * AB - C, axis=-1)      # khoảng cách tâm -> đoạn thẳng
        total += np.sum(np.maximum(0.0, r + MARGIN - d), axis=1)
    return total


def is_feasible(points):
    """Đường đi không va chạm (với bản đồ nạp ngoài thì kiểm tra lại bằng lấy mẫu dày hơn)."""
    return bool(violation(points, samples=400)[0] < 1e-9)


def cost_any(x):
    """Nhận 1 nghiệm (dim,) hoặc ma trận (n, dim); trả về scalar hoặc vector."""
    x = np.asarray(x)
    pts = build_points(x)
    v = violation(pts)
    out = path_length(pts) + 1000 * v + 500 * (v > 1e-9)   # phạt nặng để đường va chạm luôn kém hơn
    return out[0] if x.ndim == 1 else out


# ======================================================================
# 3. THUẬT TOÁN HHO
# ======================================================================
def levy(dim, rng, beta=1.5):
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
             / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    return 0.01 * rng.normal(0, sigma, dim) / np.abs(rng.normal(0, 1, dim)) ** (1 / beta)


def hho(f, dim, lb, ub, pop=30, iters=300, rng=None):
    """Cực tiểu hóa f. Trả về (fitness tốt nhất, đường hội tụ, nghiệm tốt nhất, lịch sử nghiệm tốt nhất)."""
    rng = rng or np.random.default_rng()
    X = lb + rng.random((pop, dim)) * (ub - lb)       # đàn diều hâu: mỗi cá thể là một đường đi
    fit = np.asarray(f(X), dtype=float)
    curve, history = [], []
    for t in range(iters):
        best = X[int(np.argmin(fit))].copy()          # vị trí con mồi = đường đi tốt nhất
        mean = X.mean(axis=0)
        for i in range(pop):
            E = 2 * (2 * rng.random() - 1) * (1 - t / iters)   # năng lượng con mồi
            if abs(E) >= 1:                                    # ---- thăm dò ----
                if rng.random() >= 0.5:
                    xr = X[rng.integers(pop)]
                    new = xr - rng.random() * np.abs(xr - 2 * rng.random() * X[i])
                else:
                    new = (best - mean) - rng.random() * (lb + rng.random() * (ub - lb))
                new = np.clip(new, lb, ub)
                X[i], fit[i] = new, f(new)
                continue
            r, J = rng.random(), 2 * (1 - rng.random())
            if r >= 0.5 and abs(E) >= 0.5:                     # bao vây mềm
                new = np.clip((best - X[i]) - E * np.abs(J * best - X[i]), lb, ub)
                X[i], fit[i] = new, f(new)
            elif r >= 0.5:                                     # bao vây cứng
                new = np.clip(best - E * np.abs(best - X[i]), lb, ub)
                X[i], fit[i] = new, f(new)
            else:                                              # bao vây + lao xuống (Lévy)
                ref = X[i] if abs(E) >= 0.5 else mean
                Y = np.clip(best - E * np.abs(J * best - ref), lb, ub)
                Z = np.clip(Y + rng.random(dim) * levy(dim, rng), lb, ub)
                fy, fz = f(Y), f(Z)
                if fy < fit[i] and fy <= fz:
                    X[i], fit[i] = Y, fy
                elif fz < fit[i]:
                    X[i], fit[i] = Z, fz
        j = int(np.argmin(fit))
        curve.append(fit[j])
        history.append(X[j].copy())
    j = int(np.argmin(fit))
    return fit[j], np.array(curve), X[j].copy(), history


# ======================================================================
# 4. MỐC ĐỐI CHIẾU: A* TRÊN LƯỚI (không phải metaheuristic)
# ======================================================================
def astar_path():
    step = max(1.0, max(W, H) / 150.0)                           # bản đồ lớn thì dùng lưới thô hơn để A* không quá chậm
    nx_, ny_ = int(round(W / step)) + 1, int(round(H / step)) + 1
    gx, gy = np.meshgrid(np.arange(nx_) * step, np.arange(ny_) * step, indexing="ij")
    blocked = sdf(np.stack([gx, gy], axis=-1)) < 0
    snap = lambda p: (int(round(p[0] / step)), int(round(p[1] / step)))
    s, g = snap(START), snap(GOAL)
    if blocked[s] or blocked[g]:
        return None
    moves = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]
    h = lambda p: math.hypot(p[0] - g[0], p[1] - g[1]) * step
    openq, came, gs = [(h(s), 0.0, s)], {}, {s: 0.0}
    while openq:
        _, cg, cur = heapq.heappop(openq)
        if cur == g:
            break
        if cg > gs.get(cur, 1e18):
            continue
        for dx, dy in moves:
            nx, ny = cur[0] + dx, cur[1] + dy
            if not (0 <= nx < nx_ and 0 <= ny < ny_) or blocked[nx, ny]:
                continue
            if dx and dy and (blocked[cur[0] + dx, cur[1]] or blocked[cur[0], cur[1] + dy]):
                continue                                     # không cắt góc vật cản
            ng = cg + math.hypot(dx, dy) * step
            if ng < gs.get((nx, ny), 1e18):
                gs[(nx, ny)] = ng
                came[(nx, ny)] = cur
                heapq.heappush(openq, (ng + h((nx, ny)), ng, (nx, ny)))
    if g not in came and s != g:
        return None
    path, cur = [g], g
    while cur != s:
        cur = came[cur]
        path.append(cur)
    out = np.array(path[::-1], dtype=float) * step
    out[0], out[-1] = START, GOAL                                # đầu và cuối là S và G chính xác
    return out


# ======================================================================
# 5. VẼ HÌNH VÀ HOẠT ẢNH
# ======================================================================
def draw_map(ax):
    from matplotlib.patches import Rectangle
    if BG_IMAGE is not None:
        ax.imshow(BG_IMAGE, cmap="gray_r", extent=[0, W, 0, H], origin="upper", vmin=0, vmax=1.6)
    elif SHAPES is not None:
        for o in SHAPES:
            if o["type"] == "circle":
                ax.add_patch(Circle((o["x"], o["y"]), o["r"], color="#8c8c8c", alpha=0.9))
                ax.add_patch(Circle((o["x"], o["y"]), o["r"] + MARGIN, fill=False, ls=":", ec="#555555", lw=0.8))
            else:
                ax.add_patch(Rectangle((o["x"], o["y"]), o["w"], o["h"], color="#8c8c8c", alpha=0.9))
                ax.add_patch(Rectangle((o["x"] - MARGIN, o["y"] - MARGIN), o["w"] + 2 * MARGIN, o["h"] + 2 * MARGIN,
                                       fill=False, ls=":", ec="#555555", lw=0.8))
    else:
        for cx, cy, r in OBSTACLES:
            ax.add_patch(Circle((cx, cy), r, color="#8c8c8c", alpha=0.9))
            ax.add_patch(Circle((cx, cy), r + MARGIN, fill=False, ls=":", ec="#555555", lw=0.8))
    ox, oy = 0.02 * W, 0.05 * H
    ax.plot(*START, "go", ms=11, zorder=5); ax.text(START[0] + ox, START[1] - oy, "S", fontsize=12, weight="bold")
    ax.plot(*GOAL, "r*", ms=15, zorder=5); ax.text(GOAL[0] - 3 * ox, GOAL[1] + ox, "G", fontsize=12, weight="bold")
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal")


def make_gif(history, path, fname):
    frames = list(np.unique(np.linspace(0, len(history) - 1, 60).astype(int))) + [len(history) - 1] * 12
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    draw_map(ax)
    line, = ax.plot([], [], "-o", color="tab:blue", lw=2, ms=4, zorder=4)
    title = ax.set_title("")

    def update(i):
        pts = build_points(history[i])[0]
        line.set_data(pts[:, 0], pts[:, 1])
        v = violation(pts[None])[0]
        title.set_text(f"HHO - vòng {i + 1}: dài {path_length(pts[None])[0]:.1f}, "
                       f"{'không va chạm' if v < 1e-9 else 'còn va chạm'}")
        return line, title

    FuncAnimation(fig, update, frames=frames, blit=False).save(fname, writer=PillowWriter(fps=10), dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--pop", type=int, default=50)
    ap.add_argument("--m", type=int, default=5, help="số waypoint")
    ap.add_argument("--map", default=None, help="file JSON mô tả bản đồ của bạn")
    ap.add_argument("--map-image", default=None, help="ảnh bản đồ (pixel tối = vật cản)")
    ap.add_argument("--threshold", type=float, default=0.7, help="(ảnh) pixel có độ sáng < ngưỡng này là vật cản (0-1)")
    ap.add_argument("--crop-auto", action="store_true", help="(ảnh) tự cắt bỏ nền trắng quanh bản đồ")
    ap.add_argument("--crop-inset", type=int, default=4, help="(ảnh) số pixel bỏ thêm khi crop-auto để loại đường khung")
    ap.add_argument("--max-size", type=int, default=None, help="(ảnh) thu nhỏ ảnh để cạnh dài nhất <= giá trị này")
    ap.add_argument("--start", type=float, nargs=2, default=None, help="tọa độ S (x y)")
    ap.add_argument("--goal", type=float, nargs=2, default=None, help="tọa độ G (x y)")
    ap.add_argument("--margin", type=float, default=None, help="khoảng an toàn quanh vật cản")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--no-gif", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    if args.map:
        load_map_json(args.map)
    elif args.map_image:
        load_map_image(args.map_image, args.threshold, args.crop_auto, args.crop_inset, args.max_size)
        START, GOAL = np.array([0.05 * W, 0.05 * H]), np.array([0.95 * W, 0.95 * H])   # mặc định, có thể ghi đè bằng --start/--goal
    if args.start:
        START = np.array(args.start, float)
    if args.goal:
        GOAL = np.array(args.goal, float)
    if args.margin is not None:
        MARGIN = args.margin
    if sdf(START) < 0 or sdf(GOAL) < 0:
        raise SystemExit("S hoặc G nằm trong vật cản (hoặc vùng an toàn). Hãy đổi --start/--goal hoặc --margin.")

    if BG_IMAGE is not None:
        plt.imsave(os.path.join(args.outdir, "map_used.png"), 1 - BG_IMAGE, cmap="gray", origin="upper", vmin=0, vmax=1)
        print(f"        (bản đồ sau xử lý: {W:.0f}x{H:.0f} đơn vị, lưu ở map_used.png; S, G tính từ góc DƯỚI TRÁI của bản đồ này)")
    dim = 2 * args.m
    span = 0.5 * max(W, H)                                   # độ lệch tối đa của waypoint so với đường thẳng S-G
    lb, ub = np.full(dim, -span), np.full(dim, span)
    if BG_IMAGE is not None:
        desc = f"ảnh bản đồ {W:.0f}x{H:.0f} ({100 * BG_IMAGE.mean():.0f}% diện tích là vật cản)"
    elif SHAPES is not None:
        desc = f"bản đồ JSON {W:.0f}x{H:.0f}, {len(SHAPES)} vật cản"
    else:
        desc = f"bản đồ {W:.0f}x{H:.0f}, {len(OBSTACLES)} vật cản tròn"
    print(f"INPUT : {desc}, "
          f"S={START.tolist()}, G={GOAL.tolist()}, khoảng an toàn {MARGIN}")
    print(f"        HHO: {args.m} waypoint (dim={dim}), pop={args.pop}, iters={args.iters}, runs={args.runs}\n")

    straight = float(np.linalg.norm(GOAL - START))
    ap_path = astar_path()
    astar_len = float(np.sum(np.linalg.norm(np.diff(ap_path, axis=0), axis=1))) if ap_path is not None else None

    t0 = time.perf_counter()
    res = []
    for r in range(args.runs):
        b, c, x, hist = hho(cost_any, dim, lb, ub, args.pop, args.iters, np.random.default_rng(r))
        pts = build_points(x)
        res.append(dict(cost=b, curve=c, x=x, hist=hist, length=float(path_length(pts)[0]),
                        ok=is_feasible(pts)))
    elapsed = (time.perf_counter() - t0) / args.runs

    ok = [r for r in res if r["ok"]]
    lens = np.array([r["length"] for r in ok])
    print(f"Cận dưới (đường thẳng S-G, bỏ qua vật cản): {straight:.2f}")
    if astar_len:
        print(f"Mốc đối chiếu A* (lưới, 8 hướng)           : {astar_len:.2f}")
    print(f"\nOUTPUT 1: thống kê {args.runs} lần chạy HHO")
    print(f"  tỉ lệ thành công (đường không va chạm): {len(ok)}/{args.runs}")
    if ok:
        print(f"  độ dài (chỉ tính lần thành công): best={lens.min():.2f}  mean={lens.mean():.2f}  "
              f"std={lens.std():.2f}  worst={lens.max():.2f}")
        if astar_len:
            print(f"  best của HHO so với A*: {100 * (lens.min() / astar_len - 1):+.2f}%")
    print(f"  thời gian trung bình: {elapsed:.2f}s/lần chạy")

    if not ok:
        raise SystemExit("Không có lần chạy nào thành công - thử tăng --iters hoặc --m")
    best = min(ok, key=lambda r: r["length"])
    pts = build_points(best["x"])[0]
    print("\nOUTPUT 2: đường đi tốt nhất (tọa độ các điểm)")
    print("  " + " -> ".join(f"({p[0]:.1f}, {p[1]:.1f})" for p in pts))
    print(f"  độ dài = {best['length']:.2f}, va chạm = {'không' if best['ok'] else 'có'}")

    with open(os.path.join(args.outdir, "path_results.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "length", "collision_free", "waypoints"])
        for i, r in enumerate(res):
            wp = build_points(r["x"])[0][1:-1]
            w.writerow([i, f"{r['length']:.3f}", r["ok"], ";".join(f"({a:.1f},{b:.1f})" for a, b in wp)])

    fig, ax = plt.subplots(1, 3, figsize=(17, 5.4))
    draw_map(ax[0])
    ax[0].plot([START[0], GOAL[0]], [START[1], GOAL[1]], ":", color="gray", label=f"thẳng S-G ({straight:.1f})")
    for r in ok:
        p = build_points(r["x"])[0]
        ax[0].plot(p[:, 0], p[:, 1], "-", color="tab:blue", alpha=0.12)
    if ap_path is not None:
        ax[0].plot(ap_path[:, 0], ap_path[:, 1], "--", color="green", lw=1.5, label=f"A* ({astar_len:.1f})")
    ax[0].plot(pts[:, 0], pts[:, 1], "-o", color="red", lw=2.2, ms=5, label=f"HHO tốt nhất ({best['length']:.1f})")
    ax[0].set_title("Bản đồ và đường đi (mờ = các lần chạy khác)"); ax[0].legend(loc="lower right", fontsize=8)
    C = np.array([r["curve"] for r in ok])                      # chỉ lấy các lần thành công
    med, q1, q3 = np.median(C, axis=0), np.percentile(C, 25, axis=0), np.percentile(C, 75, axis=0)
    ax[1].plot(med, label="trung vị"); ax[1].fill_between(range(len(med)), q1, q3, alpha=0.25, label="khoảng 25%-75%")
    ax[1].set_ylim(0.9 * straight, 2.5 * (astar_len or straight))
    ax[1].axhline(astar_len or straight, color="green", ls="--", label="A*" if astar_len else "thẳng")
    ax[1].set_title("Hội tụ của HHO (các lần thành công)"); ax[1].set_xlabel("Vòng lặp"); ax[1].legend()
    ax[2].boxplot(lens); ax[2].axhline(astar_len or straight, color="green", ls="--")
    ax[2].set_title(f"Độ dài qua {len(ok)} lần thành công"); ax[2].set_xticks([])
    plt.tight_layout(); plt.savefig(os.path.join(args.outdir, "path_result.png"), dpi=130); plt.close(fig)
    print("\nĐã lưu path_result.png, path_results.csv", end="")
    if not args.no_gif:
        make_gif(best["hist"], pts, os.path.join(args.outdir, "path_animation.gif"))
        print(", path_animation.gif", end="")
    print()
