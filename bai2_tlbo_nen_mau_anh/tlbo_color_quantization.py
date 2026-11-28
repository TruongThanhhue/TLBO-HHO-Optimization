"""
BÀI 2 - TLBO: Nén màu ảnh (color quantization)

Chạy:
    python tlbo_color_quantization.py                                   # ảnh mẫu astronaut, K = 4 8 16 32
    python tlbo_color_quantization.py --image anh.png --k 8 16 --runs 30 --iters 150
Cần: pip install numpy scipy matplotlib scikit-image scikit-learn
Kết quả: result_K*.png, psnr_vs_k.png, summary.csv
"""
import argparse
import csv
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from skimage import data, io
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.cluster import KMeans


# ======================================================================
# 1. THUẬT TOÁN TLBO
# ======================================================================
def tlbo(f, dim, lb, ub, pop=30, iters=150, rng=None, init=None):
    """Cực tiểu hóa f (f nhận ma trận (n, dim) -> vector n giá trị).
    init: quần thể ban đầu (pop, dim); nếu None thì khởi tạo ngẫu nhiên đều trong [lb, ub].
    Trả về (fitness tốt nhất, đường hội tụ, nghiệm tốt nhất)."""
    rng = rng or np.random.default_rng()
    X = init.copy() if init is not None else lb + rng.random((pop, dim)) * (ub - lb)
    fit = f(X)
    curve = []
    for _ in range(iters):
        # ---- Teacher phase: cả lớp học theo bảng màu tốt nhất ("giáo viên") ----
        teacher, mean = X[np.argmin(fit)], X.mean(axis=0)
        TF = rng.integers(1, 3, size=(pop, 1))
        new = np.clip(X + rng.random((pop, dim)) * (teacher - TF * mean), lb, ub)
        nf = f(new)
        better = nf < fit
        X[better], fit[better] = new[better], nf[better]
        # ---- Learner phase: học sinh học lẫn nhau ----
        for i in range(pop):
            j = rng.integers(pop - 1)
            j = j + 1 if j >= i else j
            step = (X[i] - X[j]) if fit[i] < fit[j] else (X[j] - X[i])
            cand = np.clip(X[i] + rng.random(dim) * step, lb, ub)
            fc = f(cand[None, :])[0]
            if fc < fit[i]:
                X[i], fit[i] = cand, fc
        curve.append(fit.min())
    i = int(np.argmin(fit))
    return fit[i], np.array(curve), X[i].copy()


# ======================================================================
# 2. BÀI TOÁN: NÉN MÀU ẢNH
# ======================================================================
def load_rgb(path=None):
    if path is None:
        return data.astronaut()                               # ảnh mẫu 512x512 RGB
    img = io.imread(path)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    return img[..., :3].astype(np.uint8)


def make_fitness(pixels, K):
    """Hàm mục tiêu: sai số bình phương trung bình (MSE) giữa pixel và màu gần nhất trong bảng màu.
    Mỗi cá thể là vector 3K số = K màu (R, G, B)."""
    p2 = np.sum(pixels ** 2, axis=1)

    def f(X):
        C = np.atleast_2d(X).reshape(-1, K, 3)                 # (n, K, 3)
        cross = np.einsum("Nd,nkd->nNk", pixels, C)
        d2 = p2[None, :, None] - 2 * cross + np.sum(C ** 2, axis=2)[:, None, :]
        return np.maximum(d2, 0).min(axis=2).mean(axis=1) / 3   # MSE trên mỗi kênh màu
    return f


def quantize(img, palette):
    """Tô lại toàn bộ ảnh bằng bảng màu (mỗi pixel -> màu gần nhất)."""
    flat = img.reshape(-1, 3).astype(float)
    _, idx = cKDTree(palette).query(flat)
    return np.clip(np.rint(palette[idx]), 0, 255).astype(np.uint8).reshape(img.shape)


def evaluate(img, palette, with_ssim=False):
    q = quantize(img, palette)
    mse = float(np.mean((img.astype(float) - q.astype(float)) ** 2))
    psnr = peak_signal_noise_ratio(img, q, data_range=255)
    ssim = structural_similarity(img, q, data_range=255, channel_axis=2) if with_ssim else None
    return q, mse, psnr, ssim


# ======================================================================
# 3. CHẠY THÍ NGHIỆM
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None, help="đường dẫn ảnh màu (mặc định: ảnh mẫu astronaut)")
    ap.add_argument("--k", type=int, nargs="+", default=[4, 8, 16, 32], help="số màu")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--pop", type=int, default=30)
    ap.add_argument("--sample", type=int, default=4000, help="số pixel lấy mẫu khi tối ưu")
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    img = load_rgb(args.image)
    all_pixels = img.reshape(-1, 3).astype(float)
    sample = all_pixels[np.random.default_rng(0).choice(len(all_pixels), args.sample, replace=False)]
    print(f"INPUT : ảnh RGB {img.shape[0]}x{img.shape[1]} ({len(np.unique(all_pixels, axis=0))} màu khác nhau), K = {args.k}")
    print(f"        TLBO: pop={args.pop}, iters={args.iters}, runs={args.runs}, lấy mẫu {args.sample} pixel khi tối ưu\n")

    summary, psnr_tlbo_mean, psnr_km_mean, psnr_tlbo_std, psnr_km_std = [], [], [], [], []
    for K in args.k:
        f = make_fitness(sample, K)
        lb, ub = 0.0, 255.0
        res, t0 = [], time.perf_counter()
        for r in range(args.runs):
            rng = np.random.default_rng(r)
            # quần thể ban đầu: mỗi cá thể là K pixel ngẫu nhiên lấy từ ảnh
            init = np.stack([sample[rng.choice(len(sample), K, replace=False)].ravel() for _ in range(args.pop)])
            b, c, x = tlbo(f, 3 * K, lb, ub, args.pop, args.iters, rng, init)
            res.append((b, c, x.reshape(K, 3)))
        t_tlbo = (time.perf_counter() - t0) / args.runs

        # mốc đối chiếu: K-means (không phải metaheuristic), cùng mẫu pixel, cùng số lần chạy
        km, t0 = [], time.perf_counter()
        for r in range(args.runs):
            km.append(KMeans(K, n_init=1, random_state=r).fit(sample).cluster_centers_)
        t_km = (time.perf_counter() - t0) / args.runs

        ev_t = [evaluate(img, p) for _, _, p in res]
        ev_k = [evaluate(img, p) for p in km]
        psnr_t = np.array([e[2] for e in ev_t]); psnr_k = np.array([e[2] for e in ev_k])
        mse_t = np.array([e[1] for e in ev_t]); mse_k = np.array([e[1] for e in ev_k])
        bt, bk = int(np.argmax(psnr_t)), int(np.argmax(psnr_k))
        qt, _, _, ssim_t = evaluate(img, res[bt][2], with_ssim=True)
        qk, _, _, ssim_k = evaluate(img, km[bk], with_ssim=True)
        bits = int(np.ceil(np.log2(K)))

        print(f"--- K = {K} màu  (nén 24 -> {bits} bit/pixel, giảm {24 / bits:.1f} lần, chưa tính bảng màu) ---")
        print(f"TLBO   : MSE mean={mse_t.mean():8.2f}  PSNR mean={psnr_t.mean():.2f} ± {psnr_t.std():.2f} dB  "
              f"best={psnr_t.max():.2f} dB  SSIM(best)={ssim_t:.4f}  {t_tlbo:.1f}s/lần")
        print(f"K-means: MSE mean={mse_k.mean():8.2f}  PSNR mean={psnr_k.mean():.2f} ± {psnr_k.std():.2f} dB  "
              f"best={psnr_k.max():.2f} dB  SSIM(best)={ssim_k:.4f}  {t_km:.2f}s/lần")
        print(f"Bảng màu TLBO tốt nhất (RGB): {np.rint(res[bt][2]).astype(int).tolist()}\n")

        summary.append([K, f"{mse_t.mean():.2f}", f"{psnr_t.mean():.2f}", f"{psnr_t.std():.2f}", f"{psnr_t.max():.2f}",
                        f"{ssim_t:.4f}", f"{t_tlbo:.2f}", f"{mse_k.mean():.2f}", f"{psnr_k.mean():.2f}",
                        f"{psnr_k.std():.2f}", f"{psnr_k.max():.2f}", f"{ssim_k:.4f}", f"{t_km:.2f}"])
        psnr_tlbo_mean.append(psnr_t.mean()); psnr_tlbo_std.append(psnr_t.std())
        psnr_km_mean.append(psnr_k.mean()); psnr_km_std.append(psnr_k.std())

        # ---- hình cho mỗi K ----
        def swatch(pal):
            return np.clip(np.rint(pal), 0, 255).astype(np.uint8)[None, :, :].repeat(12, axis=0)
        fig, ax = plt.subplots(2, 3, figsize=(15, 9))
        ax[0, 0].imshow(img); ax[0, 0].set_title("Ảnh gốc")
        ax[0, 1].imshow(qt); ax[0, 1].set_title(f"TLBO, K={K}: PSNR {psnr_t.max():.2f} dB, SSIM {ssim_t:.3f}")
        ax[0, 2].imshow(qk); ax[0, 2].set_title(f"K-means, K={K}: PSNR {psnr_k.max():.2f} dB, SSIM {ssim_k:.3f}")
        for a in ax[0]:
            a.axis("off")
        ax[1, 0].imshow(swatch(res[bt][2])); ax[1, 0].set_title("Bảng màu TLBO"); ax[1, 0].axis("off")
        C = np.array([c for _, c, _ in res]); m, s = C.mean(0), C.std(0)
        ax[1, 1].plot(m, label="TLBO trung bình"); ax[1, 1].fill_between(range(len(m)), m - s, m + s, alpha=0.25)
        ax[1, 1].axhline(np.mean([make_fitness(sample, K)(p.ravel()[None])[0] for p in km]),
                         color="green", ls="--", label="K-means")
        ax[1, 1].set_title("Hội tụ của TLBO (MSE trên mẫu pixel)"); ax[1, 1].set_xlabel("Vòng lặp"); ax[1, 1].legend()
        ax[1, 2].boxplot([psnr_t, psnr_k]); ax[1, 2].set_xticklabels(["TLBO", "K-means"])
        ax[1, 2].set_title(f"PSNR toàn ảnh qua {args.runs} lần chạy (dB)")
        plt.tight_layout(); plt.savefig(os.path.join(args.outdir, f"result_K{K}.png"), dpi=120); plt.close(fig)

    with open(os.path.join(args.outdir, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["K", "TLBO_MSE_mean", "TLBO_PSNR_mean", "TLBO_PSNR_std", "TLBO_PSNR_best", "TLBO_SSIM_best", "TLBO_time_s",
                    "KM_MSE_mean", "KM_PSNR_mean", "KM_PSNR_std", "KM_PSNR_best", "KM_SSIM_best", "KM_time_s"])
        w.writerows(summary)

    plt.figure(figsize=(6.5, 4.5))
    plt.errorbar(args.k, psnr_tlbo_mean, yerr=psnr_tlbo_std, marker="o", capsize=3, label="TLBO")
    plt.errorbar(args.k, psnr_km_mean, yerr=psnr_km_std, marker="s", capsize=3, label="K-means")
    plt.xscale("log", base=2); plt.xticks(args.k, [str(k) for k in args.k])
    plt.xlabel("Số màu K"); plt.ylabel("PSNR trung bình (dB)"); plt.title("Chất lượng ảnh theo số màu"); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(args.outdir, "psnr_vs_k.png"), dpi=130)
    print("Đã lưu summary.csv, psnr_vs_k.png và các file result_K*.png")
