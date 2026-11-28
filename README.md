# Tối ưu hóa bằng TLBO và HHO: nén màu ảnh và tìm đường đi cho robot

Project môn học gồm **2 bài toán độc lập**, mỗi bài dùng **một** thuật toán tối ưu metaheuristic, cài đặt bằng Python:

| | Thuật toán | Bài toán | Thư mục |
|---|---|---|---|
| **Bài 1** | **HHO** (Harris Hawks Optimization) | Lập đường đi cho robot tránh vật cản | [`bai1_hho_duong_di_robot`](bai1_hho_duong_di_robot) |
| **Bài 2** | **TLBO** (Teaching-Learning-Based Optimization) | Nén màu ảnh (color quantization) | [`bai2_tlbo_nen_mau_anh`](bai2_tlbo_nen_mau_anh) |

Mỗi bài là **một file Python tự chứa** (thuật toán, bài toán, thí nghiệm, vẽ hình nằm chung một file), không phụ thuộc file nào khác trong repo.

---

## Mục lục

1. [Cấu trúc thư mục](#cấu-trúc-thư-mục)
2. [Cài đặt](#cài-đặt)
3. [Bài 1: HHO tìm đường đi cho robot](#bài-1-hho-tìm-đường-đi-cho-robot)
4. [Bài 2: TLBO nén màu ảnh](#bài-2-tlbo-nén-màu-ảnh)
5. [Chạy trên Google Colab](#chạy-trên-google-colab)
6. [Kết quả mẫu](#kết-quả-mẫu)
7. [Hạn chế](#hạn-chế)
8. [Xử lý lỗi thường gặp](#xử-lý-lỗi-thường-gặp)
9. [Tài liệu tham khảo](#tài-liệu-tham-khảo)

---

## Cấu trúc thư mục

```
.
├── README.md
├── requirements.txt
├── bai1_hho_duong_di_robot/
│   ├── hho_path_planning.py        # mã nguồn Bài 1
│   ├── ban_do_mau.json             # bản đồ mẫu dạng JSON
│   ├── ban_do_mau.png              # bản đồ mẫu dạng ảnh
│   ├── kho_hang.png                # bản đồ mẫu: sơ đồ kho hàng
│   └── ketqua/                     # kết quả chạy trên bản đồ mặc định
└── bai2_tlbo_nen_mau_anh/
    ├── tlbo_color_quantization.py  # mã nguồn Bài 2
    └── ketqua/                     # kết quả chạy trên ảnh mẫu
```

## Cài đặt

Yêu cầu Python 3.9 trở lên.

```bash
git clone <đường-dẫn-repo-của-bạn>
cd <tên-thư-mục-repo>
pip install -r requirements.txt
```

Các thư viện dùng: `numpy`, `scipy`, `matplotlib`, `pillow`, `scikit-image`, `scikit-learn`.

---

## Bài 1: HHO tìm đường đi cho robot

### Bài toán
Robot đi từ điểm xuất phát **S** đến đích **G** trên bản đồ 2D có vật cản. Cần tìm đường đi **ngắn nhất** và **không va chạm**.

### Cách mô hình hóa
- **Cá thể (diều hâu) = một đường đi**: S, rồi `m` điểm trung gian (waypoint), rồi G.
- **Mã hóa nghiệm**: vector `2m` số là *độ lệch* của các waypoint so với các điểm chia đều trên đoạn thẳng S-G. Cách này giúp đường đi ban đầu gần đường thẳng và giữ thứ tự waypoint tự nhiên.
- **Hàm mục tiêu** (cực tiểu hóa): `độ dài đường đi + phạt va chạm`. Đường đi cắt vào vật cản (kể cả vùng an toàn quanh vật cản) bị phạt rất nặng.
- **Mốc đối chiếu**: khoảng cách đường thẳng S-G (cận dưới) và thuật toán **A\*** trên lưới (không phải metaheuristic).

### Chạy nhanh

```bash
cd bai1_hho_duong_di_robot

# Bản đồ mặc định (100x100, 8 vật cản tròn): 30 lần chạy, 500 vòng lặp
python hho_path_planning.py --outdir ketqua

# Chạy thử rất nhanh để kiểm tra code hoạt động
python hho_path_planning.py --runs 3 --iters 100 --no-gif --outdir thu
```

### Dùng bản đồ của bạn

**Cách 1: file JSON** (vật cản hình tròn và chữ nhật)

```bash
python hho_path_planning.py --map ban_do_mau.json --m 6 --pop 50 --iters 300 --runs 10
```

Định dạng file (gốc tọa độ ở **góc dưới trái**, x sang phải, y lên trên):

```json
{
  "width": 120, "height": 80,
  "start": [5, 5], "goal": [115, 75],
  "margin": 1.0,
  "obstacles": [
    {"type": "circle", "x": 25, "y": 25, "r": 10},
    {"type": "rect", "x": 45, "y": 10, "w": 12, "h": 40}
  ]
}
```
`rect`: `(x, y)` là góc dưới trái, `w` là rộng, `h` là cao. `margin` là khoảng an toàn quanh vật cản (bán kính robot).

**Cách 2: ảnh bản đồ** (vật cản hình dạng bất kỳ)

```bash
python hho_path_planning.py --map-image kho_hang.png --start 12 12 --goal 188 105 \
    --margin 1.5 --m 8 --pop 80 --iters 500 --runs 10 --outdir ketqua_kho
```

Quy tắc với ảnh bản đồ:
- **Pixel tối là vật cản, pixel sáng là chỗ đi được** (độ sáng dưới `--threshold`, mặc định 0.7).
- **1 pixel = 1 đơn vị.** Ảnh nên có kích thước khoảng 100-250 pixel mỗi chiều.
- Tọa độ `--start`, `--goal` tính từ **góc dưới trái** của bản đồ và phải nằm ở **chỗ trắng**.
- Nếu ảnh vẽ bằng Paint/PowerPoint (có viền trắng, rất lớn), thêm `--crop-auto --max-size 200`:

```bash
python hho_path_planning.py --map-image anh_cua_ban.jpg --crop-auto --max-size 200 \
    --m 7 --pop 60 --iters 400 --runs 20 --outdir ketqua_anh
```
Chương trình lưu `map_used.png` (bản đồ sau xử lý) và in kích thước bản đồ, để bạn đặt `--start`, `--goal` cho đúng.

### Tham số dòng lệnh

| Tham số | Ý nghĩa | Mặc định |
|---|---|---|
| `--runs` | Số lần chạy độc lập | 30 |
| `--iters` | Số vòng lặp | 500 |
| `--pop` | Kích thước quần thể | 50 |
| `--m` | Số waypoint | 5 |
| `--map` | File bản đồ JSON | (bản đồ mặc định) |
| `--map-image` | File ảnh bản đồ | (bản đồ mặc định) |
| `--start x y`, `--goal x y` | Tọa độ S và G | theo bản đồ |
| `--margin` | Khoảng an toàn quanh vật cản | 1.0 |
| `--threshold` | (ảnh) ngưỡng độ sáng của vật cản, 0-1 | 0.7 |
| `--crop-auto` | (ảnh) tự cắt nền trắng quanh bản đồ | tắt |
| `--crop-inset` | (ảnh) số pixel bỏ thêm khi crop để loại đường khung | 4 |
| `--max-size` | (ảnh) thu nhỏ ảnh, cạnh dài nhất tối đa | không thu nhỏ |
| `--outdir` | Thư mục lưu kết quả | thư mục hiện tại |
| `--no-gif` | Không tạo hoạt ảnh | tắt |

### Kết quả đầu ra

| File | Nội dung |
|---|---|
| `path_result.png` | Bản đồ và đường đi, đồ thị hội tụ, boxplot độ dài |
| `path_animation.gif` | Hoạt ảnh đường đi tiến hóa qua các vòng lặp |
| `path_results.csv` | Kết quả từng lần chạy (độ dài, có va chạm hay không, các waypoint) |
| `map_used.png` | (ảnh) bản đồ sau xử lý |

Trên màn hình, chương trình in: cận dưới, độ dài A\*, **tỉ lệ thành công**, Best/Mean/Std/Worst của độ dài (chỉ tính các lần thành công) và tọa độ đường đi tốt nhất.

---

## Bài 2: TLBO nén màu ảnh

### Bài toán
Biểu diễn một ảnh màu bằng chỉ **K màu** sao cho ảnh sau nén **giống ảnh gốc nhất**. Đây là cách giảm dung lượng ảnh của GIF, PNG-8, ảnh dùng bảng màu (indexed color).

### Cách mô hình hóa
- **Cá thể (học sinh) = một bảng màu K màu**, vector `3K` số (R, G, B), mỗi số trong khoảng 0-255.
- **Hàm mục tiêu** (cực tiểu hóa): sai số bình phương trung bình (MSE) giữa mỗi pixel và màu gần nhất trong bảng màu.
- **Quần thể ban đầu**: mỗi cá thể là K pixel ngẫu nhiên lấy từ ảnh (thay vì ngẫu nhiên đều trong 0-255), giúp TLBO hội tụ nhanh hơn rõ rệt.
- **Tăng tốc**: khi tối ưu chỉ dùng một mẫu pixel (mặc định 4000); khi đánh giá kết quả cuối thì tô lại toàn ảnh và tính PSNR, SSIM trên toàn ảnh.
- **Mốc đối chiếu**: **K-means** (cùng mẫu pixel, cùng số lần chạy).

### Chạy nhanh

```bash
cd bai2_tlbo_nen_mau_anh

# Ảnh mẫu astronaut có sẵn trong scikit-image, K = 4, 8, 16, 32
python tlbo_color_quantization.py --runs 10 --iters 150 --sample 3000 --outdir ketqua

# Chạy thử rất nhanh
python tlbo_color_quantization.py --k 8 --runs 3 --iters 50 --outdir thu
```

### Dùng ảnh của bạn

```bash
python tlbo_color_quantization.py --image anh_cua_ban.png --k 8 16 --runs 5 --iters 150 --outdir ketqua_anh
```
Ảnh màu bất kỳ (PNG, JPG). Ảnh xám sẽ được nhân ra 3 kênh.

### Tham số dòng lệnh

| Tham số | Ý nghĩa | Mặc định |
|---|---|---|
| `--image` | Đường dẫn ảnh màu | ảnh mẫu astronaut |
| `--k` | Danh sách số màu, có thể nhiều giá trị | 4 8 16 32 |
| `--runs` | Số lần chạy độc lập | 30 |
| `--iters` | Số vòng lặp | 150 |
| `--pop` | Kích thước quần thể | 30 |
| `--sample` | Số pixel lấy mẫu khi tối ưu | 4000 |
| `--outdir` | Thư mục lưu kết quả | thư mục hiện tại |

> Mặc định là 30 lần chạy. Với `--k 4 8 16 32` và 30 lần chạy, thời gian chạy khá lâu (K lớn thì mỗi lần chạy lâu hơn). Dùng `--runs 10` nếu muốn nhanh.

### Kết quả đầu ra

| File | Nội dung |
|---|---|
| `result_K*.png` | Ảnh gốc, ảnh nén bằng TLBO và K-means, bảng màu TLBO, đồ thị hội tụ, boxplot PSNR |
| `psnr_vs_k.png` | PSNR trung bình theo số màu K (TLBO so với K-means) |
| `summary.csv` | Bảng tổng hợp MSE, PSNR, SSIM, thời gian cho từng K |

---

## Chạy trên Google Colab

1. Tải 2 file `.py` (và ảnh/bản đồ nếu có) lên Colab hoặc lên Google Drive. **Nên đặt tên file không dấu, không khoảng trắng.**
2. Chạy các ô sau:

```python
!pip install -q scikit-image scikit-learn pillow
```

```python
# Nếu dùng Google Drive
from google.colab import drive
drive.mount('/content/drive')
```

```python
# Bài 1: HHO (đường dẫn đầy đủ, kết quả lưu thẳng vào Drive)
!python /content/drive/MyDrive/TTNT/code/hho_path_planning.py \
  --runs 10 --iters 300 --outdir /content/drive/MyDrive/TTNT/code/ketqua_b1
```

```python
# Bài 2: TLBO
!python /content/drive/MyDrive/TTNT/code/tlbo_color_quantization.py \
  --runs 10 --iters 150 --sample 3000 --outdir /content/drive/MyDrive/TTNT/code/ketqua_b2
```

```python
# Xem hình kết quả
from IPython.display import Image, display
display(Image('/content/drive/MyDrive/TTNT/code/ketqua_b1/path_result.png'))
display(Image('/content/drive/MyDrive/TTNT/code/ketqua_b2/result_K16.png'))
```

Nếu bạn truyền ảnh bằng `--map-image` hoặc `--image`, hãy dùng **đường dẫn đầy đủ** như trên. Nếu chỉ ghi tên file, chương trình sẽ tìm trong thư mục hiện tại của Colab (thường là `/content`).

---

## Kết quả mẫu

Các số dưới đây lấy từ các lần chạy thật của mã nguồn trong repo. Kết quả có thể lệch nhẹ nếu phiên bản thư viện khác nhau.

### Bài 1: HHO, bản đồ mặc định

Cấu hình: bản đồ 100x100, 8 vật cản tròn, S = (5, 5), G = (95, 95), khoảng an toàn 1.0; 5 waypoint, quần thể 50, 500 vòng lặp, 30 lần chạy.

| Chỉ số | Giá trị |
|---|---|
| Cận dưới (đường thẳng S-G) | 127.28 |
| A\* (lưới 1x1, 8 hướng) | 138.99 |
| Tỉ lệ thành công (không va chạm) | **24/30** |
| Độ dài tốt nhất | **134.20** (ngắn hơn A\* 3.45%) |
| Mean / Std / Worst (24 lần thành công) | 169.76 / 36.32 / 290.31 |
| Thời gian | khoảng 5.5 giây mỗi lần chạy |

![Kết quả Bài 1](bai1_hho_duong_di_robot/ketqua/path_result.png)

HHO tìm được đường ngắn hơn A\* vì đi theo đường thẳng tự do, còn A\* chỉ đi 8 hướng trên lưới. Kết quả giữa các lần chạy dao động mạnh vì bản đồ có nhiều "hành lang" khác nhau, mỗi lần chạy có thể kẹt ở một hành lang.

### Bài 2: TLBO so với K-means, ảnh mẫu astronaut

Cấu hình: quần thể 30, 150 vòng lặp, 10 lần chạy mỗi K, lấy mẫu 3000 pixel khi tối ưu. PSNR tính trên toàn ảnh (dB, càng cao càng tốt).

| K | Tỉ lệ nén | TLBO (mean ± std) | K-means (mean ± std) |
|---|---|---|---|
| 4 | 12 lần | 19.83 ± 0.07 | 19.78 ± 0.12 |
| 8 | 8 lần | 23.26 ± 0.23 | 23.84 ± 0.06 |
| 16 | 6 lần | 25.32 ± 0.27 | 27.46 ± 0.11 |
| 32 | 4.8 lần | 27.52 ± 0.21 | 30.59 ± 0.06 |

![Kết quả Bài 2, K = 16](bai2_tlbo_nen_mau_anh/ketqua/result_K16.png)

TLBO ngang K-means ở K = 4, nhưng kém hơn từ K = 8 trở lên và khoảng cách tăng theo K. Số chiều của bài toán là 3K, và đồ thị hội tụ cho thấy TLBO chưa hội tụ hẳn sau 150 vòng lặp. Tăng `--iters` sẽ thu hẹp khoảng cách nhưng chạy lâu hơn. Trong ứng dụng thật, K-means hoặc median cut nhanh và tốt hơn TLBO; bài này có giá trị để nghiên cứu hành vi của metaheuristic tổng quát.

---

## Hạn chế

- **Bài 1: tỉ lệ thành công giảm mạnh khi bản đồ có lối đi hẹp hoặc nhiều vật cản.** Trong các thử nghiệm bổ sung (số lần chạy ít nên chỉ mang tính tham khảo): bản đồ JSON mẫu thành công 1/8, sơ đồ kho hàng (`kho_hang.png`) thành công 1/10, bản đồ ảnh tự vẽ 2/20. Khi thành công, đường tìm được thường dài hơn A\* trừ những lần "may mắn". Nếu gặp tình huống này, hãy tăng `--m`, `--pop`, `--iters` và chạy nhiều lần.
- **Bài 1: vật cản quá mảnh có thể bị bỏ sót.** Việc kiểm tra va chạm lấy mẫu dọc đoạn đường; khi dùng `--max-size`, đường rất mảnh có thể biến mất. Hãy vẽ vật cản đủ dày.
- **Bài 1: bước đối chiếu A\* dùng lưới thô** (tối đa khoảng 150 ô mỗi chiều) với bản đồ lớn, nên độ dài A\* chỉ là mốc tham khảo.
- **Bài 2: TLBO chưa hội tụ hẳn ở K lớn** với số vòng lặp mặc định, và chậm hơn K-means nhiều lần.
- Kết quả thí nghiệm chỉ trên **một bản đồ cố định và một ảnh mẫu**, số lần chạy 10-30. Cần thử thêm nhiều bản đồ và ảnh khác nhau trước khi kết luận chung.

## Xử lý lỗi thường gặp

| Lỗi | Nguyên nhân và cách sửa |
|---|---|
| `FileNotFoundError ... No such file or directory` | Sai đường dẫn ảnh, hoặc tên file có dấu tiếng Việt. Đổi tên ảnh không dấu và dùng đường dẫn đầy đủ |
| `S hoặc G nằm trong vật cản` | Đổi `--start` / `--goal` sang chỗ trắng, hoặc giảm `--margin` |
| Không có lần chạy nào thành công | Tăng `--iters`, `--pop`, `--m`; kiểm tra bản đồ có lối đi đủ rộng không |
| Đường đi không "thấy" vật cản | Kiểm tra `--threshold` và ảnh sau xử lý (`map_used.png`); dùng `--crop-auto --max-size 200` cho ảnh lớn |
| `ModuleNotFoundError` | Chạy `pip install -r requirements.txt` |

---

## Tài liệu tham khảo

- R. V. Rao, V. J. Savsani, D. P. Vakharia, *Teaching-learning-based optimization: A novel method for constrained mechanical design optimization problems*, Computer-Aided Design, 43(3), 2011.
- A. A. Heidari, S. Mirjalili, H. Faris, I. Aljarah, M. Mafarja, H. Chen, *Harris hawks optimization: Algorithm and applications*, Future Generation Computer Systems, 97, 2019.

> Hãy đối chiếu lại thông tin trích dẫn (tên bài, số trang) trước khi đưa vào báo cáo chính thức.

## Tác giả

Nhóm thực hiện: *(điền tên các thành viên)* · Môn học: *(điền tên môn)* · Giảng viên: *(điền tên)*

## Giấy phép

*(Chọn giấy phép phù hợp, ví dụ MIT, hoặc xóa mục này.)*
