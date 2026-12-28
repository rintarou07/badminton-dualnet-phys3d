# Badminton-DualNet-Phys3D

Hệ thống AI tự huấn luyện (không dùng MediaPipe, YOLO, OpenPose hay detector dựng sẵn) tạo bản đồ nhiệt hoạt động 2 VĐV cầu lông trên mặt sân chuẩn BWF `6.10 m × 13.40 m` từ video 1 camera góc nghiêng, kết hợp hiệu chỉnh hình học 3D và vật lý sửa bật nhảy.

## Thành viên & Liên kết

- **Họ tên:** *(Điền họ tên)* — **MSSV:** *(Điền MSSV)*
- **Link Data Train:** *(Điền link Google Drive / Roboflow chứa tập huấn luyện)*
- **Video Demo (< 2 phút, 1080p H.264):** [Xem / Tải `demo_dual_window.mp4`](https://github.com/rintarou07/badminton-dualnet-phys3d/releases/download/v1.0/demo_dual_window.mp4) *(bản lưu trong repo: [`assets/demo_dual_window.mp4`](assets/demo_dual_window.mp4))*

## Video Demo

*(Nhấn vào ảnh bên dưới để mở/tải video demo 2 cửa sổ `1080p H.264`, dài `01:55` ở tốc độ `1x REALTIME`)*

[![Badminton-DualNet-Phys3D Demo](assets/demo_preview.jpg)](https://github.com/rintarou07/badminton-dualnet-phys3d/releases/download/v1.0/demo_dual_window.mp4)

---

## Kiến trúc & Cơ chế xử lý từng vấn đề

| Tầng | Mô hình / Công nghệ sử dụng | Vấn đề thực tế cần giải quyết | Cách xử lý |
| :--- | :--- | :--- | :--- |
| **1. Định vị sân & Hiệu chỉnh 3D** | `CourtNet` (`MobileNetV3-Large + CoordConv + FPN + Sigmoid`, 11 kênh) + RANSAC + `Guarded Line Snapping` + `H3D 3-Tier` | Góc quay nghiêng, góc sân bị VĐV che khuất, video dính cảnh cận mặt/replay, thiếu chiều cao `Z` để sửa lỗi nhảy. | Dự đoán 8 giao điểm mặt sàn + 3 điểm đỉnh lưới (`1.55 m`), lọc cảnh không có sân bằng ngưỡng tin cậy + sai số chiếu ngược RANSAC, gom trung vị theo từng cảnh tĩnh, bám lại vạch sơn trắng, rồi giải vị trí camera `(Cx, Cy, hc)` (có dự phòng ống kính tele và 2D thuần). |
| **2. Tìm chân & hông VĐV** | `FootNet` (`MobileNetV2 + CoordConv + FPN + Sigmoid`, 4 kênh) + `Court-ROI (384×288)` + `Half-Court Mask` + `Safe Local 5×5` | Khán giả/trọng tài gây nhiễu; VĐV sân xa nhỏ khó thấy; 2 VĐV đấu sát lưới dễ bị nhận nhầm lẫn nhau. | Cắt sát vùng sân (`Court-ROI`) để phóng to VĐV và loại nền thừa. Dự đoán 4 điểm `[Near_Foot, Near_Hip, Far_Foot, Far_Hip]`, áp mặt nạ nửa sân thích ứng theo chiều cao nhảy + loại trùng 2 VĐV, giải mã tọa độ dưới mức pixel bằng trung bình có trọng số `5×5` không âm. |
| **3. Phát hiện & sửa lỗi bật nhảy** | Bộ lọc `Savitzky-Golay` (`poly=1`) + Khớp Parabol trọng lực `g ≈ 9.81 m/s²` + `Crouch/Lunge Veto` + Nội suy Định luật I Newton + `H3D Z(t)` | Khi VĐV nhảy lên (`Z > 0`), chiếu phẳng 2D kéo bàn chân lệch về phía trước (VĐV sân gần bị văng xuyên lưới `Y > 6.70 m`). Ngoài ra pha lao lưới phanh gấp dễ bị nhận nhầm thành nhảy. | Tách phần dư quỹ đạo khỏi xu hướng chạy nền để bắt đúng cả nhảy tiến/lùi, kiểm tra vòm parabol theo trọng lực, dùng tỷ lệ khoảng cách `hông–chân` chuẩn hóa phối cảnh để loại pha lao lưới chùng gối (có miễn trừ khi nhảy co gối mạnh). Tọa độ mặt sàn sửa bằng nội suy thẳng đều giữa 2 điểm giậm/đáp; độ cao `Z(t)` dùng để dựng AR 3D. |
| **4. Lọc trận & Xuất Heatmap / Demo** | `Active-Play Filter` (`>= 3.0s`) + `Jersey Re-ID` + `2D Gaussian KDE (σ = 20 cm)` + `OpenCV` & `FFmpeg (H.264)` | Thời gian chết (nhặt cầu, lau mồ hôi) làm loãng heatmap; đổi sân giữa hiệp; halo KDE bị lem ra ngoài viền sân. | Tự bỏ đoạn 2 VĐV đứng yên kéo dài, chỉ tích lũy mật độ và cắt gọn 100% trong khung sân `6.10 × 13.40 m`, vẽ kèm quỹ đạo di chuyển gần nhất, xuất ảnh PNG và (khi cần) video demo 2 cửa sổ `1080p H.264`. |

---

## Cấu trúc thư mục

```text
├── assets/
│   ├── demo_dual_window.mp4       # Video demo 2 cửa sổ (1080p H.264, < 2 phút)
│   ├── demo_preview.jpg           # Ảnh xem trước giao diện demo
│   └── heatmap_demo.png           # Ảnh bản đồ nhiệt đầu ra (sigma = 20 cm)
├── checkpoints/
│   ├── court_net_best.pt          # Model CourtNet đã train (11 điểm sân + lưới)
│   └── foot_net_stage2_best.pt    # Model FootNet đã train (4 điểm chân + hông)
├── configs/config.yaml            # Toàn bộ siêu tham số hình học, vật lý và heatmap
├── src/
│   ├── models/                    # Kiến trúc CourtNet & FootNet
│   ├── geometry/                  # Chuẩn sân BWF, hiệu chỉnh H3D, sửa nhảy
│   ├── tracking/                  # KDE Heatmap trong sân, lọc Active-Play, Re-ID
│   ├── demo/                      # Vẽ AR 3D và xuất video demo 2 cửa sổ
│   └── utils/                     # Xử lý heatmap, đọc/ghi video, config
├── tests/                         # 10 unit test kiểm chứng toán học & GPU
├── run_pipeline.py                # Chạy trọn pipeline từ video -> heatmap (+ video demo tùy chọn)
├── train_court.py                 # Train CourtNet
├── train_foot.py                  # Train FootNet (Stage 1 / Stage 2)
└── evaluate.py                    # Đo các chỉ số định lượng (MAE, MEE, PCK, F1, FPS)
```

---

## Cài đặt

Yêu cầu Python `3.12`, GPU CUDA (khuyên dùng) và `ffmpeg` (để tự nén video demo sang H.264):

```bash
pip install -r requirements.txt
```

Chạy kiểm thử đơn vị (`10/10` test):

```bash
pytest tests/ -v
```

---

## Hướng dẫn chạy Pipeline

### 1. Chạy mặc định (chỉ xuất Ảnh Heatmap + Số liệu thống kê + Tọa độ)

```bash
python run_pipeline.py --video path/to/match.mp4
```

Mặc định lệnh trên chạy nhanh (không render video) và lưu vào `outputs/<ten_file_video>/`:
- `heatmap_active_h3d.png` — Bản đồ nhiệt chính (chỉ tính pha đánh bóng thật, đã sửa nhảy và cắt gọn trong sân).
- `heatmap_full_10min_h3d.png` & `heatmap_active_raw2d.png` — Bản đồ nhiệt toàn trận và bản 2D thô để đối chiếu.
- `pipeline_summary.json` — Quãng đường chạy, số cú nhảy, độ cao nhảy, tỷ lệ vùng sân, FPS.
- `tracks.npz` & `shot_calibrations.json` — Tọa độ từng khung hình và tham số hiệu chỉnh sân.

### 2. Tạo thêm Video Demo 2 cửa sổ (thêm cờ `--export-video`)

```bash
python run_pipeline.py --video path/to/match.mp4 --export-video
```

Khi thêm `--export-video`, hệ thống xuất thêm file `demo_dual_window.mp4` (`1920×1080 H.264`, `< 2 phút`: trái là video gốc + lưới AR 3D + quỹ đạo sàn + trạng thái nhảy, phải là heatmap tích lũy trực tiếp).

### 3. Các tham số tùy chọn (`parameters`)

| Tham số | Mặc định | Tác dụng |
| :--- | :--- | :--- |
| `--video <path>` | *(bắt buộc)* | Đường dẫn tới video trận cầu lông gốc (`.mp4`, `.mkv`, `.mov`). |
| `--out-dir <dir>` | `outputs/<ten_video>` | Thư mục lưu kết quả đầu ra. |
| `--export-video` | `False` | Bật xuất thêm video demo 2 cửa sổ `demo_dual_window.mp4` (`1080p H.264`). |
| `--demo-duration <giây>` | `105.0` | Thời lượng tối đa của `demo_dual_window.mp4` khi dùng `--export-video` (tự tua nhanh đoạn thường, phát `1x` ở pha nhảy). |
| `--max-frames <số>` | `None` (hết video) | Giới hạn số frame xử lý để chạy thử nhanh (vd: `3600` frame ≈ 2 phút ở 30 FPS). |
| `--full-heatmap` | `False` | Cộng dồn heatmap trên mọi frame có sân thay vì chỉ lọc pha đánh bóng thật. |
| `--from-tracks` | `False` | Bỏ qua bước chạy AI, dựng lại ảnh heatmap (và xuất video nếu kèm `--export-video`) từ `tracks.npz` đã có sẵn. |
| `--court-ckpt <path>` | `checkpoints/court_net_best.pt` | Chỉ định file trọng số `CourtNet` khác. |
| `--foot-ckpt <path>` | `checkpoints/foot_net_stage2_best.pt` | Chỉ định file trọng số `FootNet` khác. |

Ví dụ xuất cả ảnh heatmap + video demo dài tối đa 90 giây vào thư mục riêng:

```bash
python run_pipeline.py --video match.mp4 --export-video --demo-duration 90 --out-dir outputs/my_demo
```

Ví dụ đã chạy mặc định xong (có `tracks.npz`), sau đó muốn xuất thêm video demo mà không cần chạy lại AI:

```bash
python run_pipeline.py --video match.mp4 --from-tracks --export-video
```

### 4. Huấn luyện lại model (khi có bộ dữ liệu)

```bash
python train_court.py --epochs 55
python train_foot.py --stage 1 --epochs 55
python train_foot.py --stage 2 --epochs 30
```

---

## Kết quả thực nghiệm chính (Trận Test độc lập 10 phút)

- **CourtNet + Line Snapping + H3D:** `MAE = 0.96 px` (Val 10 trận chưa thấy) / `0.77 px` (sân Test độc lập, hệ `512×288`), `PCK@8px = 100%`, `Broadcast Cut Filter F1 = 1.000`, `Tier 1 H3D = 100%`.
- **FootNet + DualNet-Phys3D (145 frame Gold Test):** `PCK@0.50m = 92.39%`, `MEE sân gần = 0.146 m`, `MEE sân xa = 0.364 m`, `MEE khi nhảy` giảm từ `1.501 m` → `0.463 m`, tỷ lệ tràn lưới `0.00%`.
- **Phát hiện nhảy (60 sự kiện kiểm chuẩn):** `Crouch/Lunge Veto` tăng `Precision` từ `50.0%` → `88.24%` (`F1 = 81.08%`).
- **Tốc độ (RTX 4060 Laptop 8GB, FP16):** `344.6 FPS` (model) / `122.5 FPS` (pipeline đầy đủ).
