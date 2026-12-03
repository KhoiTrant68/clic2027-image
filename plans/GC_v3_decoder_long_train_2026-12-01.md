# GC v3: train dài cho decoder (01/12/2026)

**Mục tiêu:** đưa GC từ mức hiện tại (Elo ước lượng 1620 / 1808 / 1999) lên gần Vcoder 2025 (1929 / 2127 / 2247) trước khi khóa decoder cho vòng validation vào **01/03/2027**.

**Máy:**
- **A30 24 GB** ở một nơi khác, không nối mạng với lab09. Mọi việc train, đo Elo và cắt crop cho blind test đều chạy ngay trên A30. Code, dữ liệu và trọng số đi sang trong **một gói duy nhất**. Chiều ngược lại chỉ gửi về các file nhỏ (bảng Elo, metrics, log), giống bước D. Model không phải chép đi chép lại.
- **lab09 GPU 6** chỉ làm những việc không cần kết quả của A30: sửa phân bổ bit (P0.2) và thử stage `align`.

**Nguyên tắc chung:**
- Mỗi quyết định được đo bằng Elo ước lượng qua pipeline nộp bài thật (`experiments/gc_v2/measure/run_measure.sh`).
- Với các thay đổi về GAN, phải thêm blind test, vì Q̂ v0 chỉ khớp với người chấm khoảng 81%.

## 1. Đầu vào

**Model v1 cuối** (rd 200k → gan 300k → rate 50k, trên H100), đo ngày 30/11, kết quả ở `gcv1/measure/rate50k_final_b`:

| Ngân sách | bpp thật | Elo ước lượng | so với Vcoder |
|---|---:|---:|---:|
| 0,075 | 0,0716 | 1620 | −309 |
| 0,15 | 0,1371 | 1808 | −319 |
| 0,3 | 0,2670 | 1999 | −248 |

**Entropy model** (bước D và D6/D7, BD-rate so với D3r chạy cùng máy lab09):

| Run | Cấu hình | Q̂ v0 | LPIPS | Kết luận |
|---|---|---:|---:|---|
| D7 | E1/E2 + 10 slice × 32, **không CCA** | −6,1% | −4,8% | **qua cổng; dùng làm entropy cho v3** |
| D6 | D3 + g_s v2 | −4,3% | 0,0% | trượt ở LPIPS. Chỉ đo ở stage rd, nên chưa nói được gì về texture GAN (mục 3) |

- **CCA có hại.** Trước đây 10 slice chỉ bù lại thiệt hại do CCA gây ra.
- **Sai số giữa hai máy là ±2%:** chạy lại D3 trên lab09 cho kết quả lệch +2,4% / +1,7% so với bản A30. Vì vậy chỉ so các run chạy trên cùng một máy.

**Ba nghi vấn chính về decoder** (đều chưa kiểm chứng):
1. **Train quá ngắn.** v1 chỉ có 550k bước, toàn bộ trên 16k patch. Đội HIT ở CLIC 2024 báo cáo khoảng 2M bước.
2. **Loss lệch về MSE.** k_M ≈ 152 trên ảnh [0,1]:
   - với MSE ≈ 0,0025, phần MSE trong loss ≈ 0,38;
   - phần LPIPS ≈ 0,1;
   - phần GAN ≈ 0,15 · β · softplus ≈ 0,05.
3. **β lúc train lệch với β lúc dùng.** Lúc train β lấy đều trong [0,1] (`train.py:266`), và trọng số GAN nhân với β. Lúc nộp bài lại luôn giải mã với β = 1 (`alloc.betas = [1.0]`), tức là chạy ở rìa phân bố đã train.

**Tốc độ train đo được:**

| Máy | Stage rd | Stage gan |
|---|---|---|
| A30 (1 run) | v1 6,6 it/s; D3 3,9 it/s; g_s v2 2,9 it/s | chưa đo; ước lượng khoảng 0,67× tốc độ rd, như tỉ lệ trên H100 |
| H100 v1 (một mình) | 15 it/s | 10 it/s |

**VRAM stage gan** (đo trên lab09 ngày 01/12): cấu hình D7 với batch 16, crop 256 dùng 9,4 GB; g_s v2 dùng 10,1 GB; g_s v2 với batch 8, crop 512 dùng 13,2 GB. A30 24 GB chạy được tất cả, và chạy được 2 run song song.

**Phát hiện ngày 01/12: GAN có thể đang làm hại.** Model D7 chỉ train stage rd 100k bước (không GAN), đo bằng pipeline nộp bài với phân bổ bit mới, có Elo ước lượng **1645 / 1875 / 2090**. v1 cuối có GAN, đo cùng cách, chỉ được 1626 / 1821 / 2019. PSNR ở 0,3 bpp là 30,7 so với 28,9.
- Có hai khả năng: stage GAN hiện tại làm giảm chất lượng, hoặc Q̂ v0 thiên về độ trung thực.
- Gói A30 vì vậy đo luôn B1 và B2 (không GAN) làm đối chứng, và có thêm study blind **B1-vs-G0**.
- Nếu người chấm cũng thích bản không GAN, pha 2 phải xét lại vai trò của GAN (β nhỏ, k_G nhỏ, hoặc bỏ GAN) trước khi chạy run dài.

## 2. Pha 0 (01–07/12): việc rẻ, làm trước

| # | Việc | Ở đâu | Vì sao |
|---|---|---|---|
| P0.1 | **Đo trên A10G** (trang Tasks ngày 01/12 ghi GPU chấm là A10G 24 GB, không phải L4) cho v1 cuối và một decoder D7 (gói `handoff/l4_bench`). Nguồn: thuê AWS g5.xlarge theo giờ | A10G | Quyết định có còn chỗ cho g_s lớn hơn không. Trên A30, giải mã D7 mất khoảng 0,43 s/ảnh (13 s cho 30 ảnh). A10G có lẽ chậm hơn A30 một chút; mục tiêu nội bộ là 20 s. **Chưa có số A10G thì chưa được chốt g_s v2.** |
| P0.2 | **Xong 01/12.** Encoder giờ lặp theo số byte thật thay vì byte ước lượng (ước lượng cao hơn thực tế 3–11%), nên bs.zip dùng 99,9% ngân sách thay vì 96 / 92 / 89%. Đo trên v1 cuối: Elo +6 / +13 / +20 (1626 / 1821 / 2019); decoder giữ nguyên từng byte, kiểm khớp bit đủ 30/30. Chi tiết ở `gcv3/alloc_fix/REPORT.md` | lab09 | Đã có trong code của gói A30 |
| P0.3 | **Thêm dữ liệu train.** Ứng viên: Flickr2K (2.650 ảnh) và một phần LSDIR. Cần kiểm giấy phép, dung lượng đĩa trên A30, rồi cắt patch 512 bằng `prep_patches` (seed cố định) | A30 | Train 1M bước × batch 16 trên 16k patch là khoảng 1.000 lượt qua bộ dữ liệu, dễ học thuộc |
| P0.4 | **Train base rd cho pha 1**: B1 = cấu hình D7 rd 200k (khoảng 14 giờ), B2 = D7 + g_s v2 rd 200k (khoảng 19 giờ). Hai run chạy song song | A30 | Là bước đầu của gói A30, chạy ngay khi gói tới nơi. Train trên lab09 thì nhanh hơn, nhưng sẽ phải gửi model sang lần thứ hai |
| P0.5 | **Nộp thử v1 cuối**, khoảng giữa tháng 12 | server CLIC | Kiểm gói, `bs.zip` và cách tính byte trên server thật (`docs/GC_HUONG_DAN.md` mục S1) |

## 3. Pha 1 (08–21/12): thử từng thay đổi cho decoder với GAN ngắn

**Quy trình chung:**
- Mỗi run: gan 100k bước, rồi rate 30k bước, khởi động từ base rd ở P0.4.
- Đo ngay trên A30 bằng `run_measure.sh` (Elo ước lượng ở 3 ngân sách). Run nào thắng thì cắt 60 crop trên A30 rồi gửi về để làm blind test với G0 (công cụ blind score).
- Mỗi lần chỉ đổi một yếu tố so với G0. Mọi run chạy trên A30 để so cùng máy.

| Run | Thay đổi so với G0 | Base | Giả thuyết |
|---|---|---|---|
| G0 | không đổi: cấu hình D7, g_s v1, loss v1 | B1 | mốc so sánh |
| G1 | g_s v2 | B2 | decoder lớn hơn tái tạo texture tốt hơn ở stage gan |
| G2 | k_M × 0,5 | B1 | MSE đang lấn át LPIPS và GAN |
| G3 | β lệch về 1: 50% mẫu dùng β = 1, phần còn lại lấy đều trong [0,1]. **Cần sửa code** (`train.py:266`, thêm cờ `loss.beta_one_prob`) | B1 | train đúng chế độ dùng lúc nộp bài |
| G4 | batch 8, crop 384 (số pixel mỗi batch gần như không đổi) | B1 | crop lớn cho discriminator và g_s thêm ngữ cảnh |
| G5 | k_G 0,3 (gấp đôi) | B1 | tăng độ thật (realism) |

**Thời gian:**
- Một run gan trên A30 mất khoảng 2–2,6 it/s, tức 11–14 giờ cho 100k bước, cộng khoảng 3 giờ cho stage rate.
- Chạy 2 run song song thì 6 run mất khoảng 4 ngày.
- Đo Elo trên A30 mất khoảng 45–60 phút mỗi run; script tự đo ngay sau khi train xong.

**Cổng giữ một thay đổi:**
- Elo ước lượng trung bình 3 ngân sách tăng ít nhất 20 so với G0, và không ngân sách nào giảm quá 10.
- Thắng hoặc hòa G0 trong blind test.
- G1 thêm một điều kiện: thời gian giải mã trên A10G (P0.1) vẫn ≤ 20 s cho 30 ảnh.

**Chọn cấu hình chung:**
- Các thay đổi qua cổng được gộp thành cấu hình v3.
- Nếu cả G2 và G5 cùng qua, chạy thêm G2+G5, vì hai thay đổi này cùng tác động vào cân bằng loss.

## 4. Pha 2 (22/12 – khoảng 08/02): run dài

**Lịch train:**
- **rd:** dùng tiếp base B1 hoặc B2, train thêm tới 300k nếu dữ liệu mới (P0.3) đã sẵn.
- **gan: 1M bước.** Với g_s v2 ở khoảng 2 it/s là khoảng 6 ngày; với g_s v1 ở khoảng 2,6 it/s là khoảng 4,5 ngày.
- **rate: 100k bước.**

Tổng cộng khoảng 7–9 ngày A30 cho một lượt. Quỹ thời gian cho phép một lượt chính, một lượt sửa nếu cần, và một lượt dự phòng.

**Mốc đo:**
- Ở gan 200k, 500k và 1M, cùng sau stage rate: đo Elo ước lượng ngay trên A30. Mỗi lần đo dừng train khoảng 1 giờ, hoặc chạy song song nếu VRAM đủ.
- Ở gan 500k và bản cuối: thêm blind test với v1 cuối và với Vcoder (crop).

**Luật dừng:**
- **Gan 200k:** nếu Elo ước lượng trung bình chưa hơn v1 cuối ít nhất 40, dừng lại tìm lỗi trước khi train tiếp. Lúc đó run dài đã có nhiều bước hơn và cấu hình tốt hơn v1, nên phải thấy lợi rồi.
- **Gan 500k:** nếu đường Elo đã phẳng (tăng dưới 10 giữa hai mốc), chuyển sang stage rate sớm và dùng thời gian còn lại cho lượt sửa.

**Song song trên lab09** (GPU 6), không chặn run dài:
- Thử phân bổ bit (P0.2). Bản sửa được gửi sang A30 dưới dạng một bản vá nhỏ.
- Thử stage `align` (Q̂ v2 làm reward), nếu còn thời gian.

## 5. Pha 3 (09/02 – 01/03): khóa và đóng gói

1. Chọn checkpoint cuối theo Elo ước lượng và blind test.
2. Đóng gói decoder, kiểm khớp bit trên A10G (`scripts/gc/l4_verify.sh`), và đo thời gian trên A10G với 30 ảnh, tính cả thời gian tải model.
3. Nộp lên server validation trước 22/02 để còn một tuần sửa lỗi.
4. Giữ v1 cuối làm bản dự phòng đã kiểm, phòng khi run dài thất bại.

## 6. Rủi ro

| Rủi ro | Hệ quả | Cách giảm |
|---|---|---|
| A10G chậm hơn ước lượng | không dùng được 10 slice và g_s v2 | làm P0.1 ngay; nếu cần, quay về 5 slice hoặc g_s v1, và tối ưu phần entropy (đang chiếm khoảng 75% thời gian giải mã) |
| Q̂ v0 đánh giá sai các thay đổi về GAN | chọn sai cấu hình | blind test ở các mốc của pha 1 và pha 2 |
| A30 bị ngắt hoặc thu hồi | mất thời gian train | checkpoint `last.pt` mỗi 15 phút; chạy lại đúng lệnh là train tiếp |
| Kết quả giữa hai máy lệch nhau (±2%) | so nhầm | pha 1 và pha 2 train và đo hoàn toàn trên A30 |
| A30 ở xa, chỉ trao đổi qua người chạy | chậm phản hồi, dễ chép sai | gói tự chạy hết các bước; `status.sh` in một bảng ngắn để gửi về; kiểm checksum khi nhận gói |
| Dù train dài vẫn không đuổi kịp Vcoder | không thắng | quyết định ở mốc gan 500k (khoảng giữa tháng 1): nếu vẫn kém Vcoder hơn 150 Elo, bàn lại hướng đi trước khi tốn nốt quỹ thời gian |

## 7. Việc cần chuẩn bị cho A30

Sau khi kế hoạch được duyệt, mình sẽ chuẩn bị gói `handoff/gcv3_a30`. Gói dùng lại dữ liệu đã có trên A30 từ bước D, và gồm:
- bản chụp code (D7 cộng cờ `beta_one_prob`);
- cấu hình B1, B2 và G0–G5;
- bộ đo Elo: pipeline encode, package, verify; Q̂ v0; các mốc VTM, Vcoder và mix cũ; trọng số metric;
- script cắt crop cho blind test;
- script chạy theo thứ tự B1/B2 → G0–G5 (2 run song song) → đo, có resume;
- `status.sh` in bảng Elo ngắn để gửi về;
- `HUONG_DAN.md`, viết giống gói bước D.

Gói chưa gồm dữ liệu mới (P0.3); phần đó tải và cắt trực tiếp trên A30 bằng script.
