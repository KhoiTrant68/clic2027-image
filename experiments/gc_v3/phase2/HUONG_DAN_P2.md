# GC v3 pha 2: run dài trên A30

Theo `plans/GC_v3_decoder_long_train_2026-12-01.md`, mục 4. Mỗi run gồm ba stage: rd (giữ nguyên base 200k của pha 1, hoặc train tiếp nếu có dữ liệu mới) → gan 1M bước → rate 100k bước. Một run chiếm một GPU, mất khoảng 7–9 ngày. Hai A30 chạy được hai run cùng lúc: run chính và một lượt dự phòng hoặc biến thể.

Các script nằm trong `phase2/`, đặt cạnh gói pha 1. Chúng dùng chung `measure.sh`, `weights/` và base `work/B1`, `work/B2` của pha 1. **Code train và code đo giữ nguyên, không sửa.**

## 1. Tạo cấu hình từ kết quả pha 1

Mỗi job pha 1 chỉ khác G0 ở một yếu tố. `make_p2_cfg.py` gộp các yếu tố của những job đã qua cổng vào G0. Nếu có `gs_version = 2` (G1), base là B2; còn lại base là B1.

```bash
cd ~/gcv3/gcv3_a30 && python3 phase2/make_p2_cfg.py --name V3A --with G2 --with G5
```

- Có thể dùng `--with` nhiều lần, chọn trong G1 đến G5. Nếu hai job đặt cùng một khóa với hai giá trị khác nhau, script báo lỗi.
- `--gan-steps 0` cho ra một run không có GAN (rd → rate). Dùng tùy chọn này nếu blind test B1-vs-G0 cho thấy GAN làm hại.
- `--rd-steps 300000 --extra-dir /đường/dẫn/patch_mới`: train tiếp base từ 200k lên 300k, kèm dữ liệu mới (P0.3).
- `--set khóa=giá_trị_JSON` để đặt một giá trị bất kỳ, ví dụ `--set loss.k_gan=0.2`.
- Mỗi tên gắn với đúng một cấu hình. Đổi cấu hình thì phải đặt tên mới.

## 2. Chạy

Chạy trong tmux, mỗi run trên một GPU:

```bash
tmux new -d -s p2a "cd ~/gcv3/gcv3_a30 && phase2/run_p2.sh V3A ~/stepd/data 2 ~/stepd/env/bin/python 2>&1 | tee -a p2logs/V3A.run.log; bash"
```

Nếu bị ngắt (container dừng, Ctrl-C), chạy lại đúng lệnh trên. Train tiếp từ `last.pt`, được lưu mỗi 15 phút và mỗi 5.000 bước. Các mốc đã chụp và các lần đo đã xong được bỏ qua.

**Script tự làm:**

1. Train stage gan từ model rd của base.
2. Ở **gan 200k và 500k**, chép `last.pt` (được lưu đúng ở các bước này) sang `p2work/NAME/snap/`, rồi đo Elo bằng `measure.sh` trong khi train vẫn chạy. Kết quả ghi vào `p2meas/NAME/gan200k/`, `gan500k/`.
3. **Cổng ở 200k:** Elo trung bình phải hơn v1 cuối (1626 / 1821 / 2019, đo trên lab09) ít nhất 40. Nếu không đạt, stage gan dừng lại (vẫn chạy tiếp được) và script thoát với dòng `HOLD`. Lúc đó cần người xem lỗi. Muốn train tiếp bất chấp, chạy lại với `P2_IGNORE_200K=1` đặt trước lệnh.
4. **Ở 500k:** nếu Elo trung bình tăng dưới 10 so với mốc 200k, stage gan dừng tại 500k và stage rate bắt đầu từ EMA của mốc 500k. Nếu khi đó vẫn kém Vcoder 2025 hơn 150 Elo, script in cảnh báo nhưng không dừng; cần bàn lại hướng đi (kế hoạch, mục 6).
5. Gan đủ 1M bước thì đo thêm mốc `gan1000k`. Sau đó chạy stage rate 100k bước rồi đo bản cuối (`final`). Khi xong, script in dòng `P2_DONE`.

**Tùy chỉnh bằng biến môi trường** (đặt trước lệnh):

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `MEAS_GPU` | GPU đang train | GPU dùng để đo |
| `REF_ELO` | `1626,1821,2019` | Elo của v1 cuối, dùng cho cổng 200k |
| `GATE200` | 40 | mức Elo phải vượt v1 cuối ở mốc 200k |
| `PLATEAU` | 10 | dưới mức này thì coi đường Elo là phẳng |
| `MILESTONES` | `200000,500000` | hai mốc đo; phải chia hết cho `train.ckpt_every` (5.000) |

## 3. Theo dõi và gửi lại

```bash
cd ~/gcv3/gcv3_a30 && python3 phase2/status_p2.py
```

Lệnh này in bước, it/s và bpp của từng stage, bảng Elo theo mốc (so với v1 cuối và Vcoder), cùng các quyết định đã tự đưa ra. Hãy gửi lại kết quả của lệnh này.

**Lưu ý:**
- Thời gian giải mã trong `bench.log` được đo khi GPU đang train, nên chỉ để tham khảo. Số thật phải đo trên A10G (P0.1).
- Mỗi mốc tốn khoảng 1,5 GB đĩa (snapshot cộng ảnh đo). Mỗi run cần khoảng 10 GB, nên hãy kiểm tra đĩa trước khi chạy hai run.
- Blind test ở mốc 500k và bản cuối dùng `repo/experiments/gc_backbone/blind_crops.py`, giống `blind.sh`, với các thư mục `p2meas/NAME/<mốc>/qhat/q015/recon`.
