# GC v3 pha 1 trên máy A30

**Mục đích.** Chọn những thay đổi đáng giữ cho decoder trước khi chạy run train dài. Kế hoạch đầy đủ ở `plans/GC_v3_decoder_long_train_2026-12-01.md` trong gói, mục P0.4 và mục 3. Gói chạy được trên bất kỳ máy GPU ≥ 24 GB nào, không chỉ A30.

Gói gồm 8 job:

| Job | Nội dung | Khởi động từ |
|---|---|---|
| B1 | base rd 200k: entropy D7 (E1/E2, 10 slice × 32, không CCA), g_s v1 | đầu |
| B2 | như B1 nhưng dùng g_s v2 | đầu |
| G0 | mốc: gan 100k + rate 30k, loss v1 | B1 |
| G1 | g_s v2 | B2 |
| G2 | k_MSE × 0,5 | B1 |
| G3 | 50% mẫu train ở β = 1 (β dùng khi nộp bài) | B1 |
| G4 | crop 384, batch 8 | B1 |
| G5 | k_GAN 0,3 (gấp đôi) | B1 |

Sau khi train xong, **mọi job** (kể cả B1 và B2) tự đo theo đúng cách nộp bài thật. B1 và B2 chưa qua GAN, nên đóng vai đối chứng "không GAN". Trên lab09, model rd D7 (100k bước, không GAN) đo được Elo ước lượng 1645 / 1875 / 2090, **cao hơn** v1 cuối có GAN (1626 / 1821 / 2019). Vì vậy cần biết stage GAN có thực sự giúp ích không. Các bước:
1. Encode 30 ảnh CLIC ở 0,075 / 0,15 / 0,3 bpp.
2. Đóng gói decoder.
3. Giải mã lại trong một tiến trình mới, để kiểm khớp bit.
4. Tính Q̂ v0 và Elo ước lượng.
5. Đo tốc độ giải mã.

**Cổng giữ một thay đổi:** Elo ước lượng trung bình phải hơn G0 ít nhất 20, và không ngân sách nào kém G0 quá 10. Sau đó thay đổi còn phải thắng hoặc hòa G0 trong blind test.

## 1. Chuẩn bị máy

Gói (khoảng 1 GB) đã chứa đủ code, cấu hình, trọng số metric (`weights/`: AlexNet, VGG16, DISTS, CLIP RN50) và kế hoạch (`plans/`). Chỉ còn thiếu **dữ liệu** và **môi trường Python**.

**Yêu cầu máy:**
- GPU ≥ 24 GB VRAM (A30, A10G, L40, A100…). Mỗi job dùng 9–13 GB, nên GPU 24 GB chạy được 2 job cùng lúc.
- Khoảng 16 nhân CPU, RAM ≥ 32 GB, đĩa trống khoảng 60 GB (dữ liệu 7 GB, model và ảnh giải mã của 8 job).
- `gcc`, để build thư viện rANS ở lần chạy đầu. Kiểm tra bằng `gcc --version`; nếu thiếu thì `sudo apt install gcc` hoặc `conda install gcc`.
- Không cần mạng khi chạy, trừ lúc cài môi trường và tải dữ liệu.

### Trường hợp A: máy A30 đã chạy bước D

Dùng lại `~/stepd/data` và `~/stepd/env/bin/python`, bỏ qua mục 1.1 và 1.2.

### 1.1 Môi trường Python (máy mới)

```bash
python3.12 -m venv ~/gcv3/env
```

```bash
~/gcv3/env/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```

```bash
~/gcv3/env/bin/pip install -r ~/gcv3/gcv3_a30/requirements.txt
```

Cố giữ đúng phiên bản, nhất là `piq`, vì Q̂ v0 dùng DISTS và CLIP-IQA của nó.

### 1.2 Dữ liệu (máy mới)

Cần ba thư mục: `patches512_div2k/` (3.200 file), `patches512_clic2020/` (12.872 file) và `valid30/` (30 ảnh). Có hai cách.

**Cách 1: chép từ lab09** (6,8 GB; thay `lab09` bằng địa chỉ SSH):

```bash
rsync -a lab09:/mnt/data/khoitm8/clic2027/data/{patches512_div2k,patches512_clic2020,valid30} ~/gcv3/data/
```

**Cách 2: tải lại từ nguồn công khai** (tải khoảng 9,5 GB, cần 25 GB trống, `curl` và `unzip`). Script cắt patch bằng đúng code và seed của lab09:

```bash
~/gcv3/gcv3_a30/make_data.sh ~/gcv3/data ~/gcv3/env/bin/python
```

Cả hai cách đều kiểm lại từng file. Lệnh dưới phải im lặng và in `rc=0`:

```bash
cd ~/gcv3/data && sha256sum -c --quiet ~/gcv3/gcv3_a30/data_checksums.sha256; echo rc=$?
```

Nếu lệch (thường do bản Pillow khác): vẫn chạy được, vì cả 8 job dùng chung một bộ dữ liệu; chỉ là không so trực tiếp với số đo cũ.

## 2. Chép gói sang và giải nén

Gói: `lab09:/mnt/data/khoitm8/clic2027/handoff/gcv3_a30.tar` (khoảng 1 GB).

```bash
mkdir -p ~/gcv3 && cd ~/gcv3 && rsync -a lab09:/mnt/data/khoitm8/clic2027/handoff/gcv3_a30.tar .
```

```bash
cd ~/gcv3 && tar xf gcv3_a30.tar
```

Kiểm tra gói còn nguyên vẹn. Lệnh dưới phải in `rc=0`:

```bash
cd ~/gcv3/gcv3_a30 && sha256sum -c --quiet SHA256SUMS; echo rc=$?
```

## 3. Chạy

Tham số là `DATA_ROOT`, `GPU_ID`, `PYTHON`, `WEIGHTS` và `PARALLEL`. `WEIGHTS` là thư mục `weights/` có sẵn trong gói. Để `PARALLEL=2` với GPU 24 GB; GPU 40–48 GB có thể để 3. Chạy trong tmux:

```bash
tmux new -s gcv3
```

Máy mới (theo mục 1.1 và 1.2):

```bash
cd ~/gcv3/gcv3_a30 && ./run_v3.sh ~/gcv3/data 0 ~/gcv3/env/bin/python ./weights 2
```

Máy A30 đã chạy bước D:

```bash
cd ~/gcv3/gcv3_a30 && ./run_v3.sh ~/stepd/data 0 ~/stepd/env/bin/python ./weights 2
```

`GPU_ID` (ở đây `0`) là số GPU trên máy đó theo `nvidia-smi`.

Script tự xếp lịch:
- B1 và B2 chạy trước. Mỗi job train xong thì tự đo luôn.
- Khi B1 train xong, G0, G2, G3, G4, G5 lần lượt chạy.
- Khi B2 train xong, G1 chạy.
- Luôn có tối đa 2 job cùng lúc.

Log train nằm ở `logs/<job>.train.log`, log đo ở `meas/<job>.measure.log`. Khi xong hết, cuối màn hình có dòng `V3_PHASE1_DONE`.

**Theo dõi:**

```bash
~/gcv3/gcv3_a30/status.sh
```

Lệnh này in bước, it/s và bpp của từng job, cùng bảng Elo của các run đã đo (có cột chênh lệch so với G0 và kết quả cổng).

**Thời gian ước tính trên A30** (GPU nhanh hơn như A100/L40 thì ít hơn):

| Việc | Thời gian |
|---|---|
| B1 và B2 song song | khoảng 1 ngày, cộng 1 giờ đo mỗi job; B2 chậm hơn vì g_s v2 |
| Mỗi job G (gan 100k + rate 30k, chạy song song với một job khác) | khoảng 20–24 giờ |
| Đo một job G | khoảng 1 giờ |
| **Tổng** | **khoảng 4–5 ngày** |

**Nếu bị ngắt** (mất điện, hết phiên, Ctrl-C): chạy lại đúng lệnh ở trên. Train tiếp từ `last.pt` (được lưu mỗi 15 phút); job và phần đo đã xong thì được bỏ qua.

## 4. Blind test

Khi G0 và ít nhất một job G khác đã đo xong:

```bash
cd ~/gcv3/gcv3_a30 && ./blind.sh ~/gcv3/data ~/gcv3/env/bin/python 015
```

- Mỗi job G đã đo sẽ có một study so với G0 ở 0,15 bpp, gồm 30 crop 512 × 512. Vị trí crop giống nhau ở mọi study.
- Có thêm study **B1-vs-G0**: cùng một base, so bản không GAN với bản có GAN. **Hãy chấm study này trước tiên**, vì nó cho biết có nên giữ stage GAN không.
- Kết quả ghi vào file `blind.tar`.
- Muốn làm ở mức bit khác, thay `015` bằng `0075` hoặc `03`.

## 5. Gửi lại cho mình

- **Trong lúc chạy** (gửi giữa chừng được): kết quả của `status.sh`.
- **Khi xong:**
  - `status.txt`;
  - toàn bộ `meas/*/elo.md` và `meas/*/elo.json`;
  - `meas/*/encode/bpp-*/bench.log`;
  - `blind.tar`.
- **Nếu có lỗi:** 50 dòng cuối của log tương ứng trong `logs/` hoặc `meas/`.

Lệnh gom các file cần gửi khi xong:

```bash
cd ~/gcv3/gcv3_a30 && tar czf v3_results.tgz status.txt meas/*/elo.md meas/*/elo.json meas/*/encode/bpp-*/bench.log meas/*.measure.log logs
```

Không cần gửi model (`work/`). Hãy giữ lại cho tới khi mình xác nhận, vì run dài ở pha 2 sẽ khởi động từ một trong các model này.

## 6. Lưu ý

- Code là bản chụp lab09 ngày 01/12, gồm entropy D7 và cờ mới `loss.beta_one_prob`. Đừng thay bằng code khác.
- Mỗi job G chỉ khác G0 ở **một** yếu tố. Đừng sửa cấu hình giữa chừng.
- **Gói đã chạy thử trên lab09 GPU 6 ngày 01/12:**
  - Với cấu hình thu nhỏ (40 bước mỗi stage, 2 ảnh, `PARALLEL=2`), chạy đủ cả chuỗi train → đo → `status.sh` → `blind.sh`.
  - Phần đo, với code phân bổ bit mới, đã chạy trên một model thật (D7 rd) với đủ 30 ảnh. Bs.zip dùng 99,9% ngân sách mà không vượt; giải mã lại đủ 30/30 ảnh, khớp bit.
- **Phân bổ bit mới:** encoder giờ lặp theo số byte thật, nên dùng khoảng 99,9% ngân sách (trước đây chỉ 89–96%).
  - Hệ quả: một model train quá ít bước (bpp quá cao) sẽ **không** xuống được ngân sách, và phần đo báo lỗi. Với các job 100k–200k bước thì không sao.
- Kết quả của pha 1 chỉ so với nhau, trên cùng một máy. Cả 8 job phải chạy trên cùng một máy. Đừng so trực tiếp với số đo trên lab09, vì hai máy lệch nhau khoảng ±2%.
