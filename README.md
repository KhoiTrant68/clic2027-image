# clic2027-image: bài dự thi CLIC 2027

Mục tiêu duy nhất: **thắng track Image GPU của CLIC 2027** (https://clic2027.compression.cc/). Vòng validation đóng 01/03/2027, vòng test 02–09/03, whitepaper hạn 16/03 (AoE). Repo không phục vụ paper nào.

## Tình trạng (06/12/2026)

- **Codec chính là GC v3** (`src/clic27/gc`): backbone kiểu ELIC, entropy model checkerboard theo lát kênh, toàn bộ mạng sinh CDF là mạng số nguyên (khớp bit giữa CPU và GPU), rANS bằng C, decoder cảm nhận có GAN tùy chọn, phân bổ bit theo byte thật trên cả bộ ảnh.
- **Kết quả mới nhất:** [rdx và pha 2 V3R](results/2026-12-06_gc_v3_rdx_v3r/README.md); trước đó [pha 1 B1, B2, G0–G5](results/2026-12-03_gc_v3_phase1/). V3G (gan 1M) vẫn đang train trên server A30.
- **Kế hoạch hiện hành:** [GC v3: train dài decoder](plans/GC_v3_decoder_long_train_2026-12-01.md).
- Các hướng cũ (MLIC++, DiT-IC, MS-ILLM, PULSE, AEIC, ELIC, S1 trên latent DC-AE, step D của GC v2) đã dừng. Code và kết quả của chúng được giữ làm hồ sơ; xem mục [Thử nghiệm cũ](#thử-nghiệm-cũ).

## Cấu trúc repo

| Thư mục | Nội dung |
|---|---|
| `src/clic27/gc/` | **Codec GC**: model (`model.py`, `layers.py`), bitstream (`codec.py`, `_rans.c`, `rans_c.py`), train 4 stage rd → gan → rate → align (`train.py`), loss và Q̂ v2 (`losses.py`, `reward.py`), phân bổ bit (`alloc.py`), driver end-to-end (`pipeline.py`), đóng gói decoder (`package.py`, `decode_main.py`), đo tốc độ (`bench.py`), chấm mù (`blind.py`), chẩn đoán run (`diagnose.py`). |
| `src/clic27/entropy/` | rANS numpy, bảng CDF số nguyên, mạng số nguyên `QConv2d` (`intnet.py`), `GaussianConditional`, `DiscretePrior`, dither. Đây là phần phải khớp từng bit: sửa ở đây thì phải chạy lại `tests/test_entropy.py` và `tests/test_gc.py`. |
| `src/clic27/eval/metrics.py` | **Mọi con số trong phân tích đều đi qua module này** (PSNR, MS-SSIM, LPIPS, DISTS, …). |
| `src/clic27/` (khác) | `nn/`: DC-AE và SANA viết lại bằng torch thuần; `codec/`: S1 và stream MS-ILLM (cũ); `submission.py`: điều phối decoder toàn mix; `blind_score.py`/`.html`, `tracker.html`: giao diện chấm mù và tracker. |
| `configs/` | `gc_full.json` (train đầy đủ), `gc_smoke.json` (kiểm code 10–15 phút). |
| `scripts/gc/` | `setup_env.sh` (env khóa phiên bản, `requirements-gc.lock`), `run_e2e.sh` (chạy pipeline), `make_bundle.sh` (gói code mang sang máy train), `l4_verify.sh` (kiểm decoder trên L4). |
| `experiments/gc_v3/` | Gói chạy GC v3 trên A30: pha 1 (`run_v3.sh`, `cfg/`, `configs/`), đo (`measure.sh`), chấm mù (`blind.sh`), pha 2 (`phase2/`), scaling rdx (`rdx/`). Hướng dẫn: [pha 1](experiments/gc_v3/HUONG_DAN.md), [pha 2](experiments/gc_v3/phase2/HUONG_DAN_P2.md). |
| `experiments/gc_v2/measure/` | `export_ema.py`, `elo.py`: dùng chung cho `experiments/gc_v3/measure.sh`. |
| `experiments/` (khác) | Thử nghiệm đã dừng, xem mục [Thử nghiệm cũ](#thử-nghiệm-cũ). |
| `clic/` | `submission/`: khung decoder toàn mix ([README](clic/submission/README.md)); `l4/`: Dockerfile và script giả lập máy chấm L4; `tools/check_submission.py`: kiểm manifest, ngân sách byte và ảnh đầu ra. |
| `tools/` | `blind_score.py` ([chấm mù A/B](tools/BLIND_SCORING.md)), `blind-cloud/` (bản chấm mù chạy trên Cloudflare), `tracker/build.py` (tracker kết quả), `bundle.py` + `clic_notebook.py` (pipeline Kaggle cũ). |
| `portable/` | Gói chuyển thí nghiệm MLIC++ sang máy khác ([hướng dẫn](portable/HUONG_DAN.md)). |
| `tests/` | Test CPU, không cần GPU. |
| `docs/` | [GC_HUONG_DAN.md](docs/GC_HUONG_DAN.md): hướng dẫn vận hành GC đầy đủ (cấu hình, theo dõi, đo trên L4, chấm mù, nộp, xử lý tình huống). |
| `plans/` | Kế hoạch theo ngày. Bản hiện hành ở trên; các bản cũ giữ làm lịch sử. |
| `reports/` | Báo cáo phân tích theo ngày, slide, hình. |
| `results/` | Kết quả đo theo ngày (`results/<ngày>_<tên>/`). Chỉ commit `summary.md`/`README.md`, csv, json, log nhỏ và hình; checkpoint, bitstream, zip, recon và npz ở ngoài git. |
| `refs/` | Ghi chú đọc code đối thủ, URL và commit các repo tham khảo. Bản clone nằm ở `refs/repos/` (không commit). |
| `dist/` | SHA-256 của các gói đã phát hành. |

## Môi trường

- **Python ≥ 3.10.** Phần lõi không cần torch: `pip install -e .` chỉ kéo `numpy` và `pillow`, đủ cho test entropy/submission/blind-scoring.
- **Train và đo GC** cần torch 2.6.0 (cu124), `gcc` (build `_rans.so`) và các metric (`lpips`, `piq`, …). Cài đúng phiên bản đã kiểm:
  ```bash
  export GC_ROOT=/o/dia/lon/clic27    # env, cache, data, runs đều nằm dưới đây
  bash scripts/gc/setup_env.sh        # theo scripts/gc/requirements-gc.lock
  ```
  Gói GC v3 trên A30 dùng `experiments/gc_v3/requirements.txt`; xem [hướng dẫn pha 1](experiments/gc_v3/HUONG_DAN.md), mục 1.
- Các nhóm phụ thuộc khác trong `pyproject.toml`: `eval`, `ae`, `parity`, `dev`.

## Train GC

Một máy bất kỳ (chi tiết ở [docs/GC_HUONG_DAN.md](docs/GC_HUONG_DAN.md) và [scripts/gc/README.md](scripts/gc/README.md)):

```bash
bash scripts/gc/run_e2e.sh configs/gc_full.json runs/full prefetch   # máy có Internet: tải data, crop reward, trọng số
bash scripts/gc/run_e2e.sh configs/gc_smoke.json runs/smoke          # kiểm code
bash scripts/gc/run_e2e.sh configs/gc_full.json runs/full            # đầy đủ: env data reward train encode package verify report diagnose
```

Mỗi stage tự bỏ qua phần đã xong; bị ngắt thì chạy lại đúng lệnh (train tiếp từ `last.pt`). Chạy riêng một stage train:

```bash
python -m clic27.gc.train --config $RUN/config.json --work $RUN/train --stage gan [--init X.pt]
```

Trên server A30, GC v3 chạy bằng gói `experiments/gc_v3/` (`run_v3.sh`, `phase2/run_p2.sh`, `rdx/run_rdx.sh`), theo dõi bằng `status.sh` / `status_p2.py` / `status_rdx.py`.

## Đo

`experiments/gc_v3/measure.sh CKPT CONFIG WORK` đo một checkpoint đúng như khi nộp: xuất EMA → encode 30 ảnh ở 0,075 / 0,15 / 0,3 bpp (bản đồ chất lượng + knapsack theo byte thật) → đóng gói decoder → giải mã lại trong tiến trình mới (kiểm khớp bit) → Q̂ v0 và Elo ước lượng → đo tốc độ decoder. Tương đương với pipeline:

```bash
python -m clic27.gc.pipeline --config $RUN/pipeline.json --work $RUN --stages encode package verify report
python -m clic27.gc.bench --decoder $RUN/package/decoder --bs $RUN/encode/bpp-0.15/bs.zip
python -m clic27.gc.diagnose --work $RUN
```

Q̂ v0 khớp người chấm khoảng 81%, nên chênh lệch ≤ 15 Elo coi là nhiễu. Quyết định cuối cùng là **chấm mù bằng người**:

```bash
python -m clic27.gc.blind --ref <ảnh_gốc> --out study_in --budget 0.15 --run A=<dir> --run B=<dir>
python tools/blind_score.py prepare --config study_in/config.json --out study
python tools/blind_score.py serve --study study
```

File `private_manifest.json` của study chấm mù **không bao giờ được commit** (`.gitignore` đã chặn `results/blind-scoring*/`).

## Đóng gói và nộp

- `package` tạo `package/decoder/` và `decoder.zip` (`decode`, `decode_main.py`, `lib/`, `_rans.so` build sẵn, `model.pt` đã bỏ encoder) kèm SHA-256 trong `package.json`.
- Kiểm trên L4 trước khi chốt: `bash scripts/gc/l4_verify.sh <decoder.zip> <bs.zip> <thư_mục_ảnh_gốc>` (container giới hạn 2 CPU, 12 GB RAM, không mạng; Dockerfile ở `clic/l4/Dockerfile.gc`).
- `python clic/tools/check_submission.py` kiểm manifest, ngân sách byte và ảnh đầu ra.
- Danh sách kiểm trước khi nộp: [docs/GC_HUONG_DAN.md](docs/GC_HUONG_DAN.md), mục 8.

## Test

```bash
python -m unittest discover -s tests -v        # test kiểu unittest (submission, blind score, tracker, stream)
python tests/test_entropy.py                   # test dạng script: entropy, dither, metrics, gc (gc cần torch)
python tests/test_gc.py
```

Hoặc `pytest` (nhóm `dev`) chạy tất cả. Sửa bất kỳ thứ gì trong `src/clic27/entropy`, `src/clic27/gc/codec.py` hoặc `_rans.c` thì `test_entropy.py` và `test_gc.py` phải qua, vì bitstream phải khớp từng bit.

**Format:** `ruff format .` và `ruff check .` (cấu hình trong `pyproject.toml`; `results/`, `refs/` và `experiments/gc_stepd/code_snapshot/` không bị format vì là hồ sơ).

## Thử nghiệm cũ

Giữ lại để đọc kết quả cũ, không còn phát triển:

| Thư mục | Nội dung | Báo cáo |
|---|---|---|
| `experiments/pipeline.py`, `qhat/`, `bakeoff/`, `s1/`, `parity/`, `clic_b/`, `determinism/` | Pipeline Kaggle một file (`python tools/bundle.py` → `clic27_run.py`): fit Q̂ v0, bake-off các base, S1 trên latent DC-AE | `results/2026-10-*` |
| `experiments/mlicpp/`, `portable/` | MLIC++ và các pilot quanh nó | `reports/MLICpp_*`, `results/2026-11-0*_mlicpp_*` |
| `experiments/ditic_distill/`, `new_codecs/`, `elic/`, `perceptual/`, `l4_kit/`, `rating/` | DiT-IC, MS-ILLM, PULSE, AEIC, ELIC, OSCAR/OSDiff, bộ kiểm L4 | `reports/CLIC2027_*` |
| `experiments/gc_backbone/`, `gc_entropy/`, `gc_stepd/` | GC v1/v2: ablation backbone, entropy, step D | `results/2026-11-2*_gc_*`, `plans/GC_v2_*` |

`experiments/perceptual/score.py` vẫn được `measure.sh` của GC v3 dùng để tính Q̂.

## Dữ liệu và artifact lớn (ngoài repo)

Checkpoint, bitstream, gói decoder và dữ liệu train nằm trên server (`~/gcv3/gcv3_a30`, `~/stepd/data`) và trong `../clic27-artifacts/`. Mỗi thư mục `results/<ngày>_<tên>/` ghi rõ phần nào ở lại server.
