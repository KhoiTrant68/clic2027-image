# Đề xuất kiến trúc GC v2 (23/11/2026)

**Trạng thái (24/11):** đang triển khai theo yêu cầu "làm tất cả" của người dùng ngày 24/11. Bước A xong; code A/B/E1/E2/CCA/g_s v2 đã có; v1 dự phòng đang train; bước D xếp hàng chạy sau v1. Xem [mục 8](#8-tiến-độ-2411). Việc đổi tiêu chí G0 (mục 7) **đã được người dùng duyệt ngày 24/11**. Tài liệu này thay pha 1–2 của [GC_entropy_MLICpp_design_2026-11-20.md](GC_entropy_MLICpp_design_2026-11-20.md).

## 0. Tóm tắt

GC v2 giữ khung GC v1: hyperprior, checkerboard, gain unit, ô chất lượng, β, decoder GAN, entropy khớp bit. Thay đổi xếp theo lợi ích ước tính trên chi phí thời gian giải mã:

| # | Thay đổi | Tốn thời gian giải mã? | Căn cứ chính |
|---|---|---|---|
| 1 | Discriminator kiểu MS-ILLM (không nhị phân, điều kiện theo nhãn VQ) thay PatchGAN nhị phân hiện tại; thêm loss riêng cho vùng chữ | Không | MS-ILLM: cùng FID với HiFiC ở ít hơn 30–40% bit. Đội 2024 (HIT) dùng loại này. PICO dùng loss vùng chữ |
| 2 | Tinh chỉnh latent ở encoder (SGA), g_a lớn hơn | Không | MLICv2+: tinh chỉnh latent ≈ 4,9% BD-rate (PSNR). HIT 2024: ≈ 20 điểm BD-rate theo FID. Transform chênh nhau ≈ 9 điểm, entropy model 3–6 điểm |
| 3 | g_s v2: dồn năng lực vào tầng 1/16 và 1/8; thử Conv + Haar ngược thay pixel shuffle | Có, chốt bằng đo L4 | PICO: dồn tính toán xuống độ phân giải thấp; pixel shuffle tốn +19,5% trong tìm kiếm của họ |
| 4 | Entropy **tách đường**: σ tính bằng mạng số nguyên trên symbol (quyết định CDF), μ tính bằng mạng float (không quyết định CDF); thêm E1, E2, loss kiểu CCA | Ít | Khớp bit chỉ cần cho σ. Cách tách này đã có trong chuẩn JPEG AI (2024), PICO và PULSE; riêng context trên symbol cho σ là phần mới (xem [báo cáo novelty](../reports/GC_v2_novelty_split_entropy_2026-11-23.md)). CCA cải thiện 1,4–2,6 điểm mà không tốn gì lúc giải mã |
| 5 | Engine giải mã mới, chạy chồng các ảnh, ghi PNG nhanh | Giảm | Đo 23/11: phần nối chiếm 0,53–0,62 s/ảnh; mạng số nguyên 0,04 s |

**Điều kiện tiên quyết:** đến nay **chưa có model GC nào được train đầy đủ**. Chỉ có g_s GAN fine-tune 20k bước trên backbone ELIC và MLIC++, cùng các entropy model của pha 0. Mục 6 xếp lịch để bản dự phòng v1 không bị chặn bởi v2.

## 1. Bài toán và ngân sách

- **Mục tiêu:** thắng track Image GPU CLIC 2027, chấm bằng người so cặp ở 0,075 / 0,15 / 0,3 bpp. Mục tiêu của kế hoạch 19/11 là vượt Elo 2025 của Vcoder (1929 / 2127 / 2247).
- **Chênh lệch giữa các đội nằm chủ yếu ở 0,075 bpp:** năm 2025 các đội top GPU cách nhau khoảng 20 Elo ở 0,15 và 0,3, nhưng Vcoder hơn PKUSZ 137 Elo ở 0,075. Decoder GAN của GC cũng có lợi lớn nhất ở rate thấp. Vì vậy mọi cổng đều đo riêng ở 0,075.
- **Ràng buộc:**
  - L4 24 GB, 2 CPU, 12 GB RAM; decoder ≤ 4 GB.
  - 25% bài giải mã chậm nhất bị loại khỏi giải. Mục tiêu nội bộ ≤ 20 s/30 ảnh, tính cả nạp model. Đội top 2025: 21–29.
  - Entropy khớp bit giữa máy encode và L4.
- **Tập validation:** 30 ảnh, tổng 86,2 MP (1,9–4,2 MP/ảnh). Trừ khoảng 3 s khởi động và nạp model, còn khoảng **0,2 s/MP** cho entropy, synthesis và ghi PNG.

## 2. Bằng chứng nội bộ

| Quan sát | Số đo | Nguồn |
|---|---|---|
| Decoder GAN là nguồn chất lượng lớn nhất ở rate thấp | Cùng bitstream: +0,77 Q̂ (MLIC++ 0,117 bpp), +0,77 (ELIC 0,084 bpp); còn +0,06–0,19 ở 0,39–0,45 bpp | `gcb/analysis/summary.md` |
| MLIC++ hơn ELIC chủ yếu nhờ entropy model | BD-rate MLIC++ so với ELIC: −10,9% (decoder MSE), −16,9% (decoder GAN), theo Q̂. Transform của MLIC++ không hơn Cheng'20 (MLICv2, Bảng 2) | `gcb/analysis/summary.md` |
| Trên latent MLIC++ cố định, entropy GC tốn hơn ≈ 25% bit | 300k bước, V0 so với MLIC++: +36,6% (q1), +32,1% (q2) | `gce/summary.md` |
| Trong cùng thí nghiệm đó, slice đều 10 × 32 có lợi nhiều nhất | 50k bước, V3 → V3s: −7,4% (q1), −8,1% (q2); V0 → V1 (E1 + E2): −4,3%, −2,8%; E3, E4 ≈ 0 | `gce/summary.md` |
| Số nguyên hóa gần như không tốn bit | V0 float so với V0 số nguyên: −1,3% (q1), −0,3% (q2) | như trên |
| FLOPs giải mã nằm ở g_s | g_s 463 kMAC/px (1/16: 46; 1/8: 124; 1/4: 124; 1/2: 166; ra ảnh: 3); h_s cộng mạng context 5,3 kMAC/px | đếm MAC ngày 23/11, cấu hình mặc định |
| Thời gian giải mã nằm ở phần nối của entropy | H100, model chưa train, ảnh 2048×1360: entropy 0,71–1,0 s, gồm mạng số nguyên 0,04 s, rANS 0,14–0,34 s, phần nối (mask numpy, chuyển CPU↔GPU, đổi kiểu) 0,53–0,62 s. g_s 0,03 s khi đã warm | đo ngày 23/11 |
| Ghi PNG tốn đáng kể | Gói PULSE-L trên L40: 5,75 s trên tổng 12,24 s cho 30 ảnh; 41,4 s với mức nén mặc định | báo cáo PULSE tháng 10 |
| Decoder điều kiện theo thống kê entropy không thắng bản thường | Pilot MLIC++ 11/11, moment trong ô | `plans/MLICpp_entropy_conditioned_decoder_2026-11-11.md` |

**Kết quả pha 0 về slice không nên dùng để chọn cách chia slice.** Latent MLIC++ được train cùng 10 slice đều, nên kênh không được dồn năng lượng về đầu như cách chia không đều của ELIC cần. Khi train chung, ELIC đo được chia không đều 5 slice (−5,63%) nhỉnh hơn chia đều 10 slice (−5,02%), với nửa độ trễ. Như vậy con số "+25%" và lợi của V3s nhiều khả năng bị phóng đại so với khi GC train chung. Khoảng cách thật cỡ 6–12%: HPCM đo riêng phần entropy được khoảng 6 điểm trên cùng một transform; MLIC++ và ELIC cách nhau 12 điểm khi đo lại trên cùng máy. Cách chia slice phải quyết bằng train chung (bước D).

Model dùng để đo thời gian chưa train (1,4 bpp). Số symbol rANS vẫn như model thật, nhưng tỷ trọng rANS có thể bị phóng đại. Mọi số giây ở trên là H100 dùng chung; không suy ra số L4. **Chưa codec nào của dự án được đo trên L4.**

## 3. Bằng chứng ngoài

Nguồn là bản quét tài liệu ngày 23/11. BD-rate giữa các bài dùng mốc VTM và tập ảnh khác nhau, nên chỉ so trong cùng một bảng. Phần lớn số liệu là tác giả tự báo cáo.

**Đội top CLIC.** Không tìm được whitepaper của các đội 2025 (chỉ có trên OpenReview, chặn truy cập tự động), nên chỉ có số trên leaderboard:

| Đội 2025 | Elo 0,075 / 0,15 / 0,3 | Decoder | Giải mã 30 ảnh |
|---|---|---|---|
| Vcoder | 1929 / 2127 / 2247 | 1,07 GB | 24 |
| Evolve | 1903 / 2119 / 2264 | 268 MB | 29–30 |
| Thanos | 1888 / 2106 / 2269 | 950 MB | 22 |
| PKUSZ-AliMerlin | 1792 / 2116 / 2262 | 294 MB | 21 |

Hai đội 2024 có công bố (ghép tên đội với bài báo là suy luận):
- **HIT_AIIA, hạng 1 năm 2024** ([2401.14007](https://arxiv.org/abs/2401.14007)):
  - Kiến trúc: transform kiểu HiFiC, context không gian và kênh kiểu ELIC chia 10 nhóm.
  - Loss: Charbonnier + VGG + Gram (style) + discriminator kiểu MS-ILLM.
  - Train 2M bước trên OpenImages.
  - Encoder: SGA, ROI bằng SAM. Riêng SGA đáng khoảng 20 điểm BD-rate theo FID.
- **TLIC, hạng 2 năm 2024** ([2401.08154](https://arxiv.org/abs/2401.08154)):
  - Entropy model: MLIC++ rút gọn, bỏ LRP và context toàn cục giữa slice.
  - Gain unit; ROI theo saliency.
  - Loss: MSE + L1 + LPIPS + style + discriminator U-Net.

**Entropy model:**
- Đo lại trên cùng máy (RTX 4090, Kodak, [2608.10947](https://arxiv.org/abs/2608.10947)), BD-rate so với VTM-17 và thời gian giải mã:

  | Model | BD-rate | Giải mã |
  |---|---|---|
  | ELIC | −2,4% | 61 ms |
  | MLIC++ | −14,7% | 98 ms |
  | DCAE | −15,1% | 67 ms |

- **HPCM** ([2507.19125](https://arxiv.org/abs/2507.19125)): −15,3% với 11 bước tuần tự, 81 ms. Entropy của DCVC-DC đặt trên transform của HPCM chỉ được −9,2%, nghĩa là riêng entropy đáng khoảng 6 điểm. Ablation: bỏ phần ghép context xuyên các bước tốn 4,7%.
- **DCAE** ([2504.00496](https://arxiv.org/abs/2504.00496)): chỉ dùng context kênh, cộng một từ điển 128 phần tử truy vấn bằng cross-attention. Từ điển đáng 2,4–3,75 điểm khi gắn vào ELIC, TCM, FTIC.
- **CCA** ([2410.04847](https://arxiv.org/abs/2410.04847)): một loss lúc train đẩy thông tin về các slice đầu, không tốn gì lúc giải mã. Chia đều: −13,3 → −14,7%; chia không đều: −14,6 → −17,2%.
- **Minnen & Singh 2020** ([2007.08739](https://arxiv.org/abs/2007.08739)): LRP đáng hơn 6% ở rate thấp khi có 10 slice, gần như vô ích nếu không có context kênh.

**Transform và decoder:**
- Khi giữ cố định entropy model, các transform chênh nhau khoảng 9 điểm (MLICv2, Bảng 2); đổi entropy model chỉ được 3–6 điểm.
- **PICO** (CVPR'26, [2605.05148](https://arxiv.org/abs/2605.05148)):
  - Tìm kiếm kiến trúc theo phần cứng; tổng các thay đổi kiến trúc đáng 31,7%.
  - Conv + Haar thay pixel shuffle; dồn tính toán xuống độ phân giải thấp.
  - Loss: MSE + LPIPS + MS-SSIM, PatchGAN, và loss vùng chữ (L1 nặng hơn, GAN nhẹ hơn trong vùng chữ).
  - Nghiên cứu người chấm của chính tác giả theo giao thức CLIC (74.925 phiếu): tiết kiệm 20–40% bit so với HiFiC, MRIC, C3-WD. Codec MSE (MLIC++, TCM) cần 2–3× bitrate để người chấm ưa ngang.
- **MS-ILLM** ([2301.11189](https://arxiv.org/abs/2301.11189)): discriminator không nhị phân điều kiện theo nhãn VQ-VAE; ngang FID của HiFiC với ít hơn 30–40% bit. Không có nghiên cứu người chấm.
- **Multi-realism** ([2212.13824](https://arxiv.org/abs/2212.13824)): β nhúng bằng Fourier feature vào mọi residual conv. GC đã có β qua FiLM.
- **Diffusion một bước:** chỉ có bằng chứng người chấm dưới 0,05 bpp. OSDiff 60 ms ở 512×768 trên 4090, ngoại suy khoảng 0,5 s cho ảnh 3 MP trên 4090; L4 còn chậm hơn. Đo nội bộ OSCAR và OSDiff đều kém mix và chậm. Không đưa vào v2.

**Khớp bit:**
- Lượng tử 8 bit mạng hyper và context tốn +0,35% ([2202.07513](https://arxiv.org/abs/2202.07513)). Riêng mạng tham số entropy tốn 0,3% ([2212.01330](https://arxiv.org/abs/2212.01330)).
- Số nguyên hóa cả model DCVC-RT tốn khoảng 3 điểm và chậm 5 lần. Chỉ nên số nguyên hóa đường quyết định CDF.
- **JPEG AI** chỉ đặt điểm khớp bit ngay sau giải mã số học: σ tính từ z_hat bằng phép nhân 8 bit và thanh ghi 32 bit, còn μ và synthesis được phép lệch nhẹ ([2510.13867](https://arxiv.org/abs/2510.13867)).
- **Koyuncu et al. 2024** ([2312.11209](https://arxiv.org/abs/2312.11209), Bảng 2): MSE chạy chéo GPU/CPU khi chỉ lượng tử h_σ về int8 là 2,15E-09, so với 2,08E+04 khi để float toàn bộ.
- **PICO, PULSE, MLVC** đều tính σ một lượt từ hyperprior. Chi tiết ở [báo cáo novelty ngày 23/11](../reports/GC_v2_novelty_split_entropy_2026-11-23.md).

## 4. Kiến trúc đề xuất

```
ENCODER (không giới hạn thời gian)
ảnh ──g_a+──► y ──× gain(level, ô chất lượng)──► y_s ──SGA theo ảnh──► y_s*
y_s* ──h_a──► z ──► prior theo kênh ──► rANS

DECODER
z_hat ──h_s (số nguyên)──► hyper_int, hyper_float
mỗi slice (mặc định [16, 16, 32, 64, 192]), mỗi lượt checkerboard:
    đường σ (số nguyên, quyết định CDF):
        [hyper_int, symbol q của các slice trước, q anchor 5×5 (lượt 2), ô chất lượng] ──► chỉ số scale
    rANS giải mã q bằng CDF(chỉ số scale)            ← chỉ phụ thuộc số nguyên: khớp bit
    đường μ (float fp16, không quyết định CDF):
        [hyper_float, ŷ các slice trước, ŷ anchor] ──► μ   (được phép attention, LRP)
    ŷ = q + μ
[ŷ, ô chất lượng] ──g_s v2 (FiLM theo level, β)──► ảnh
```

### 4.1 Encoder

- **SGA theo từng ảnh:** `alloc.refine_latent` đã có sẵn (`alloc.refine_steps`, hiện là 0). Đổi mục tiêu tối ưu sang loss perceptual (LPIPS hoặc Q̂ v2, có neo MSE), không chỉ MSE.
- **g_a+:** thêm khối và attention ở 1/8 và 1/16. Chỉ tốn thời gian train và encode.
- **Phân bổ bit theo crop xấu nhất, ô chất lượng, β theo ảnh:** giữ như v1.

### 4.2 Entropy model tách đường

**Vì sao vẫn khớp bit:**
- Decoder không làm phép làm tròn nào dựa trên μ: nó đọc q trực tiếp từ stream, rồi tính ŷ = q + μ.
- Đầu vào của đường σ toàn là số nguyên giải mã chính xác: z, các q, ô chất lượng. Vì vậy CDF giống hệt nhau ở mọi máy.
- μ lệch vài ulp giữa H100 và L4 chỉ làm ŷ lệch vài ulp. Hậu quả giống synthesis fp16 hiện nay: pixel lệch rất nhỏ, stream không bao giờ giải sai.

**Thành phần:**

| | GC v1 | GC v2 |
|---|---|---|
| Đầu vào đường σ | hyper, ŷ các slice trước, ŷ anchor | hyper, **q** các slice trước, **q** anchor (số nguyên) |
| Đường μ | chung mạng với σ, số nguyên | mạng float riêng; được phép attention (E3, E4 hoặc từ điển kiểu DCAE) và LRP |
| Context trong slice | 2 lớp depthwise 3×3 | thêm context 5×5 trên anchor (E1) cho cả hai đường |
| Mạng tham số | hidden 160, 5 lớp | thêm 2 lớp 1×1 (E2) |
| Slice | [16, 16, 32, 64, 192] | giữ; 10 × 32 là biến thể ở bước D |
| Loss lúc train | rate + méo | thêm loss kiểu CCA (không tốn lúc giải mã) |
| Số học đường σ | float64, hoặc fp32 tách khúc với cuDNN tắt | 1×1 chạy bằng GEMM, depthwise bằng cộng dịch, số khúc tính trước; không đồng bộ host mỗi lớp |

**Rủi ro riêng:** đường σ chỉ nhìn thấy q (phần dư sau khi trừ μ) chứ không thấy ŷ. Có thể tốn bit so với v1. Bước A đo điều này.

**Phương án nhanh hơn để so:** σ chỉ từ hyperprior, như JPEG AI, PICO và PULSE.
- Khi đó toàn bộ symbol giải được trong một lượt rANS. Chỉ đường μ là tuần tự, và nó chạy hết trên GPU.
- Context trên q chỉ đáng giữ nếu lợi bit đủ bù 10 vòng GPU → CPU → GPU.
- Bước A đo cả hai.

### 4.3 Synthesis g_s v2

- **Giữ:** FiLM theo (level, β), ô chất lượng làm đầu vào, fp16.
- **Dồn năng lực xuống tầng thấp:** một khối 384 kênh ở 1/16 chỉ tốn khoảng 10 kMAC/px. Ví dụ 6 khối ở 1/16 (có attention cửa sổ, float nên không vướng khớp bit) và 2 khối ở 1/8 thêm khoảng 145 kMAC/px (+31%). Tầng 1/2 và 1/1 giữ gọn, vì trên L4 (300 GB/s) chúng bị giới hạn bởi bộ nhớ.
- **Conv + Haar ngược thay pixel shuffle (ablation):** về khả năng biểu diễn hai cách tương đương, vì Haar ngược là một phép trộn 4 kênh cố định và khả nghịch. Nếu có lợi thì lợi đến từ tối ưu hóa, nên phải đo chứ không suy.
- **Độ rộng:** để thành hệ số nhân, chốt ở bước C.

### 4.4 Loss (không tốn thời gian giải mã)

- **Discriminator:** thay `disc.py` (PatchGAN nhị phân điều kiện theo ŷ) bằng discriminator không nhị phân điều kiện theo nhãn VQ, theo kiểu MS-ILLM. Trọng số MS-ILLM có giấy phép CC-BY-NC, nên phải tự train VQ-VAE và chỉ dùng phương pháp.
- **Vùng chữ:** L1 nặng hơn, GAN nhẹ hơn trong vùng chữ (kiểu PICO). Tập validation có ảnh màn hình và game; DiT-IC từng làm hỏng chữ.
- **Gram (style) loss kiểu HIT:** ablation.

### 4.5 Engine giải mã

- Giữ mask, chỉ số scale và ghép tensor trên GPU. Chỉ chuyển mảng chỉ số của các vị trí cần giải sang CPU, mỗi lượt một lần.
- rANS chạy 2 luồng.
- Chạy chồng giữa các ảnh: entropy ảnh i+1 song song với g_s ảnh i. Tổng thời gian gần với max(entropy, synthesis) thay vì tổng của hai.
- Ghi PNG mức nén thấp, chồng với ảnh kế tiếp. Với 2 CPU, việc này tranh CPU với rANS, phải đo.
- Engine này dùng được cho cả v1.

## 5. Kế hoạch kiểm chứng

| Bước | Việc | Cổng | Chi phí |
|---|---|---|---|
| A | Harness rate-only trên latent MLIC++ (`rate_only.py`, cùng công thức pha 0, 50k bước, cùng cách chia slice). Bốn biến thể: V1; σ chỉ từ hyperprior (giải một lượt); tách đường với σ số nguyên trên q và μ float; tách đường cộng attention trong μ | Nhận tách đường nếu không tốn quá 1% bit so với V1. Giữ context trên q nếu lợi ≥ 2% so với σ chỉ từ hyperprior. Giữ attention trong μ nếu lợi ≥ 2% | Khoảng 1 ngày code; khoảng 3 giờ GPU 6 |
| B | Engine mới (4.5), đo trên H100 rồi L4 | Entropy ≤ 0,08 s/MP trên L4 (≈ 7 s/30 ảnh); 30/30 hash pixel khớp giữa lab09 và L4 | 2–3 ngày code; 2–4 giờ L4 |
| C | Định cỡ g_s trên L4 bằng trọng số ngẫu nhiên (thời gian không phụ thuộc trọng số) | Tổng ≤ 17 s/30 ảnh, gồm nạp model và ghi PNG | 1–2 giờ L4 |
| D | GC train chung, stage rd 100k bước, cùng seed và dữ liệu. Mỗi lần thêm một thay đổi: D0 = v1; D1 = + E1, E2; D2 = + loss CCA; D3 = + 10 × 32; D4 = + tách đường; D5 = + g_s v2 | Giữ thay đổi nếu BD-rate ≤ −2% (Q̂ v0 và LPIPS, CLIC30, stream thật, đo riêng 0,075). Tổng ≤ −5% (G1 cũ) | Khoảng 2 giờ mỗi run, khoảng 12 giờ GPU 6 |
| E | SGA trên checkpoint D tốt nhất | Báo lợi BD-rate; không có cổng vì không tốn thời gian giải mã | Chỉ tốn encode |
| F | Train đầy đủ (rd → gan với discriminator mới → rate → align), chấm mù với v1 | Thay v1 khi thắng chấm mù và đạt thời gian L4 | Nhiều ngày GPU 6 |

Các thay đổi về discriminator và vùng chữ (4.4) chỉ đo được ở stage gan, nên đo trong F bằng một run gan ngắn có và không có chúng, trên cùng checkpoint rd.

## 6. Lịch (ước tính)

Kế hoạch 19/11 đặt bản dự phòng nộp validation ở tuần 3 (8–14/12). Vì chưa có GC nào được train đầy đủ, bản dự phòng là v1 train ngắn, không chờ v2.

| Thời gian | GPU 6 | Code |
|---|---|---|
| 24–30/11 | Train v1 dự phòng (rd rồi gan, rút ngắn) | Engine B (dùng chung cho v1); tách đường trong harness; E1, E2, CCA, g_s v2 trong model GC |
| 01–07/12 | Xong v1; bước A (khoảng 2 giờ) | Discriminator VQ, loss vùng chữ |
| 01–07/12 | Thuê L4: B và C trên gói v1 | |
| 08–14/12 | Bước D (khoảng 12 giờ) | Nộp v1 dự phòng lên validation |
| 15/12–giữa 01 | F: train v2 tới khoảng 1M bước | SGA, phân bổ bit |
| giữa 01–22/02 | Fine-tune theo rate, align theo reward, chấm mù | Đóng gói, kiểm 30/30 trên L4; nộp decoder cuối trước 22/02 |

**Đường găng:**
- **L4:** bước B và C cần L4 thật.
- **GPU 6:** dùng chung, có lúc bị job khác chiếm 100%.
- **Hạn chót:** plan v3 ghi phải có đủ ba rate được chấp nhận trước 15/01, trong khi kế hoạch 19/11 ghi hạn validation 01/03. Cần kiểm lại trên trang CLIC.

## 7. Rủi ro

- **Harness trên latent MLIC++ không đại diện cho train chung**, như đã thấy với cách chia slice (mục 2). Vì vậy bước A chỉ dùng để so các biến thể cùng cách chia slice; mọi quyết định cuối nằm ở bước D.
- **Tách đường có thể tốn bit:** đường σ không thấy μ. Bước A đo trước khi sửa model GC.
- **Discriminator VQ cần một VQ-VAE tự train** (không dùng trọng số MS-ILLM vì giấy phép). Thêm khoảng 1 ngày GPU.
- **Thời gian L4 chưa biết.** Mọi phần có hệ số độ rộng để co lại.
- **Đổi tiêu chí sau khi thấy dữ liệu.** G0 đăng ký trước đã không đạt. Đề xuất này bỏ mốc "forward ≤ 2× V0" và thay bằng đo trực tiếp trên L4 (bước B), đồng thời coi kết quả slice của pha 0 là bị nhiễu. Đây là sửa đổi thứ hai sau khi đã thấy kết quả: cần người dùng duyệt rõ và ghi vào plan.
  - **Đã duyệt 24/11:** người dùng duyệt rõ. Bỏ mốc "forward ≤ 2× V0". Cổng tốc độ giờ là đo trực tiếp trên L4 ở bước B: ≤ 0,08 s/MP và tổng ≤ 20 s cho 30 ảnh, bit-exact. Kết quả slice của pha 0 coi là nhiễu và không dùng để loại thay đổi nào. Không đổi tiêu chí nào khác; nếu cần sửa thêm sau khi thấy dữ liệu thì phải xin duyệt lại.
- **Số liệu bài báo phần lớn do tác giả tự báo cáo.** Whitepaper của các đội 2025 chưa đọc được.
- **Novelty cho paper hẹp.** Tách σ/μ và cho μ chạy float đã có trong JPEG AI, PICO và PULSE. Phần có thể mới chỉ là context trên symbol phần dư cho σ số nguyên, và chưa đọc được Zhang/Esenlik TCSVT 2024 cùng các patent JPEG AI. Xem [báo cáo novelty](../reports/GC_v2_novelty_split_entropy_2026-11-23.md).

## 8. Tiến độ 24/11

### Bước A: xong (23/11, GPU 5)

| Biến thể | q1 bpp | q2 bpp | Cổng |
|---|---:|---:|---|
| V1 (pha 0) | 0.1621 | 0.2412 | |
| Sh (σ chỉ từ hyperprior) | 0.1672 | 0.2492 | |
| **Sq (tách đường)** | **0.1610** | **0.2399** | Sq so với V1: −0.7% / −0.5% → **nhận tách đường** |
| Sqa (Sq + attention trong μ) | 0.1650 | 0.2466 | Sq so với Sh: −3.7% / −3.8% → **giữ context trên q**; Sqa so với Sq: +2.5% / +2.8% → **bỏ attention trong μ** |

Sq ít bit hơn Sh ở 29/30 ảnh và ít hơn Sqa ở 29–30/30 ảnh. Lợi về bit của bước A nhỏ; giá trị là tách đường không tốn bit. Thời gian forward của các run này không dùng được (GPU 5 dùng chung).

### Hạn chót (kiểm trang CLIC ngày 24/11)

Trang [dates](https://clic2027.compression.cc/schedule/2/): validation đóng **01/03/2027**, test 02–09/03, whitepaper 16/03 (AoE). Trang tasks: phải nộp đủ ba rate để được xét giải, và mọi decoder dùng ở test phải đã nộp ở validation. **Không có mốc 15/01 nào trên trang chính thức**; mốc đó trong plan v3 là mốc nội bộ.

### Code đã thêm (src/clic27, chưa chạy train dài)

| Phần | Nơi | Kiểm |
|---|---|---|
| E1 (5×5 số nguyên trên anchor), E2 (mạng sâu 256→192→128) | `gc/model.py` (`model.e1`, `model.e2`) | Khớp bit CPU/CUDA |
| Tách đường Sq / Sh: σ số nguyên trên q, μ float trên ŷ; stream mã q = round(y − μ) | `gc/model.py` (`model.split`), `gc/codec.py` (`_entropy_pass_split`) | Giải đúng mọi thiết bị; ŷ lệch ≤ 3e-8 do μ float (đúng thiết kế) |
| Loss CCA (2410.04847): mạng phụ p(y_k \| hyper, y_<k−1), gradient đảo chiều vào latent | `gc/model.py` (`model.cca`), `gc/train.py` | Bản đúng như bài báo làm bpp nổ (0.4 → 18 trong 100 bước). Thêm: trọng số tăng dần từ 0 trong `train.cca_warmup` bước, và chặn bit phụ ở mức bit chính + 0.5 mỗi phần tử. Với 0.1–0.3 thì ổn định; 1.0 vẫn làm bpp tăng khoảng 2,5 lần. Bước D dùng 0.3 |
| g_s v2: 6 khối + 2 attention cửa sổ ở 1/16, 4 khối ở 1/8; tùy chọn Conv + Haar ngược | `gc/layers.py` (`SynthesisV2`, `UpHaar`, `WindowAttn`), `model.gs_version = 2` | 592 kMAC/px (v1: 463, +28%), 40.6 M tham số; fp16 trên H100: 50 ms/ảnh 2048×1360 (v1: 34) |
| Engine B: conv số nguyên chính xác bằng GEMM int8 (`torch._int_mm`) + depthwise cộng dịch float64, không đụng cờ cuDNN/TF32 toàn cục; chỉ số vị trí tính sẵn, một lần chuyển GPU→CPU mỗi lượt; decoder chạy chồng entropy (stream CUDA riêng, 2 thread) với g_s | `entropy/intnet.py` (`exact_i8_context`), `gc/codec.py` (`EXACT["mode"] = "i8"` mặc định), `gc/decode_main.py` (`--ent-threads`) | Từng lớp khớp đường float64. Trên cùng 30 stream v1: PNG giống hệt decoder cũ (30/30); 13.6 s → 7.1 s cho 30 ảnh (H100 dùng chung, model chưa train, 1.4 bpp). Chạy chồng và tuần tự cho PNG giống hệt |

Test: `tests/test_gc.py` (thêm `test_v2_entropy_roundtrip`), `test_entropy.py`, `test_submission.py`: 28 qua.

**Chưa làm:** đo engine B và g_s trên L4 (bước B, C; cần thuê L4). Chưa so được tốc độ với cổng 0.08 s/MP.

### Job đang chạy

| Job | Nơi | Ghi chú |
|---|---|---|
| v1 dự phòng: rd 200k (DIV2K) → gan 300k → rate 50k (DIV2K + CLIC 2020 train, 12 872 patch) | GPU 6, `gcv1/backup/` (`train.log`), code chụp ở `src_v1` | Bắt đầu 24/11 04:12 UTC, khoảng 14 it/s; dự kiến xong sau khoảng 13 giờ. Chưa có reward nên không chạy align |
| Bước D: D0 v1 → D1 +E1/E2 → D2 +CCA 0.3 → D3 +10×32 → D4 +Sq → D5 +g_s v2, mỗi run rd 100k, cùng seed và dữ liệu; sau mỗi run encode 8 level × 30 ảnh bằng stream thật, Q̂ v0 + LPIPS, BD-rate (toàn dải và level 0–3) | GPU 6 sau v1, `gcv2/stepd/` (`stepd.log`, `bd_vs_D0.md`, `bd_step.md`), code chụp ở `src_snapshot` | Chuỗi cộng dồn: nếu một thay đổi không qua cổng ≤ −2%, các run sau vẫn mang nó và phải chạy lại không có nó |

Script đánh giá: `experiments/gc_v2/stepd_eval.py` (encode, bd); chấm Q̂ bằng `experiments/perceptual/score.py`.

### 8.1 Rate bị dồn ở v1 và sửa cho bước D (24/11)

**Hiện tượng (v1 dự phòng, `gcv1/backup/train.log`).** Trên ảnh CLIC, level 0–5 cho cùng một rate từ đầu đến cuối: khoảng 0,034 bpp ở rd 200k, 0,038 ở gan 180k. Level 6 cho khoảng 0,057 và level 7 khoảng 0,10. LPIPS vẫn giảm đều. Không level nào tới 0,15 hay 0,3 bpp khi quality map bằng 0.

**Nguyên nhân.** v1 điều khiển rate kiểu HiFiC: λ = 8 khi bpp của mẫu vượt mục tiêu của level, còn không thì λ = 0,5. Các mục tiêu (0,035 … 0,45) so với bpp trên patch train 256 px, mà patch khó hơn ảnh CLIC rất nhiều (batch khoảng 0,28 bpp, CLIC khoảng 0,04). Do đó 75–90% mẫu vượt mục tiêu (`over`), level 0–5 cùng nhận λ = 8 và hội tụ về một điểm.

**Sửa cho bước D.** Thêm `rate.lambdas`, một λ cố định cho mỗi level, vào `gc/train.py` và `gc/config.py`; mặc định `None` thì giữ đúng hành vi v1. D0–D5 dùng thang `[16, 8, 4, 2, 1, 0.5, 0.25, 0.12]` (đã hiệu chỉnh, xem dưới). Cả sáu run dùng chung thang nên phép so sánh vẫn công bằng.
- **Hiệu chỉnh 24/11** (GPU 6, chạy song song v1; `handoff/calib_lambda/summary.txt`). Model D0, thang thử `[8 … 0.06]`, 20k bước, bpp ước lượng trên 30 ảnh CLIC, quality map bằng 0:

  | λ | 8 | 4 | 2 | 1 | 0,5 | 0,25 | 0,12 | 0,06 |
  |---|---|---|---|---|---|---|---|---|
  | bpp 20k | 0,060 | 0,091 | 0,130 | 0,177 | 0,230 | 0,290 | 0,359 | 0,439 |
  | LPIPS 20k | 0,206 | 0,166 | 0,133 | 0,110 | 0,095 | 0,087 | 0,082 | 0,079 |

  Các level đã tách hẳn nhau. Rate vẫn còn trôi: level thấp giảm dần (λ = 8: 0,10 → 0,078 → 0,064 → 0,060 qua các mốc 5k–20k), level cao tăng dần. Vì vậy thang cho bước D được dịch xuống một nấc: thêm λ = 16 ở đáy để kẹp được 0,075 từ dưới khi train dài, và bỏ λ = 0,06 vì λ = 0,12 đã cho khoảng 0,36 (đủ kẹp 0,3). Nhóm "level 0–3" của `stepd_eval.py` giờ là λ 16–2, khoảng 0,04–0,13 bpp.
- Vẫn nên xem mốc 20k của D0 để chắc các level phủ đủ 0,075, 0,15 và 0,3.

**v1 dự phòng.** Không sửa run đang chạy. Muốn nộp đủ 0,15 và 0,3 thì phải train lại phần điều khiển rate (hoặc chứng minh quality map đẩy được rate lên); việc này chưa quyết.

### 8.2 Đo GC v1 theo cách nộp bài (24/11)

Đo bằng `experiments/gc_v2/measure/run_measure.sh`: xuất EMA → pipeline encode (quality map + knapsack ở 0,075 / 0,15 / 0,3) → đóng gói → giải mã trong tiến trình mới → Q̂ v0 → Elo ≈ Elo VTM 2025 + 174 × (Q̂ − Q̂ VTM), cùng cách và cùng mốc với `reports/CLIC2025_ket_qua_va_bai_hoc_2026-10-10.md` (cùng `qhat_v0.json`, cùng 30 ảnh, cùng ngân sách byte). Kết quả ở `gcv1/measure/<tên>/elo.md`.

| Checkpoint | Rate | bpp (bs.zip) | Q̂ v0 | Elo ước lượng | so với Vcoder 2025 | so với bộ mix cũ | LPIPS |
|---|---|---|---|---|---|---|---|
| gan 210k, trước khi sửa rate | 0,075 | 0,0735 | −1,153 | 1642 | −287 | −171 | 0,122 |
| gan 220k, 10k bước sau khi sửa | 0,075 | 0,0725 | −1,259 | 1623 | −306 | −189 | 0,124 |
| | 0,15 | 0,1403 | −0,624 | 1791 | −336 | −222 | 0,101 |
| | 0,3 | 0,2734 | −0,257 | 1939 | −308 | −291 | 0,089 |

Để so sánh, MS-ILLM ở cùng ngân sách có LPIPS 0,094 / 0,058 / 0,034.

**Kết luận.** GC v1 với lịch train hiện tại thiếu khoảng 300 Elo so với Vcoder ở cả ba rate, và kém bộ mix cũ 190–290 Elo. Q̂ v0 chỉ khớp người khoảng 81%, nên đây là cỡ độ lớn, nhưng khoảng cách quá lớn để là nhiễu. Theo LPIPS, ở cùng rate GC kém MS-ILLM (cùng họ HiFiC) gấp 1,7–2,6 lần. Nghi vấn chính là quy mô train: rd chỉ 200k bước trên 3.200 patch DIV2K, gan 220k bước; MS-ILLM train vài triệu bước trên OpenImages. Entropy model (bước D) không bù được khoảng cách cỡ này.

**Phụ.** bs.zip chỉ dùng 94 / 91% ngân sách ở 0,15 / 0,3, tức vẫn còn byte chưa tiêu.

**Tốc độ** (H100 dùng chung với 3 job train, nên số bi quan và nhiễu):
- Giải mã 30 ảnh trong tiến trình mới mất 13,7–15,2 s, gồm khoảng 2,4 s nạp model.
- Entropy 0,24–0,27 s/ảnh, synthesis 0,084 s/ảnh, VRAM đỉnh 2,8 GB.
- Trên L4 chưa đo; bộ đo nằm ở `handoff/l4_bench.tar`.

**So sánh mù:** `blind/gc-v1pre-0075-vs-oscar-q3` và `blind/gc-v1pre-0075-vs-osdiff-q2`, mỗi bộ 60 câu, xem `blind/README.md`.

**Vận hành 24/11:** bước D chuyển sang chạy ngay, song song với v1 trên GPU 6 (`gcv2/stepd/run_stepd2.sh`, mỗi lần hai run). `experiments/perceptual/score.py` mặc định dùng chế độ GPU chung (`AEIC_SHARED_SMALL=1`), vì chốt nửa VRAM luôn hỏng trên GPU 6 khi đang train.

**Chuyển bước D sang máy A30 (24/11, 15:00 UTC).** Trên GPU 6, D0 và D1 đã được dừng có checkpoint (21.557 và 20.665 bước). Gói `handoff/stepd_a30.tar` (2,1 GB) gồm:
- code `src_snapshot`, cấu hình D0–D5 và thang λ đã hiệu chỉnh,
- script đánh giá, chấm Q̂ v0 và tính BD-rate,
- trọng số cho metric,
- checkpoint D0/D1 để chạy tiếp.

Hướng dẫn ở `handoff/stepd_a30/HUONG_DAN.md`. Gói đã chạy thử trên GPU 6 với cấu hình thu nhỏ (300 bước, 2 ảnh, hai run song song): cả sáu run đi trọn train → encode → chấm. Phần BD-rate đã được kiểm bằng dữ liệu giả lập 30 ảnh: B dùng ít hơn 10% byte cho ra −10,0%. GPU 6 giờ chỉ còn v1 dự phòng (khoảng 12 it/s).
