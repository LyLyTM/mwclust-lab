# mwclust-lab — Ước lượng phương sai cụm nhiều chiều, nhiều biến kiểm soát

Phòng thí nghiệm chính xác cho *Variance estimation with multi-way
clustering and many regressors* (Baiyun Jing & Anna Mikusheva,
arXiv:2612.28905, nộp 17/12/2026): hồi quy tuyến tính với nhiều biến
kiểm soát (fixed effects hai chiều) và sai số tương quan theo cụm nhiều
chiều, kể cả panel mất cân bằng mạnh. Bài báo đề xuất estimator kiểu
MINQUE của Rao — dạng toàn phương trong phần dư, không chệch với mọi
tập biến kiểm soát và mọi cấu trúc cụm — đặc trưng tường minh qua hệ
tuyến tính `G q = S vec(ωω')`, tính bằng conjugate gradient mà không
nghịch đảo ma trận khổng lồ, và nhất quán dưới điều kiện liên thông
cục bộ của panel. Mô phỏng hiệu chuẩn thí nghiệm bác sĩ X-quang trong
bài báo cho suy luận chính xác ngay cả panel thưa, mất cân bằng, trong
khi estimator hiện có đánh giá thấp bất định đáng kể.

**English summary.** Exact-rational laboratory for MINQUE variance
estimation under multi-way clustering with many controls
(arXiv:2612.28905): residual-maker `M` and OLS weights `ω` in
`Fraction` arithmetic, minimum-norm MINQUE weights solving
`G q = S vec(ωω')` fraction-free (Bareiss) and by conjugate gradients,
naive/CGM two-way sandwich, diagonal (CJN-style) MINQUE, dof-scaled and
"bad" `(ω'ê)²` benchmarks, and exact bias/variance/MSE of every
estimator via Rademacher monomial algebra — including the paper's
worker–firm factor error `e_if = u_i v_f + σ_c c_f x_if + ε_if` in
discrete analogue — plus exact small-panel CI coverage and Gaussian
Monte Carlo coverage for larger panels. Standard library only.

## Phạm vi & phương pháp

- Đã đọc abstract + toàn văn HTML Mục 1–3 (giới thiệu, mô hình (1),
  tập cặp tương quan `T`, estimator naive, MINQUE (2)–(4), đặc trưng
  (5)–(6), tính bằng conjugate gradient Mục 2.3, giả thiết nhất quán
  Mục 3 và mô tả Hình 1 trong Mục 2.1). Chưa đọc chứng minh Mục 4–5,
  chi tiết mô phỏng Mục 6, ứng dụng Mục 7 và phụ lục trực tuyến; số
  liệu mô phỏng của bài báo không được tái lập, mọi số dưới đây là của
  analogue tự dựng này.
- **Thiết kế chính xác (Fraction)**: panel cân bằng/thưa/vòng/hub/
  singleton, fixed effects một/hai chiều hoặc biến kiểm soát ngẫu
  nhiên; `M = I − B(B'B)⁻¹B'` trên cơ sở độc lập của `W`,
  `ω = Mx/(x'Mx)`, leverage `1 − M_ii`.
- **MINQUE chính xác**: `q*` nghiệm chuẩn nhỏ nhất của `Gq = b`,
  `G_(a,b),(c,d) = M_ac M_bd`, giải qua `G²λ = b`, `q* = Gλ` bằng khử
  Bareiss không phân số trên hệ nguyên đã rescale; kiểm chứng tuyệt đối
  `Gq* = b`, `Ω = MQM` thỏa (A) `M Ω M = Ω` và (B) `Ω|_T = ωω'`.
  Panel lớn dùng conjugate gradient float đúng Mục 2.3 (chỉ qua tích
  `MQM`), đối chiếu khớp nghiệm chính xác tới ~1e-16.
- **Moments chính xác không mô phỏng**: sai số là đa thức đa tuyến tính
  của các cú sốc Rademacher độc lập (iid dị phương sai; cú sốc hàng +
  cột + riêng; dạng factor `u_i v_f + σ_c c_f x_if + ε_if`). Đơn thức
  trực chuẩn nên kỳ vọng/phương sai/MSE của mọi dạng toàn phương
  `e'Ae` là số hữu tỉ tuyệt đối. Độ phủ CI panel nhỏ liệt kê toàn bộ
  `2^k` vector dấu (Gray code); panel lớn hơn dùng MC Gaussian 8000
  lượt, seed cố định, ghi rõ là MC.
- Estimator đối chứng: naive plug-in phần dư trên `T`; sandwich hai
  chiều CGM trên score `ω_l ê_l`; diag = MINQUE tính như sai số độc
  lập (kiểu Cattaneo–Jansson–Newey); dof = naive × `n/(n−rank)`;
  bad = `(ω'ê)²`.

## Phát hiện chính

- **Đẳng thức tuyệt đối**: naive ≡ CGM như ma trận dạng toàn phương
  (cùng một estimator, hai cách viết) ở mọi thiết kế đã thử; `Gq* = b`
  tuyệt đối; MINQUE và bad không chệch tuyệt đối (`E = V` đúng từng
  phân số) ở mọi kịch bản. Ngược lại diag ≡ MINQUE *như ma trận* ở
  panel vòng và sparse5x5 nhưng không ở panel cân bằng 4×4 — ở đó hai
  estimator chỉ trùng moments dưới sai số trao đổi được.
- **Thêm fixed effects làm naive/CGM sụp dần** (cân bằng 4×4, factor
  `σ_c=2`): `E/V` đi 1,000 (không kiểm soát) → 1,062 (intercept) →
  0,917 (FE hàng) → 0,854 (FE hai chiều); diag đi 0,600 → 0,556. Đúng
  hướng Hình 1 của bài báo. Nhân dof `n/(n−rank)` sửa quá tay: 1,519.
- **Nhiều biến kiểm soát ngẫu nhiên còn tệ hơn**: panel 5×4 thêm
  0→12 biến kiểm soát, leverage cực đại 0,05→0,87, naive `E/V`
  1,027→0,511 trong khi MINQUE giữ 1,000 — nhưng RMSE/V của MINQUE
  phình 0,636→1,077, tức không chệch mua bằng phương sai.
- **Panel thưa/mất cân bằng là nơi naive chết**: vòng 8 (mỗi hàng/cột
  2 quan sát, rank 15/16) naive `E/V = 0,188`, sparse mỏng 6×6 là
  0,358, hub 0,750; dof ở vòng vọt lên 3,000. MINQUE vẫn 1,000 nhưng
  RMSE/V ~1,35 — ở bậc tự do phần dư 1, MINQUE ≡ bad ≡ diag.
- **Trao đổi được là toàn bộ câu chuyện của diag**: diag không chệch
  tuyệt đối dưới iid dị phương sai, cú sốc hàng+cột+riêng và factor
  `σ_c=0` (kiểu Proposition 1 của bài báo), nhưng sụp theo `σ_c`:
  `E/V` = 1,000/0,926/0,778/0,556/0,407 tại `σ_c` = 0/0,5/1/2/4
  (4×5). Cú sốc hàng bị FE hàng hấp thụ hoàn toàn nên đổi thang cú sốc
  hàng không đổi bất kỳ moments nào — kiểm chứng tuyệt đối.
- **Sai tập cụm `T` thì MINQUE cũng chệch**: FE hàng + factor
  `σ_c=2`, MINQUE với `T` = diag/hàng/cột/hai chiều cho `E/V` =
  0,667/0,667/1,000/1,000 — thiếu chiều cụm nào có tương quan thật
  (không bị FE hấp thụ) là mất không chệch; thừa chiều chỉ tốn RMSE
  (0,690 cột so 0,784 hai chiều).
- **Giá của không chệch giảm theo cỡ panel**: RMSE/V MINQUE so naive
  là 1,283 (4×4, `σ_c=0`), 1,233 (4×4, `σ_c=2`), 1,146 (6×6), 1,075
  (10×10); RMSE/V MINQUE tự nó giảm 1,302 → 0,364 từ 3×3 tới 10×10
  trong khi diag *tệ đi* 1,302 → 0,742 (bias không rửa trôi) và bad
  đứng yên ~1,37 (không nhất quán, đúng cảnh báo của bài báo).
- **Độ phủ không tự động đẹp dù không chệch** (MC Gaussian): tại
  `σ_c=0`, MINQUE phủ 0,819/0,815 (4×4/6×6) với P(âm) ~0,15 — phương
  sai của estimator giết độ phủ — trong khi diag phủ 0,956/0,948.
  Tại `σ_c=2` MINQUE phủ 0,949/0,981/0,993 (4×4/6×6/8×8), diag sụp
  0,858/0,775/0,722. Bad phủ 1,000 tầm thường vì `V̂ = t²`.
  Liệt kê Rademacher chính xác ở 3×3 cho độ phủ ~1,000 mọi estimator:
  cú sốc bị chặn che giấu vấn đề mà Gaussian phơi ra.
- **Tập trung điều trị (Giả thiết 1)**: tỉ số `Σ_T ω²ω²/(ω'ω)²` bằng
  0,375 (checkerboard 6×4) so 0,775 (điều trị một hàng), và RMSE/V
  MINQUE nhảy 0,701 → 1,357 — điều trị dồn một cụm làm estimator
  không chệch trở nên vô dụng dù bias vẫn 0.
- **`G` suy biến nặng nhưng hệ vẫn có nghiệm**: panel 3×3 FE có
  30/45 trị riêng 0, vòng 6 có 35/36; trị riêng dương nhỏ nhất
  0,25–0,5 ở các thiết kế nhỏ. Conjugate gradient hội tụ 2 vòng ở
  panel cân bằng (đối xứng) nhưng ~24 vòng ở panel thưa ngẫu nhiên
  (n=51–88, residual <1e-12) — và mỗi vòng tốn tích `MQM` đặc, nên
  bản cài đặt ngây thơ này chậm hơn hẳn con số của bài báo ở n lớn.

## Chạy

```bash
python3 -m unittest discover -s tests   # 25 test
python3 benchmarks/bench_mwclust.py     # 15 bảng, ~55 giây
```

Giới hạn đã biết: nghiệm MINQUE chính xác bằng Bareiss chỉ khả thi khi
`|T| ≲ 160` (panel ≲ 20 quan sát hai chiều); lớn hơn dùng CG float.
Độ phủ liệt kê chính xác giới hạn `k ≤ 20` cú sốc. Chưa cài điều kiện
liên thông cục bộ Mục 4–5, estimator DDG của Davezies và cộng sự, hay
hiệu chuẩn bác sĩ X-quang của bài báo.
