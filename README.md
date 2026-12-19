# repeatq-lab

Mô phỏng đồ chơi của bài báo **"When can repeated queries dominate a single
query?"** (Han, Lyu, Xu & Zhou, arXiv:2612.29194, nộp 17/12/2026):
https://arxiv.org/abs/2612.29194

## Bài toán

Có `n` câu hỏi nhị phân. Hỏi câu `i` trả về `+1` với xác suất
`p_i = (1 + mu_i)/2`, độc lập mỗi lần; `mu_i` là trung bình đáp ứng chưa
biết. Đáp án đúng có trung bình `theta`, và giả thiết duy nhất là **năng lực
trung bình** `mu . theta > 0` — hỏi một lần mỗi câu thắng đoán mò tính trung
bình, nhưng từng câu riêng lẻ có thể sai quá nửa số lần. Hỏi lặp rồi lấy đa
số từng câu (self-consistency) khi đó khuếch đại cả lỗi: nó có thể tệ hơn
hỏi một lần. Câu hỏi: thủ tục nào **trội baseline một-lần-hỏi** (không bao
giờ tệ hơn, với mọi `mu, theta` thỏa năng lực trung bình)?

Bài báo chứng minh: trội khi và chỉ khi dự đoán kỳ vọng là `c(mu) * mu` với
hệ số chung `1 <= c(mu) <= 1/||mu||_inf` (Mệnh đề 2.5). Oracle đạt
`c = 1/||mu||_inf`; **deficit** `eta = 1 - ||mu||_inf * c` là phần lợi thế
của oracle so với đoán mò mà thủ tục không lấy được. Dưới trần hỏi lẻ cố
định `k_i`, quy tắc ngẫu nhiên hóa dạng đóng (Algorithm 1, công thức 3.9)
đạt `c*(mu) = E[min_j D_{k_j}(u_j)]` và tối ưu đều (Định lý 3.1), trong đó
`D_K(u) = 2 * sum_{w<=u} C(K,w)/C(K,u) - 1` (công thức 3.5). Ngân sách tổng
`B <= 2n` thì không thủ tục trội nào cải thiện được baseline; `B = 2n + r`
có Algorithm 2 (Mệnh đề 4.1); `B` lớn có thủ tục hai giai đoạn dồn lượt hỏi
vào các câu nhất quán nhất (Algorithm 3), deficit minimax cỡ `B^{-1/2}` với
hằng số cục bộ sắc `F_tau(h)` (Định lý 4.2–4.3).

Repo này cài mọi thứ bằng **kỳ vọng nhị thức chính xác** (không Monte
Carlo): `D_K` truy hồi O(K), `c*` qua tích phân survival của min, điểm
`f*` theo (3.9), baseline đa số/plug-in/majority-or-random/tempered,
Algorithm 2 liệt kê toàn bộ để đối chiếu công thức, Algorithm 3 liệt kê
chính xác giai đoạn một, giới hạn `F_tau(h)` dạng đóng, và hai hệ số trần
chẵn `c_pm` của Nhận xét 3.3.

## Chạy

```bash
python3 -m unittest discover -s tests -v        # 20 test
PYTHONPATH=. python3 benchmarks/bench_repeatq.py  # 15 bảng, ~13 giây
```

## Phát hiện chính (đo được, kỳ vọng chính xác)

- **Tái lập tuyệt đối số liệu bài báo.** Khoảng cách lớn nhất
  `|sqrt(B) eta - F_0.6(h)|` trên lưới h là 0,078 / 0,022 / 0,008 tại
  B = 50 / 202 / 802 — đúng ba số Hình 3 công bố. Algorithm 3 tại
  `mu = (0.6, 0.6, 0.2)`, B = 10.000 cho caps kỳ vọng
  (4248,7; 4248,6; 1403,7) và deficit đã scale 1,199 so với trần đều 1,302;
  ca câu thứ ba gần hơn `mu = (0.6, 0.6, 0.5)` cho 1,315 — khớp Hình 4.
  Ô điểm `f*` cũng khớp: K=7 chia (5–2, 4–3) cho 11/105 ≈ 0,105 (dưới
  trung bình mẫu 1/7), K=11 chia (7–4, 6–5) cho −31/1155 ≈ −0,027 — quy
  tắc tối ưu dự đoán **thiểu số** với xác suất 51,3%.
- **Đa số từng câu là cái bẫy, và càng hỏi càng tệ.** Ví dụ 1 của bài báo
  (`mu = (0.8, 0.4)`, đáp án (yes, no)): baseline 0,600, đa số K=3 đã tụt
  0,594, K=101 về 0,500; quy tắc trội tối ưu leo 0,611 → 0,625 = oracle.
  Nhưng khi đáp án là (yes, yes) đa số thắng áp đảo (0,878 tại K=3 so
  0,834 của quy tắc trội; oracle trội chỉ 0,875) — cái giá của bảo đảm
  không-bao-giờ-tệ-hơn là bỏ phần lớn lợi ích khi predictor thật sự tốt
  mọi câu. Độ lệch tỉ lệ `psi_i/mu_i` của đa số tại `mu = (0.6, 0.2)` tăng
  0,16 → 0,91 khi K = 3 → 11; worst-theta gain −0,045 tại K=11.
- **Plug-in và majority-or-random chỉ đúng ở K nhỏ.** Plug-in
  `xbar/||xbar||_inf` trùng tối ưu tại K=3 nhưng phá trội ngay K=5
  (spread 0,021, worst-theta −0,0008) và tệ dần theo K. Majority-or-random
  tối ưu đúng K=3, 5; từ K=7 hai tọa độ mang hệ số khác nhau
  (1,441/1,410 so c* = 1,447) và khoảng cách widen theo K (K=15:
  1,570/1,342). Tempered majority (pha 50% đa số + 50% trung bình mẫu)
  vẫn không trội ở mọi K — pha loãng chỉ thu nhỏ vi phạm đúng tỉ lệ pha.
- **Một câu gần tất định bóp nghẹt cả tập.** `mu = (0.95, 0.5, 0.5)`, K=21:
  c* chỉ 1,052 (so 1,491 khi cả ba là 0,5) vì câu đầu đồng thuận 58,8%
  số lần và mỗi lần đồng thuận ép `D* = 1`, mọi câu quay về một đáp ứng
  ngẫu nhiên. `mu_1 = 0.99` thì c* = 1,010. Hệ quả thực hành: tập câu hỏi
  càng chứa câu "dễ đến mức luôn cùng một đáp án" thì bảo đảm trội càng
  không mua được gì, dù các câu còn lại rất cần hỏi lặp.
- **Lợi ích chết theo cấp số nhân theo số câu.** `mu_i = 0.5` mọi câu,
  K=3: c*−1 là 0,211 tại n=2, 0,0021 tại n=10, 6,7e-6 tại n=20. K=9 giữ
  được 0,0045 tại n=50; K=21 giữ 0,131. Muốn bảo đảm trội có ý nghĩa trên
  tập lớn, K phải tăng ít nhất logarit theo n (Nhận xét 3.2) — cận của bài
  báo lỏng hơn thực tế khoảng 2 bậc tại K nhỏ.
- **Ngân sách cố định: chia đều thắng dồn cục bộ, và một cap = 1 giết
  hết.** `mu = (0.6, 0.55, 0.2)`, tổng caps 63: chia đều (21,21,21) cho
  eta 0,130, dồn cho câu dẫn đầu (41,11,11) eta 0,152, dồn cho câu yếu
  (11,11,41) eta 0,176; bất kỳ cap nào bằng 1 thì c* = 1 đúng tuyệt đối.
  Chỉ khi đã biết câu nào dẫn đầu (giai đoạn một của Algorithm 3) việc
  dồn mới thắng, và chỉ từ B ≈ 1000 trở lên ở cấu hình Hình 4a; ở
  B = 100–300 hai giai đoạn còn thua chia đều (1,300/1,305 so 1,244/1,282)
  — chi phí học phân bổ. Câu thứ ba càng gần cặp dẫn đầu, hai giai đoạn
  càng không bao giờ thắng trong dải B đã đo (1,316 so 1,302 tại 10.000).
- **Dưới 3n lượt hỏi, Algorithm 2 là đường duy nhất.** Trần lẻ đều cho
  c = 1 đúng tuyệt đối khi B < 3n; Algorithm 2 tại n=3, mu = 0.6 mọi câu
  cho c = 1,011 (B=7) và 1,033 (B=8) nhờ kiểm tra bất đồng ở các câu
  ngoài tập S cấp thừa số `1 - mu_j^2` còn thiếu. Liệt kê toàn bộ khớp
  công thức Mệnh đề 4.1 tới 1e-10.
- **Deficit worst-case bám đúng thang minimax.** Trên lưới mu hòa nhau tại
  mức max, eta worst-case / thang `r_{B,n}(kappa)` nằm 0,52–1,28 và tăng
  theo n (hệ số logarit), giảm như `B^{-1/2}` theo B. Hòa nhau ở đỉnh là
  cấu hình tệ nhất: `mu = (0.6, 0.6)` eta tại K=101 vẫn 0,073 trong khi
  `mu = (0.6, 0.2)` eta ≈ 0,0001 — tách đỉnh ra thì deficit chết theo cấp
  số nhân, hòa đỉnh thì chết như căn bậc hai.
- **Chia nhóm con: lợi lớn nhưng bảo đảm yếu đi.** `mu = (0.8, 0.75, 0.3,
  0.25)`, K=9: một hệ số chung c = 1,112; hai nhóm riêng cho
  c = 1,121 và 1,850, accuracy 0,845 so 0,792 khi đáp án cùng dấu — nhưng
  tụt dưới baseline (0,590 so 0,625) khi nhóm yếu sai dấu, vì bảo đảm khi
  đó cần năng lực trung bình **trong từng nhóm**, không phải toàn tập.
- **Trần chẵn không có tối ưu đều, đo được.** n=2, k=(4,4): `c+` và `c-`
  cắt nhau theo dấu `mu_1 mu_2` với khoảng cách tới 0,032; trần lẻ (5,5)
  cho c* cao hơn cả hai ở mọi cấu hình đã đo (ví dụ 1,313 so 1,218/1,186
  tại mu = (0.6, 0.4)) — thêm một lượt hỏi cho mỗi câu mua cả tối ưu đều
  lẫn hệ số lớn hơn.

## Giới hạn của mô phỏng

- Kỳ vọng chính xác trên mô hình nhị phân của bài báo; không có LLM thật,
  không phụ thuộc giữa các lượt hỏi, không phản hồi đáp án.
- Worst-theta gain đo trên lưới theta bước 0,01 với ràng buộc
  `mu.theta >= 0,002`; spread tỉ lệ là chứng cứ trội/không-trội chính xác.
- Worst-case deficit quét họ hòa-đỉnh, chưa tối ưu liên tục trên toàn bộ
  `{||mu||_inf >= kappa}`.
- Algorithm 3 liệt kê giai đoạn một chính xác cho n=3; n lớn hơn cần lấy
  mẫu hoặc gộp mẫu |xbar| thông minh hơn.

## English summary

Toy simulation of Han, Lyu, Xu & Zhou, "When can repeated queries dominate a
single query?" (arXiv:2612.29194). With only average competence
`mu . theta > 0`, separate majority votes can underperform a single query
per question; a procedure dominates the baseline iff its mean prediction is
a common multiple `c(mu) mu` with `1 <= c(mu) <= 1/||mu||_inf`. This repo
implements, with exact binomial expectations (no Monte Carlo), the
uniformly optimal odd-cap rule `c*(mu) = E[min_j D_{k_j}(u_j)]` and its
scores (eq. 3.9), majority/plug-in/majority-or-random/tempered baselines,
Algorithm 2 for budgets `2n + r`, the two-stage allocation of Algorithm 3
by exact first-stage enumeration, the local limit `F_tau(h)`, and the
even-cap factors of Remark 3.3. It reproduces the paper's Figure 3 gaps
(0.078/0.022/0.008) and Figure 4 numbers (expected caps
4248.7/4248.6/1403.7, scaled deficits 1.199 vs 1.302, and 1.315 for the
closer third question) exactly, and measures how majority voting's
dominance violation grows with K, how one near-deterministic question or a
single cap of 1 strangles the whole collection, how the gain dies
exponentially in the number of questions at fixed K, and why splitting
into subcollections trades a weaker guarantee for a much larger factor.
20 unit tests, 15 benchmark tables (~13 s).
