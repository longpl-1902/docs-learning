# Lịch học theo tuần

[← Mục lục](README.md)

Lịch này trả lời ba câu cho mỗi tuần: đọc mục nào, làm bài nào, cuối tuần phải có gì trong tay.

## 1. Cách dùng

- **Nhịp:** 54 tuần, mỗi tuần khoảng 12 giờ kể cả chương 10, chưa tính nghỉ. Nên dự trù thêm 4–6 tuần dự phòng.
- **Đọc bảng:** "Đọc" là số mục của chương đang học. "Làm" là số bài trong mục Bài tập của chương đó, hoặc code phải tự gõ lại. "Sản phẩm" là thứ bạn mở ra kiểm được vào cuối tuần.
- **Giờ:** là **ước lượng của người soạn lịch**, chưa đo trên người học nào. Số giờ gồm đọc, làm, 1 giờ ôn và 1 giờ nhật ký. Chưa gồm chương 10: từ tuần 10 cộng thêm khoảng 1 giờ. Tuần từ 13 giờ trở lên ghi **nặng**.
- **Tổng giờ:** cột Giờ cộng với chương 10 ra khoảng 650 giờ (ước lượng). Ở nhịp 12 giờ là khoảng 54 tuần, nhịp 11 giờ khoảng 59 tuần, nhịp 10 giờ khoảng 65 tuần. Nhịp 11 giờ thì dùng gần hết 4–6 tuần dự phòng; nhịp 10 giờ thì cần nhiều hơn.
- **Sau 4 tuần:** so giờ thật của bạn với cột Giờ để biết mình nhanh hay chậm hơn bao nhiêu.
- **Bài ★★★:** mỗi chương bắt buộc một bài. Có bài cần nhiều giờ hơn chỗ lịch dành cho nó. Chọn bài vừa sức, hoặc dùng tuần dự phòng.

**Khi bị trễ**, làm theo thứ tự:

1. Đừng bỏ cổng. Cổng là thứ duy nhất cho biết bạn đã qua được hay chưa.
2. Bớt bài ★★ trùng ý. Ví dụ: chương 04 bài 5, chương 05 bài 6. Ghi lại để làm bù.
3. Dùng tuần dự phòng ở cuối mỗi chặng.
4. Vẫn trễ thì lùi cả lịch. Đừng dồn hai tuần vào một.

**Khi chỉ có 5–7 giờ một tuần:** giữ nguyên thứ tự, mỗi tuần trong lịch làm trong hai tuần. Tổng khoảng hai năm. Tuần **nặng** có thể cần ba tuần. Đừng học hai chương song song để đuổi.

## 2. Bắt đầu từ tuần nào

Làm [bài kiểm tra đầu vào](00-kiem-tra-dau-vao.md) trước tuần 1, khoảng 2 giờ.

| Kết quả | Làm trước | Rồi vào |
|---|---|---|
| A chưa đạt | Không có | Tuần 1. Phần B đạt thì chương 02 chỉ làm cổng |
| A đạt, B chưa đạt | Cổng chương 01 | Tuần 5 |
| A và B đạt, C chưa đạt | Cổng chương 01, 02 | Tuần 10 |
| A, B, C đạt, D chưa đạt | Cổng chương 01, 02; bài ★★ và cổng chương 03 (khoảng 3 tuần, ước lượng) | Tuần 18 |
| Đạt cả bốn phần | Như dòng trên, thêm cổng chương 04 (khoảng 4 tuần, ước lượng) | Tuần 25 |

- Phần C đạt mà A hoặc B chưa đạt: khi tới chương 03, chỉ làm bài ★★ và cổng.
- Trượt một cổng làm trước thì học chương đó theo lịch.
- Tính từ tuần vào đến tuần 54: vào tuần 10 còn 45 tuần, tuần 18 còn 37, tuần 25 còn 30, chưa kể phần làm trước.
- Nhảy qua tuần 10 trở đi thì bạn lỡ phần đầu của chương 10. Làm bù mục 1–3 và bài 1 của chương 10 trong những tuần đầu.

**Học một mình:** vài việc trong lịch cần người thứ hai.

- Bài 7 chương 04: tự cài lỗi, để một tuần rồi tự tìm.
- Review design doc: [chương 10 mục 7](10-chuan-doi-ngu-gioi.md#7-viết-và-review-design-doc).
- Phỏng vấn thử: [chương 10 mục 14](10-chuan-doi-ngu-gioi.md#14-cổng-kiểm-tra).
- Chấm đồ án: [chương 09 mục 6.2](09-do-an.md#62-nhờ-người-khác-chấm).

## 3. Lịch từng chương

Cột "Chương 10" là phần học song song, khoảng 1 giờ, dùng số mục, số bài và số paper của [chương 10](10-chuan-doi-ngu-gioi.md).

### Chương 01: Lập trình (tuần 1–4)

[Chương 01](01-lap-trinh.md)

| Tuần | Đọc (mục) | Làm | Sản phẩm cuối tuần | Giờ (ước) |
|---|---|---|---|---|
| 1 | 1; lướt trước 6, 7 | Cài môi trường, chạy `pytest`; gõ lại đoạn generator và dataclass; bài 1 | `top_k` qua 3 test | 10 |
| 2 | 2 | Chạy `bench.py`; bài 2, 3, 4 | k-NN bằng NumPy cho cùng nhãn với scikit-learn; softmax không ra `nan` | 11 |
| 3 | 3, 4 | Gõ lại `pipeline.py` và test; bài 5, 6 | Test qua sau khi thêm bước loại số âm; truy vấn lũy kế chạy được | 12 |
| 4 | 5, 7, 8 | ★★★ tự chọn: bài 7 hoặc 8; **cổng** (3 giờ) | Bài thử thách chạy được; mọi ô cổng được đánh dấu | 12 |

### Chương 02: Toán (tuần 5–9)

[Chương 02](02-toan.md)

| Tuần | Đọc (mục) | Làm | Sản phẩm cuối tuần | Giờ (ước) |
|---|---|---|---|---|
| 5 | 1; lướt trước 6, 7 | Gõ lại `pca.py`; tự nhân ma trận theo ba cách nhìn trên giấy | `pca.py` của bạn ra cùng phương sai với bản của khóa | 10 |
| 6 | 2 | Gõ lại `gradcheck.py`; bài 1, 2, 3, 4 | Bốn lời giải trên giấy, gradient bài 2 khớp `numerical_grad` | 12 |
| 7 | 3 | Bài 5, 6 | Hai lời suy ra, viết đủ từng bước | 11 |
| 8 | 4 | Gõ lại `bootstrap.py`; bài 7; ★★★ tự chọn: bài 8 hoặc 9 | Script mô phỏng in số lần khoảng tin cậy không chứa 0; bài thử thách có hình hoặc bảng | 12 |
| 9 | 5, 7, 8 | Ôn lại các lời suy ra; **cổng** (2 giờ) | Mọi ô cổng được đánh dấu | 9 |

### Chương 03: ML cổ điển (tuần 10–17)

[Chương 03](03-ml-co-dien.md)

| Tuần | Đọc (mục) | Làm | Sản phẩm cuối tuần | Giờ (ước) | Chương 10 |
|---|---|---|---|---|---|
| 10 | 1, 2; lướt trước 9, 10 | Gõ lại `leakage.py`; bài 1, 7 | k-fold khớp scikit-learn; test bắt được rò rỉ theo thời gian | 11 | mục 1; bài 1 |
| 11 | 3 | Gõ lại `logreg.py`; bài 3 | Trọng số khớp scikit-learn; chứng minh MSE và MAE | 11 | mục 2 |
| 12 | 4, 5 | Gõ lại `gbm.py`; bài 4, 5 | GBM phân loại chạy được; hình learning curve kèm kết luận | 12 | mục 3 |
| 13 | 6 | Gõ lại `threshold.py`; bài 2, 6 | Hàm metric khớp scikit-learn; biểu đồ hiệu chỉnh trước và sau | 12 | mục 4 |
| 14 | 7, 8 | ★★★ tự chọn: bài 8 hoặc 9 (chọn đề, baseline) | Một trang đặt bài toán, baseline có điểm | 11 | mục 5 |
| 15 | Đọc lại mục 2 | Làm tiếp bài thử thách | Model chính có điểm cross-validation | 11 | bài 3 |
| 16 | Đọc lại mục 7 | Hoàn tất bài thử thách: phân tích lỗi, báo cáo | Báo cáo ngắn hoặc cây quyết định qua test | 11 | bài 6 |
| 17 | 9 đến 11 | Ôn; **cổng** (một ngày) | Mọi ô cổng được đánh dấu | 11 | mục 9: 8 câu ML |

Tuần dự phòng và [điểm dừng 1](#4-bốn-điểm-dừng-lớn) đặt ở đây.

### Chương 04: Deep learning (tuần 18–24)

[Chương 04](04-deep-learning.md)

| Tuần | Đọc (mục) | Làm | Sản phẩm cuối tuần | Giờ (ước) | Chương 10 |
|---|---|---|---|---|---|
| 18 | 1, 2; lướt trước 9, 10 | Gõ lại `autograd.py`; bài 1 | Test `tanh`, `exp`, `mean` khớp PyTorch | 12 | mục 8; bài 2 |
| 19 | 3 | Gõ lại `init_demo.py`; bài 5, 6 | BatchNorm chạy đúng hai chế độ; bảng chuẩn gradient có và không kết nối tắt | 11 | mục 10 |
| 20 | 4, 5 | Gõ lại `train_digits.py`; bài 3, 4 | Adam tự viết khớp `torch.optim.Adam`; ghi chép thí nghiệm `zero_grad` | 12 | paper 1 (ghi chú) |
| 21 | 6 | Bài 7 (cần một người bạn; không có thì cài lỗi, để một tuần rồi tự tìm) | Bảng 5 lỗi: triệu chứng và cách tìm | 10 | paper 2 |
| 22 | 7, 8 | Bài 2; ★★★ tự chọn: bài 8 hoặc 9 (chuẩn bị dữ liệu) | Số tham số tính tay khớp code; dữ liệu và baseline của bài thử thách | 11 | mục 13 |
| 23 | Đọc lại mục 6 | Làm tiếp bài thử thách | Báo cáo có bảng kết quả | 11 | paper 3 |
| 24 | 9 đến 11 | Ôn; **cổng** (một ngày) | Mọi ô cổng được đánh dấu | 11 | mục 7 |

### Chương 05: Transformer và LLM (tuần 25–31)

[Chương 05](05-transformer-llm.md). Bài 1 và 2 nói về attention nhưng cần `gpt.py` chạy được, nên nằm ở tuần 26.

| Tuần | Đọc (mục) | Làm | Sản phẩm cuối tuần | Giờ (ước) | Chương 10 |
|---|---|---|---|---|---|
| 25 | 1, 2; lướt trước 11, 12 | Gõ lại `bpe.py` và phần attention | Attention của bạn qua test nhân quả | 11 | paper 4 |
| 26 | 3, 4 | Gõ lại `gpt.py`; bài 1, 2 | GPT của bạn học được phép cộng; ghi chép hai thí nghiệm | 12 | paper 5 (ghi chú) |
| 27 | 5 | Bài 3, 5, 6 | Test KV cache vẫn qua với RoPE; bảng ước lượng bộ nhớ | 12 | paper 6 |
| 28 | 6 | Bài 4; kể lại từ trí nhớ các giai đoạn tạo một LLM | Số bước để đạt 95% theo hai cách viết đáp án | 10 | paper 7 |
| 29 | 7 | Gõ lại `lora.py`; bài 7, 8 | Hình đánh đổi giữa phép cộng và phép trừ; lời giải thích bài 8 | 12 | paper 8 |
| 30 | 8, 9 | ★★★ tự chọn: bài 9, 10 hoặc 11 | Kết quả bài thử thách, kể cả khi xấu | 12 | paper 9 (ghi chú) |
| 31 | 10 đến 13 | Ôn; **cổng** (một ngày) | Mọi ô cổng được đánh dấu | 11 | paper 10 (ghi chú) |

Tuần dự phòng và [điểm dừng 2](#4-bốn-điểm-dừng-lớn) đặt ở đây.

### Chương 06: Backend cho AI (tuần 32–35)

[Chương 06](06-backend.md). Chương này nhiều code. Mục 6 (hàng đợi, lease) có riêng một tuần.

| Tuần | Đọc (mục) | Làm | Sản phẩm cuối tuần | Giờ (ước) | Chương 10 |
|---|---|---|---|---|---|
| 32 | 1 đến 5; lướt trước 12, 13 | Chạy API; gõ lại `retry.py`; bài 1, 3, 4 | Token bucket qua test với đồng hồ giả; thời gian chờ tính tay khớp code | 12 | nghỉ |
| 33 | 6 | Gõ lại phần lõi của `store.py`, `worker.py`; bài 5, 6 | Test hủy job qua; số lần gọi xuống đáy trước và sau khi sửa | 11 | nghỉ |
| 34 | 7, 8, 9 | Chạy `loadtest.py`; bài 2, 7 | Phân trang cursor có test; test ngắt luồng qua server thật | 11 | nghỉ |
| 35 | 10 đến 14 | ★★★ tự chọn: bài 8 hoặc 9; **cổng** (nửa ngày) | Mọi ô cổng được đánh dấu | 12 | nghỉ |

### Chương 07: Ứng dụng LLM (tuần 36–43)

[Chương 07](07-ung-dung-llm.md)

| Tuần | Đọc (mục) | Làm | Sản phẩm cuối tuần | Giờ (ước) | Chương 10 |
|---|---|---|---|---|---|
| 36 | 1, 2, 3; lướt trước 12, 13 | Gõ lại `llm.py`, chạy với API giả | Hàm gọi API xử lý đủ các `stop_reason`, có test | 10 | phỏng vấn thử 1; mục 9: 9 câu deep learning, 6 câu hệ thống |
| 37 | 4, 5 (5.1, 5.2) | Bài 3, 5 | Schema mới qua test; số câu cần thiết khớp mô phỏng | 11 | paper 11 |
| 38 | 5 (5.3) | Gõ lại `eval_stats.py`; bài 6 | Bảng sens, spec, kappa, tỷ lệ hiệu chỉnh | 10 | mục 9: 8 câu đánh giá |
| 39 | 6 | Gõ lại `chunking.py`, `search.py`; bài 1, 2, 4 | BM25 tính tay khớp code; bảng quét cỡ chunk | 13 (**nặng**) | nghỉ |
| 40 | 7, 8 | Gõ lại `agent.py`, gọi một tool qua MCP; bắt đầu gom tài liệu và câu hỏi cho bài thử thách | Agent của bạn chạy với API giả; 30 câu hỏi đầu tiên | 12 | paper 12 (ghi chú) |
| 41 | 9, 10 | Bài 7, 8, 9 | Test trần chi phí, ba kiểu tiêm lệnh, một đường rò quyền | 13 (**nặng**) | paper 13 (ghi chú) |
| 42 | Đọc lại mục 5 | ★★★ tự chọn: bài 10 hoặc 11 | Báo cáo eval theo [mau/eval-report.md](mau/eval-report.md) | 12 | paper 14 (cuối thứ tự đọc); mục 9: 4 câu bảo mật, 5 câu hành vi |
| 43 | 11 đến 14 | Ôn; **cổng** (một ngày) | Mọi ô cổng được đánh dấu. Giữ code và test: chương 08 và 09 dùng lại | 11 | mục 6; bài 5 |

Tuần dự phòng và [điểm dừng 3](#4-bốn-điểm-dừng-lớn) đặt ở đây.

### Chương 08: Vận hành (tuần 44–48)

[Chương 08](08-van-hanh.md)

| Tuần | Đọc (mục) | Làm | Sản phẩm cuối tuần | Giờ (ước) | Chương 10 |
|---|---|---|---|---|---|
| 44 | 1, 2, 3; lướt trước 13, 14 | Chạy `gate.py` và script phát hành, gõ lại phần lõi; bài 5 | Một bản accuracy không đổi bị Brier chặn | 12 | design doc 1 (đề ở bài 5 tuần 43), gửi người review |
| 45 | 4, 5 | Gõ lại phần PSI trong `drift.py`; bài 2, 6 | PSI tính tay khớp code; kế hoạch phát hiện concept drift | 11 | phỏng vấn thử 2 |
| 46 | 6, 7, 8 | Gõ lại phần lõi `tracing.py`; bài 3, 7 | Câu trả lời về trace; thiết kế mẫu 200 lượt có trọng số | 11 | ★★★ tự chọn: bài 7 hoặc 8 (chọn và bắt đầu) |
| 47 | 9, 10, 11 | Bài 1, 4; ★★★ tự chọn: bài 8 hoặc 9 | Canary có test; CI xanh hoặc một postmortem | 13 (**nặng**) | sửa design doc 1 theo góp ý |
| 48 | 12 đến 15 | Ôn; **cổng** (một ngày) | Mọi ô cổng được đánh dấu | 11 | làm tiếp bài thử thách chương 10 |

### Chương 09: Đồ án (tuần 49–54)

[Chương 09](09-do-an.md). Cột "Làm" và "Sản phẩm" theo đúng lịch 6 tuần ở mục 3 của chương đó.

| Tuần | Đọc (mục) | Làm | Sản phẩm cuối tuần | Giờ (ước) | Chương 10 |
|---|---|---|---|---|---|
| 49 | 1, 2, 3, 5 | Chốt bài toán, xem dữ liệu, viết câu hỏi hoặc nhãn đầu tiên; bài 1, 2, 3, 4; ★★★ tự chọn: bài 5 (chính là đồ án) | Design doc theo [mau/design-doc.md](mau/design-doc.md), sổ giấy phép, 20 mẫu dev | 13 (**nặng**) | bài 4: design doc 2 (chính là design doc đồ án), gửi người review |
| 50 | Đọc lại mục 3 | Bộ eval | Tập dev và test đã khóa. Đề (a): dev đủ 40 câu; 100 câu hỏi test khóa bằng một commit; 50 câu có đáp án (mục 3.1) | 11 | nghỉ |
| 51 | 8, 9 | Baseline chạy trên dev. Đề (a): làm nốt 50 đáp án test trước lần chạy đầu tiên của hệ thống | Một lệnh in bảng điểm baseline trên dev; tập test đủ đáp án | 10 | nghỉ |
| 52 | Đọc lại mục 5 | Hệ thống bản đầu, phân tích lỗi trên dev, sửa nhóm lỗi lớn nhất | Bảng so với baseline trên dev; bảng phân tích mọi lỗi trên dev, nhiều nhất 30 | 11 | mục 11 |
| 53 | 4 | Dịch vụ, trace, chi phí, ca bảo mật, cổng phát hành (dùng lại code chương 06–08 của bạn, không viết từ đầu) | Người khác chạy theo README được; bản hỏng bị cổng chặn | 13 (**nặng**) | phỏng vấn thử 3 |
| 54 | 6, 7, 10, 11 | Chạy test một lần cho cả baseline lẫn hệ thống, viết báo cáo, demo, chấm; **cổng** | [eval report](mau/eval-report.md), [model card](mau/model-card.md), demo, bảng điểm | 12 | mục 15; mục 14 (cổng chương 10) |

Đồ án có nhiều việc khó đoán giờ, nhất là gắn đáp án. Chừa 1–2 tuần dự phòng ở đây. Trễ thì cắt phạm vi, đừng cắt eval. [Điểm dừng 4](#4-bốn-điểm-dừng-lớn) đặt sau tuần 54.

## 4. Bốn điểm dừng lớn

Dành một buổi. Viết câu trả lời ra giấy, không trả lời trong đầu. Làm luôn checklist ở mục 13 của chương 10 nếu đã tới hạn quý.

| Điểm dừng | Tự hỏi | Đi tiếp khi | Quay lại ôn khi |
|---|---|---|---|
| 1, sau tuần 17 | Đưa một bộ dữ liệu lạ, bạn chia nó thế nào và vì sao? Kể được một chỗ rò rỉ mình từng mắc không? Suy ra lại gradient logistic được không? | Cổng 01–03 đủ ô và ba câu trả lời không cần mở tài liệu | Còn ô cổng trống, hoặc chỉ nhớ tên mà không giải thích được |
| 2, sau tuần 31 | Viết lại attention từ trí nhớ được không? Loss ra `NaN` thì kiểm gì trước? Khi nào **không** nên fine-tune? | Code viết lại qua test | Chỉ chạy được code chép. Ôn chương 04, 05 trong 1–2 tuần |
| 3, sau tuần 43 | Chênh lệch bạn đo được có vượt nhiễu không? Người dùng không có quyền thì thấy gì? Chi phí một tháng là bao nhiêu? | Trả lời bằng số đo từ bài của bạn | Trả lời bằng cảm giác. Làm lại eval ở chương 07 |
| 4, sau tuần 54 | Đồ án đạt bao nhiêu trên 100, ai chấm? Chỗ yếu nhất là gì? Ba tháng tới luyện hai trục nào của ma trận ở chương 10? | Đạt từ 80 và cổng chương 10 đủ ô | Dưới 80: sửa đúng mục rubric yếu nhất, dùng tập test mới nếu đã nhìn test cũ |

Trượt cùng một cổng hai lần thì đừng học lại nguyên chương. Tìm ô bị trượt, đọc lại mục đó, làm lại bài của nó, rồi thi lại sau một tuần.

---
[← Mục lục](README.md) · [00 Kiểm tra đầu vào →](00-kiem-tra-dau-vao.md)
