# 00 – Kiểm tra đầu vào

Bài này cho biết bạn nên bắt đầu từ chương nào. Làm trong khoảng 2 giờ, không tra tài liệu, không dùng AI. Mỗi câu 1 điểm, chỉ tính điểm khi làm trọn vẹn.

## Phần A – Lập trình (5 điểm)

1. Viết hàm nhận một danh sách từ, trả về 3 từ xuất hiện nhiều nhất. Từ nào bằng số lần thì xếp theo bảng chữ cái.
2. Đoạn sau in ra gì, vì sao?
   ```python
   def add(x, items=[]):
       items.append(x)
       return items
   print(add(1)); print(add(2))
   ```
3. Cho mảng NumPy `X` có shape `(100, 5)`. Viết một dòng chuẩn hóa mỗi cột về trung bình 0, độ lệch chuẩn 1, không dùng vòng lặp.
4. Viết câu SQL lấy khách hàng có tổng tiền đơn hàng trên 1000, từ bảng `orders(customer_id, amount)`.
5. Bạn vừa commit nhầm một file chứa mật khẩu và **đã push**. Các bước xử lý là gì?

**Đạt 4/5 trở lên:** bỏ qua chương 01, chỉ làm cổng cuối chương.

## Phần B – Toán (5 điểm)

1. Tính tích của ma trận `[[1,2],[3,4]]` với vector `[1,-1]`.
2. Tính đạo hàm theo `w` của `(wx + b - y)²`.
3. Một xét nghiệm có độ nhạy 99%, tỷ lệ dương tính giả 5%. Bệnh gặp ở 1% dân số. Người có kết quả dương tính thì xác suất thật sự mắc bệnh là bao nhiêu?
4. Vì sao cập nhật tham số theo hướng **ngược** gradient thì hàm mất mát giảm?
5. Cho sigmoid `s(z) = 1/(1+e^(-z))`. Chứng minh `s'(z) = s(z)(1 - s(z))`.

**Đạt 4/5 trở lên:** bỏ qua chương 02, chỉ làm cổng cuối chương.

## Phần C – Machine learning (5 điểm)

1. Model đạt 99% accuracy trên dữ liệu có 1% mẫu dương. Vì sao con số này có thể vô nghĩa? Bạn dùng metric nào thay thế?
2. Bạn chuẩn hóa toàn bộ dữ liệu rồi mới chia train/test. Sai ở đâu?
3. Sai số train thấp, sai số validation cao. Nêu ba cách xử lý.
4. Dữ liệu có nhiều dòng từ cùng một khách hàng. Chia train/test ngẫu nhiên theo dòng gây ra chuyện gì?
5. Precision và recall khác nhau thế nào? Cho một tình huống cần ưu tiên recall.

**Đạt 4/5 trở lên:** bỏ qua phần đọc của chương 03, làm bài tập từ mức ★★ và cổng.

## Phần D – Deep learning (4 điểm)

1. Tự tay tính gradient của mạng `y = w2 · relu(w1 · x)` theo `w1` và `w2` với `x=2, w1=3, w2=-1`.
2. Vì sao phải gọi `optimizer.zero_grad()` trong PyTorch?
3. Trong self-attention, vì sao phải chia cho căn bậc hai của `d_k`?
4. Loss ra `NaN` sau 50 bước. Bạn kiểm tra những gì, theo thứ tự nào?

**Đạt 3/4 trở lên** và A, B, C đều đạt: bỏ qua chương 04.

## Quyết định

| Kết quả | Bắt đầu từ |
|---|---|
| A chưa đạt | Chương 01 |
| A đạt, B chưa đạt | Chương 02 |
| A và B đạt, C chưa đạt | Chương 03 |
| A, B, C đạt, D chưa đạt | Bài tập từ mức ★★ và cổng chương 03, rồi chương 04 |
| Đạt cả bốn phần | Bài tập từ mức ★★ và cổng chương 03, rồi chương 05 |

Dù bắt đầu ở đâu, bạn vẫn phải qua **cổng** của các chương đã bỏ qua. Bài kiểm tra này chỉ lấy mẫu, còn cổng mới kiểm tra đủ.

<details>
<summary><b>Đáp án</b> (chỉ mở khi đã làm xong)</summary>

**A1.** `sorted(Counter(words).items(), key=lambda kv: (-kv[1], kv[0]))[:3]`

**A2.** In `[1]` rồi `[1, 2]`. Giá trị mặc định được tạo một lần khi định nghĩa hàm, nên các lần gọi dùng chung một list. Cách đúng: `items=None` rồi tạo list bên trong.

**A3.** `(X - X.mean(axis=0)) / X.std(axis=0)`

**A4.** `SELECT customer_id, SUM(amount) AS total FROM orders GROUP BY customer_id HAVING SUM(amount) > 1000;`

**A5.** Thu hồi và đổi mật khẩu **trước tiên**, vì nó đã lộ. Sau đó mới xóa khỏi lịch sử (ví dụ `git filter-repo`), báo cho nhóm, và thêm file vào `.gitignore`. Chỉ xóa bằng một commit mới là không đủ.

**B1.** `[-1, -1]`

**B2.** `2x(wx + b - y)`

**B3.** `0.99·0.01 / (0.99·0.01 + 0.05·0.99) = 1/6 ≈ 16.7%`

**B4.** Khai triển Taylor bậc nhất: `L(w - ηg) ≈ L(w) - η‖g‖²`. Với `η` đủ nhỏ và `g ≠ 0` thì giá trị giảm.

**B5.** `s' = e^(-z)/(1+e^(-z))² = [1/(1+e^(-z))]·[e^(-z)/(1+e^(-z))] = s(1-s)`

**C1.** Đoán toàn bộ là âm cũng được 99%. Dùng precision, recall, PR-AUC, hoặc chi phí theo nghiệp vụ.

**C2.** Trung bình và độ lệch chuẩn của tập test đã lọt vào quá trình train (data leakage). Phải `fit` trên train rồi `transform` test.

**C3.** Thêm dữ liệu, tăng regularization, giảm độ phức tạp của model, dừng sớm, bớt đặc trưng nhiễu.

**C4.** Cùng một khách hàng nằm ở cả hai tập, model nhớ khách hàng thay vì học quy luật, nên điểm test cao giả. Chia theo nhóm (`GroupKFold`).

**C5.** Precision: trong các mẫu báo dương, bao nhiêu đúng. Recall: trong các mẫu dương thật, bắt được bao nhiêu. Sàng lọc bệnh nguy hiểm ưu tiên recall.

**D1.** `relu(6)=6`, nên `dy/dw2 = 6`. `dy/dw1 = w2 · 1 · x = -2`.

**D2.** PyTorch cộng dồn gradient vào `.grad`. Không xóa thì bước sau dùng tổng gradient của các bước trước.

**D3.** Nếu các thành phần độc lập, có trung bình 0 và phương sai 1 thì tích vô hướng có phương sai `d_k`. Giá trị lớn đẩy softmax vào vùng bão hòa, gradient gần 0. Chia cho căn `d_k` đưa phương sai về 1.

**D4.** Dữ liệu đầu vào có NaN/Inf → learning rate quá lớn → `log(0)` hoặc chia cho 0 trong loss → gradient bùng nổ (in norm, thử clipping) → tràn số khi dùng mixed precision.

</details>
