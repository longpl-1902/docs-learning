# 02 – Toán cho AI

**Thời lượng:** 5 tuần · **Code:** [`code/ch02`](code/ch02)

Bạn cần toán ở mức **đọc được công thức, suy ra được gradient và biết khi nào một con số không đáng tin**. Không cần học hết giáo trình toán đại học trước khi đi tiếp.

**Sau chương này bạn có thể:**
- nhìn phép nhân ma trận như một phép biến đổi, không chỉ là cách tính;
- tự suy ra gradient của hồi quy logistic và softmax, rồi kiểm tra bằng số;
- giải thích cross-entropy đến từ đâu;
- đặt khoảng tin cậy cho kết quả đánh giá.

**Ký hiệu:** chữ thường `x` là vector cột, chữ hoa `X` là ma trận, `n` là số mẫu, `d` là số đặc trưng.

## 1. Đại số tuyến tính

### 1.1 Tích vô hướng đo sự tương đồng

```math
a^\top b = \sum_i a_i b_i = \|a\|\,\|b\|\cos\theta
```

Dương khi cùng hướng, bằng 0 khi vuông góc, âm khi ngược hướng. **Cosine similarity** là tích vô hướng sau khi chuẩn hóa độ dài. Tìm kiếm ngữ nghĩa (chương 07) và attention (chương 05) đều dựa trên phép tính này.

### 1.2 Ba cách nhìn phép nhân ma trận

Với `A` shape `(m, n)` và vector `x` shape `(n,)`:

1. **Theo hàng:** mỗi phần tử của `Ax` là tích vô hướng của một hàng với `x`. Một lớp tuyến tính chấm điểm `x` theo `m` "mẫu" khác nhau.
2. **Theo cột:** `Ax` là tổ hợp các cột của `A` với hệ số lấy từ `x`.
3. **Theo hàm:** `A` biến không gian `n` chiều thành `m` chiều. Nhân hai ma trận là hợp hai hàm.

Cách nhìn thứ ba giải thích vì sao mạng nơ-ron cần hàm kích hoạt phi tuyến: `W₂(W₁x) = (W₂W₁)x` vẫn chỉ là một phép tuyến tính, dù xếp bao nhiêu lớp.

### 1.3 Hạng (rank)

Hạng là số chiều thật sự của không gian đầu ra. Ma trận `(1000, 1000)` có hạng 8 viết được thành tích của `(1000, 8)` và `(8, 1000)`, tức 16.000 số thay vì 1.000.000. LoRA ở chương 05 khai thác đúng ý này.

### 1.4 SVD và PCA

Mọi ma trận đều phân tích được thành:

```math
X = U\,\Sigma\,V^\top
```

Trong đó `U`, `V` có các cột trực chuẩn, còn `Σ` là ma trận đường chéo gồm các giá trị kỳ dị xếp giảm dần. Giữ `k` giá trị lớn nhất cho xấp xỉ hạng `k` tốt nhất theo sai số bình phương (định lý Eckart–Young).

**PCA** là SVD của dữ liệu đã trừ trung bình. Các hàng của `Vᵀ` là hướng dữ liệu biến thiên nhiều nhất, phương sai theo mỗi hướng là:

```math
\lambda_i = \frac{\sigma_i^2}{n - 1}
```

Chạy `python code/ch02/pca.py` trên ảnh chữ số 8×8 (64 chiều):

```text
SVD khớp trị riêng: True
k= 2  phương sai giữ lại=28.5%  lỗi tái tạo=858.9
k=10  phương sai giữ lại=73.8%  lỗi tái tạo=314.5
k=20  phương sai giữ lại=89.4%  lỗi tái tạo=127.0
k=40  phương sai giữ lại=98.8%  lỗi tái tạo=14.2
```

Quên trừ trung bình là lỗi hay gặp nhất: khi đó hướng đầu tiên chỉ vào tâm dữ liệu, không phải hướng biến thiên.

## 2. Đạo hàm và gradient

### 2.1 Gradient là hướng tăng nhanh nhất

Xấp xỉ bậc nhất quanh `w`:

```math
L(w + \delta) \approx L(w) + \nabla L(w)^\top \delta
```

Với độ dài `δ` cố định, tích vô hướng nhỏ nhất khi `δ` ngược hướng gradient. Đó là toàn bộ lý do của **gradient descent**:

```math
w \leftarrow w - \eta \, \nabla L(w)
```

`η` (learning rate) phải đủ nhỏ để xấp xỉ còn đúng. Xét `L(w) = ½aw²`: mỗi bước cho `w ← (1 - ηa)w`, chỉ hội tụ khi `0 < η < 2/a`. Độ cong `a` càng lớn, learning rate cho phép càng nhỏ. Khi các hướng có độ cong chênh lệch nhiều, một learning rate chung sẽ dao động ở hướng này và bò chậm ở hướng kia. Vì vậy cần chuẩn hóa đặc trưng, và vì vậy có các optimizer như Adam.

### 2.2 Chain rule

Nếu `L = f(g(w))` thì:

```math
\frac{dL}{dw} = \frac{dL}{dg}\cdot\frac{dg}{dw}
```

Khi một biến ảnh hưởng qua nhiều đường, **cộng** đóng góp của các đường. Backpropagation chỉ là chain rule tính từ cuối về đầu, lưu kết quả trung gian để không tính lại.

**Mẹo kiểm tra:** gradient của một số theo `W` luôn có cùng shape với `W`. Nhiều công thức chỉ có một cách ghép cho khớp shape.

### 2.3 Suy ra gradient của hồi quy logistic

Model: `z = wᵀx`, `p = s(z) = 1/(1+e^{-z})`. Mất mát trên một mẫu với `y ∈ {0,1}`:

```math
\ell = -\,y\log p - (1-y)\log(1-p)
```

**Bước 1.** Đạo hàm theo `p`:

```math
\frac{\partial \ell}{\partial p} = -\frac{y}{p} + \frac{1-y}{1-p} = \frac{p - y}{p(1-p)}
```

**Bước 2.** Đạo hàm của sigmoid: `dp/dz = p(1-p)`.

**Bước 3.** Nhân lại, phần `p(1-p)` triệt tiêu:

```math
\frac{\partial \ell}{\partial z} = p - y, \qquad \nabla_w \ell = (p - y)\,x
```

Trên cả tập dữ liệu:

```math
\nabla_w L = \frac{1}{n} X^\top (p - y)
```

Gradient bằng **sai số dự đoán nhân đầu vào**. `p` càng sát `y` thì cập nhật càng nhỏ, sai càng nhiều cập nhật càng mạnh. Nếu dùng sai số bình phương thay cho cross-entropy, phần `p(1-p)` không triệt tiêu: model sai nặng mà `p ≈ 0` hoặc `1` thì gradient gần 0, và không học được.

### 2.4 Softmax cho nhiều lớp

```math
p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}, \qquad \ell = -\log p_y, \qquad \frac{\partial \ell}{\partial z_k} = p_k - \mathbb{1}[k = y]
```

Hãy tự chứng minh công thức cuối, xét riêng trường hợp `k = y` và `k ≠ y`. Đây cũng là gradient ở lớp cuối của mọi LLM.

### 2.5 Kiểm tra gradient bằng số

```math
\frac{\partial L}{\partial w_i} \approx \frac{L(w + \epsilon e_i) - L(w - \epsilon e_i)}{2\epsilon}
```

Dùng sai phân trung tâm vì sai số là `O(ε²)`, tốt hơn sai phân một phía. Kết quả của `python code/ch02/gradcheck.py`:

```text
logistic: sai số tương đối = 2.4e-11
softmax : sai số tương đối = 5.2e-11
sai dấu : sai số tương đối = 1.0e+00
```

Với `float64`, sai số tương đối dưới `1e-7` là tốt, trên `1e-3` gần như chắc chắn có lỗi. Sai dấu cho đúng 1.0, dễ nhận ra.

## 3. Xác suất

### 3.1 Những khái niệm phải chắc

- **Kỳ vọng** tuyến tính: `E[aX + bY] = aE[X] + bE[Y]`, kể cả khi X, Y phụ thuộc nhau.
- **Phương sai** của tổng chỉ bằng tổng phương sai khi các biến không tương quan.
- Trung bình của `n` mẫu độc lập có độ lệch chuẩn `σ/√n`. Muốn sai số giảm một nửa cần **gấp bốn** dữ liệu.

### 3.2 Bayes

```math
P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}
```

Ví dụ: xét nghiệm có độ nhạy 99%, dương tính giả 5%, bệnh gặp ở 1% dân số. Xét 10.000 người: 100 người bệnh cho 99 ca dương thật, 9.900 người khỏe cho 495 ca dương giả. Xác suất bệnh khi dương tính là `99/594 ≈ 16,7%`.

Bài học cho AI: một bộ phát hiện "chính xác 95%" đặt vào nơi sự kiện rất hiếm sẽ sinh ra phần lớn là báo động giả.

### 3.3 Hàm mất mát đến từ đâu

**Hợp lý cực đại (MLE):** chọn tham số khiến dữ liệu quan sát được có xác suất lớn nhất. Lấy log để biến tích thành tổng, đổi dấu để thành bài toán cực tiểu:

```math
\hat\theta = \arg\min_\theta \; -\sum_{i=1}^{n} \log p_\theta(y_i \mid x_i)
```

- Giả định nhiễu Gauss với phương sai cố định → ra **sai số bình phương**.
- Giả định Bernoulli → ra **binary cross-entropy**.
- Giả định categorical → ra **cross-entropy** của softmax.

Hàm mất mát là một giả định về dữ liệu. Biết điều này, bạn sẽ biết khi nào cần đổi: dữ liệu có nhiều ngoại lai thì nhiễu Gauss là giả định tồi, nên dùng sai số tuyệt đối hoặc Huber.

### 3.4 Entropy và KL

```math
H(p) = -\sum_x p(x)\log p(x), \qquad
D_{KL}(p\,\|\,q) = \sum_x p(x)\log\frac{p(x)}{q(x)} \ge 0
```

Cross-entropy bằng `H(p) + KL(p‖q)`. Vì `H(p)` không phụ thuộc model, cực tiểu cross-entropy là kéo phân phối của model về phía dữ liệu. KL không đối xứng, nên `KL(p‖q)` và `KL(q‖p)` cho hành vi khác nhau.

**Perplexity** của mô hình ngôn ngữ là `exp(cross-entropy)`. Perplexity 20 nghĩa là model phân vân ngang với việc chọn đều giữa 20 token.

## 4. Thống kê để không tự lừa mình

### 4.1 Khoảng tin cậy

Với 50 câu kiểm tra, accuracy 80% có nghĩa gì? Kết quả của `python code/ch02/bootstrap.py`:

```text
n=  50  accuracy=80%  95% CI=[67.0%, 88.8%]
n= 200  accuracy=80%  95% CI=[73.9%, 85.0%]
n=1000  accuracy=80%  95% CI=[77.4%, 82.4%]
A=81.0%  B=84.0%
CI riêng A : [77.0%, 84.8%]
CI riêng B : [80.2%, 87.5%]
CI hiệu B-A: [+1.0%, +5.0%]
```

Ba điều cần rút ra:

1. **Với 50 mẫu, khoảng tin cậy rộng hơn 20 điểm phần trăm.** Tranh luận về việc 80% hay 82% tốt hơn là vô nghĩa ở cỡ mẫu này.
2. **Hai khoảng riêng chồng lấn không có nghĩa là hai model như nhau.** Khi chấm trên cùng bộ câu hỏi, hãy tính khoảng tin cậy của **hiệu theo từng câu**. Độ khó của câu hỏi bị triệt tiêu, nên phép so nhạy hơn nhiều.
3. Dùng **khoảng Wilson** cho tỷ lệ. Công thức `p ± 1.96·√(p(1-p)/n)` cho khoảng rộng 0 khi đúng 20/20, tức là khẳng định chắc chắn 100%. Điều đó sai. Bootstrap (mục 4.2) cũng cho khoảng rộng 0 trong trường hợp này, vì mọi mẫu lấy lại đều đúng hết.

### 4.2 Bootstrap

Lấy mẫu có hoàn lại từ chính dữ liệu của bạn, tính lại metric, lặp hàng nghìn lần rồi lấy phân vị 2,5% và 97,5%. Cách này dùng được cho metric không có công thức khoảng tin cậy đơn giản, như F1 hay nDCG. Điều kiện: các mẫu phải độc lập. Nếu nhiều câu hỏi cùng lấy từ một tài liệu thì phải lấy mẫu theo tài liệu.

### 4.3 So sánh nhiều lần

Thử 20 cấu hình không có tác dụng gì ở mức ý nghĩa 5%. Nếu các phép thử độc lập, xác suất ít nhất một cái "có ý nghĩa" là `1 - 0,95²⁰ ≈ 64%`. Cách phòng: giữ một tập test chỉ dùng **một lần** ở cuối, và báo cáo cả số cấu hình đã thử.

## 5. Lỗi thường gặp

| Lỗi | Cách phát hiện |
|---|---|
| Quên chia cho `n` trong gradient | Tỷ số hai gradient đúng bằng `n`, còn sai số tương đối gần 1 |
| Tính `log(p)` với `p = 0` | Dùng dạng ổn định: `logaddexp`, trừ max trước khi `exp` |
| PCA quên trừ trung bình | So với trị riêng của ma trận hiệp phương sai |
| Nhầm xác suất của A khi biết B với xác suất của B khi biết A | Đổi sang đếm trên 10.000 người |
| Kết luận từ một lần chạy | Chạy nhiều seed, báo cáo trung bình và độ lệch chuẩn |

## 6. Bài tập

**★ Cơ bản**
1. Chứng minh `s'(z) = s(z)(1 - s(z))` và `1 - s(z) = s(-z)`.
2. Tính bằng tay gradient của `L = ‖Xw - y‖²/n` theo `w`. Kiểm tra bằng `numerical_grad`.
3. Với `L(w) = 5w²`, learning rate lớn nhất còn hội tụ là bao nhiêu? Viết code kiểm chứng.

**★★ Vận dụng**

4. Chứng minh `∂ℓ/∂z_k = p_k - 1[k=y]` cho softmax cross-entropy.
5. Từ giả định nhiễu Laplace, suy ra hàm mất mát tương ứng.
6. Thêm regularization `λ‖w‖²` vào hồi quy logistic. Giải thích nó tương đương với tiên nghiệm Gauss trên `w` (MAP) như thế nào.
7. Mô phỏng: hai model thật sự tốt như nhau, thử 20 lần trên 20 bộ test khác nhau. Bao nhiêu lần khoảng tin cậy 95% của hiệu không chứa 0?

**★★★ Thử thách** (chọn ít nhất một bài)

8. Nén một ảnh xám bằng SVD hạng `k`. Vẽ sai số theo `k` và so dung lượng lưu trữ.
9. Cần bao nhiêu câu hỏi để phát hiện B hơn A 3 điểm phần trăm với xác suất 80%? Viết mô phỏng, giả định hai model bất đồng ở 10% số câu.

## 7. Cổng kiểm tra

Làm trong 2 giờ, trên giấy, không tài liệu. Câu cuối được dùng máy.

- [ ] Suy ra gradient của hồi quy logistic từ đầu đến dạng ma trận.
- [ ] Suy ra binary cross-entropy từ MLE.
- [ ] Giải một bài Bayes mới và giải thích bằng lời cho người không học toán.
- [ ] Giải thích vì sao learning rate quá lớn làm phân kỳ, dùng `½aw²`.
- [ ] Viết `numerical_grad` từ trí nhớ và dùng nó bắt một lỗi cài sẵn.

## 8. Tài liệu chính

- 3Blue1Brown: [*Essence of Linear Algebra*](https://www.3blue1brown.com/lessons/eola-preview) và [*Essence of Calculus*](https://www.3blue1brown.com/lessons/essence-of-calculus). Xem trước để có hình dung.
- [*Mathematics for Machine Learning*](https://mml-book.com) (Deisenroth, Faisal, Ong), PDF miễn phí. Đọc chương 2–6, làm bài tập chọn lọc.
- Tra cứu thêm: [*The Matrix Calculus You Need For Deep Learning*](https://explained.ai/matrix-calculus/) (Parr, Howard).

---
[← 01 Lập trình](01-lap-trinh.md) · [Mục lục](README.md) · [03 ML cổ điển →](03-ml-co-dien.md)
