# 04 – Deep learning

**Thời lượng:** 7 tuần · **Code:** [`code/ch04`](code/ch04)

**Sau chương này bạn có thể:**
- tự viết một bộ autograd và hiểu PyTorch làm gì khi gọi `.backward()`;
- viết vòng huấn luyện đáng tin, tái lập được;
- gỡ lỗi mạng nơ-ron theo quy trình thay vì đoán mò;
- dùng lại model đã huấn luyện sẵn cho bài toán của mình.

## 1. Từ hồi quy logistic đến mạng nơ-ron

Một lớp gồm phép tuyến tính rồi hàm phi tuyến:

```math
h = \sigma(W x + b)
```

Xếp nhiều lớp, mỗi lớp học cách biểu diễn dữ liệu mới từ lớp trước. Hồi quy logistic cần bạn tự thiết kế đặc trưng, còn mạng nơ-ron học luôn đặc trưng. Cái giá là cần nhiều dữ liệu hơn, khó giải thích hơn và dễ hỏng âm thầm hơn.

Một lớp ẩn đủ rộng có thể xấp xỉ mọi hàm liên tục trên miền đóng và bị chặn. Định lý này chỉ nói nghiệm **tồn tại**, không nói gradient descent tìm được nó hay nó tổng quát tốt.

## 2. Backpropagation

### 2.1 Ví dụ tính tay

`y = w₂ · relu(w₁ · x)` với `x = 2, w₁ = 3, w₂ = -1`:

| Lượt tiến | Lượt lùi |
|---|---|
| `a = w₁x = 6` | `dy/dy = 1` |
| `h = relu(a) = 6` | `dy/dh = w₂ = -1`, `dy/dw₂ = h = 6` |
| `y = w₂h = -6` | `dy/da = dy/dh · 1 = -1` (vì `a > 0`) |
| | `dy/dw₁ = dy/da · x = -2` |

Mỗi phép tính chỉ cần biết đạo hàm **cục bộ** của nó và gradient được truyền tới. Đó là lý do autograd viết được trong vài chục dòng.

### 2.2 Công thức cho lớp tuyến tính

Với `Z = XW`, `X` shape `(n, d)`, `W` shape `(d, k)`, và `G = ∂L/∂Z` shape `(n, k)`:

```math
\frac{\partial L}{\partial W} = X^\top G, \qquad \frac{\partial L}{\partial X} = G\,W^\top
```

Kiểm tra bằng shape: `(d, n)(n, k) = (d, k)`, khớp với `W`.

### 2.3 Tự viết autograd

Đọc [`autograd.py`](code/ch04/autograd.py), rồi đóng lại và viết lại. Ba điểm dễ sai:

1. **Cộng dồn** gradient (`+=`), vì một biến có thể được dùng nhiều lần.
2. **Thứ tự topo ngược:** chỉ xử lý một nút khi mọi nút dùng nó đã xử lý xong.
3. **Broadcasting:** nếu bias `(32,)` được nhân bản cho `n` mẫu ở lượt tiến thì ở lượt lùi phải cộng `n` gradient lại.

Test so kết quả với PyTorch trên một mạng dùng lại biến hai lần. Huấn luyện trên dữ liệu hai nửa mặt trăng:

```text
bước   0  loss=1.0754  accuracy=0.270
bước 100  loss=0.1945  accuracy=0.912
bước 200  loss=0.1044  accuracy=0.970
bước 300  loss=0.0688  accuracy=0.983
bước 400  loss=0.0547  accuracy=0.983
bước 500  loss=0.0476  accuracy=0.983
```

### 2.4 Bộ nhớ

Lượt lùi cần giá trị trung gian của lượt tiến, nên huấn luyện tốn bộ nhớ hơn suy luận nhiều. Khi thiếu bộ nhớ: giảm batch và **tích lũy gradient**, dùng mixed precision, hoặc *gradient checkpointing* (tính lại giá trị trung gian thay vì lưu). Khi suy luận, luôn dùng `torch.no_grad()` hoặc `torch.inference_mode()`.

## 3. Giữ tín hiệu sống qua nhiều lớp

### 3.1 Khởi tạo

Xét `z = Σ wᵢxᵢ` gồm `n` số hạng. Các `wᵢ` độc lập với nhau và với `x`, trung bình 0. Khi đó:

```math
\operatorname{Var}(z) = n \operatorname{Var}(w)\,\mathbb{E}[x^2]
```

Công thức dùng `E[x²]`, không phải `Var(x)`, vì đầu vào của một lớp thường là đầu ra ReLU của lớp trước, có trung bình khác 0. Ta muốn `E[x²]` giữ nguyên từ lớp này sang lớp kia:

- Nếu không có hàm phi tuyến, `E[z²] = Var(z)`, nên cần `Var(w) = 1/n`.
- Với ReLU, `z` phân phối đối xứng quanh 0 thì `E[relu(z)²] = ½ Var(z)`: một nửa bị bỏ đi. Phải bù gấp đôi: `Var(w) = 2/n` (khởi tạo He).

Kết quả của [`init_demo.py`](code/ch04/init_demo.py), độ lệch chuẩn của tín hiệu sau ReLU qua 30 lớp:

```text
quá nhỏ (0.01)           lớp 1=9.33e-02  lớp 10=2.88e-10  lớp 30=2.53e-29
quá lớn (1/sqrt(n)*3)    lớp 1=1.75e+00  lớp 10=1.55e+03  lớp 30=3.91e+09
He: sqrt(2/n)            lớp 1=8.24e-01  lớp 10=8.38e-01  lớp 30=6.23e-01
quá nhỏ + LayerNorm      lớp 1=9.99e-01  lớp 10=9.99e-01  lớp 30=9.99e-01
```

He giữ `E[x²]` quanh 1, không giữ độ lệch chuẩn bằng 1. Đầu ra ReLU có trung bình khác 0, nên độ lệch chuẩn là `sqrt(1 - 1/π) ≈ 0,83`, khớp với khoảng 0,82 ở lớp 1. Các lớp sau dao động vì mạng chỉ rộng 256.

Sai lệch nhân lên theo **số mũ của số lớp**. Khởi tạo nhỏ thì tín hiệu tắt và gradient cũng tắt theo. Khởi tạo lớn thì tín hiệu bùng nổ, đủ sâu là tràn số.

### 3.2 Chuẩn hóa và kết nối tắt

- **BatchNorm** chuẩn hóa theo batch, phổ biến trong CNN. Hành xử khác nhau giữa train và eval, nên quên `model.eval()` là lỗi kinh điển.
- **LayerNorm** chuẩn hóa theo từng mẫu, không phụ thuộc batch, dùng trong Transformer.
- **Kết nối tắt** `x + f(x)`: đạo hàm là `1 + f'(x)`, nên gradient luôn có một đường đi thẳng. Nhờ đó mới huấn luyện được mạng hàng trăm lớp.

### 3.3 Hàm kích hoạt

ReLU là mặc định cho mạng thường, GELU hoặc SwiGLU cho Transformer. Tránh sigmoid và tanh ở lớp ẩn của mạng sâu: đạo hàm lớn nhất của sigmoid là 0,25, nhân qua 10 lớp còn chưa tới `10⁻⁶`.

## 4. Tối ưu

### 4.1 SGD, momentum, Adam

**SGD** dùng gradient của một batch nhỏ làm ước lượng nhiễu cho gradient thật. **Momentum** lấy trung bình trượt để giảm dao động. **Adam** thêm việc chia theo độ lớn gradient của từng tham số:

```math
m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2
```

```math
\hat m_t = \frac{m_t}{1-\beta_1^t}, \quad \hat v_t = \frac{v_t}{1-\beta_2^t}, \qquad
w_t = w_{t-1} - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
```

Hai mẫu số `1 - βᵗ` bù cho việc `m` và `v` bắt đầu từ 0.

**AdamW** áp dụng weight decay trực tiếp lên trọng số thay vì cộng vào gradient, nhờ vậy mức phạt không bị chia theo `√v`. Đây là lựa chọn mặc định hợp lý.

### 4.2 Learning rate

Đây là siêu tham số quan trọng nhất.
- **Tìm khoảng:** tăng learning rate theo cấp số nhân trong vài trăm bước, chọn giá trị thấp hơn điểm loss bắt đầu tăng khoảng 3–10 lần.
- **Warmup** vài trăm đến vài nghìn bước, rồi giảm theo **cosine**.
- Tăng batch thì thường phải tăng learning rate. Khi đổi một cái, thử lại cái kia.

## 5. Vòng huấn luyện chuẩn

Xem [`train_digits.py`](code/ch04/train_digits.py). Thứ tự bốn dòng cốt lõi:

```python
opt.zero_grad(set_to_none=True)   # 1. xóa gradient cũ, vì PyTorch cộng dồn
loss = F.cross_entropy(model(x), y)   # 2. nhận logits, KHÔNG softmax trước
loss.backward()                   # 3. tính gradient
opt.step()                        # 4. cập nhật
```

Kết quả chạy:

```text
loss lúc đầu nên gần ln(10)=2.303: 2.305
nhớ một lô 32 mẫu, accuracy: 1.0
epoch  0  val_loss=2.0905  val_acc=0.721
epoch  5  val_loss=0.2373  val_acc=0.944
epoch 10  val_loss=0.1104  val_acc=0.978
epoch 15  val_loss=0.0698  val_acc=0.978
epoch 20  val_loss=0.0703  val_acc=0.981
epoch 25  val_loss=0.0558  val_acc=0.986
epoch 30  val_loss=0.0477  val_acc=0.983
test accuracy qua 3 seed: 0.983 ± 0.006
```

Hãy để ý những gì script này làm trước khi báo cáo con số cuối: kiểm tra loss ban đầu, thử nhớ một batch, chọn model theo validation, chỉ chấm test một lần cho mỗi seed, và báo cáo qua nhiều seed.

Đọc con số `± 0.006` cho đúng: `load(cfg.seed)` đổi luôn cách chia train/validation/test theo seed. Vì vậy độ lệch này gồm cả dao động do khởi tạo và thứ tự batch, lẫn dao động do chia dữ liệu. Muốn tách riêng phần của model thì cố định seed chia dữ liệu và chỉ đổi seed huấn luyện. Ba seed cũng chỉ cho một ước lượng rất thô.

## 6. Quy trình gỡ lỗi

Mạng nơ-ron hiếm khi báo lỗi. Nó chỉ học kém. Đi theo thứ tự này, không nhảy bước:

1. **Nhìn dữ liệu ngay trước khi vào model.** Giải mã ngược lại thành ảnh hoặc văn bản, in kèm nhãn.
2. **Loss ban đầu đúng chưa?** Phân loại `K` lớp cân bằng phải gần `ln K`. Với 10 lớp là 2,303.
3. **Nhớ được một batch không?** Tắt regularization, 32 mẫu phải đạt 100%. Không được thì lỗi nằm ở code, đừng chỉnh siêu tham số.
4. **Baseline đầu vào rỗng.** Thay đầu vào bằng số 0. Nếu kết quả không đổi, model đang bỏ qua dữ liệu.
5. **Khớp quá tập train**, rồi mới thêm regularization.
6. **Chỉ đổi một thứ mỗi lần**, ghi lại vào nhật ký.

| Triệu chứng | Nghi ngờ đầu tiên |
|---|---|
| Loss đứng yên ở `ln K` | Learning rate quá nhỏ, nhãn bị xáo lệch với đầu vào, quên `opt.step()` |
| Loss thành NaN | Learning rate quá lớn, `log(0)`, dữ liệu có NaN, tràn số float16 |
| Loss dao động mạnh | Learning rate lớn, batch nhỏ, dữ liệu chưa xáo |
| Train tốt, eval tệ bất thường | Quên `model.eval()`, tiền xử lý hai nơi khác nhau |
| Loss giảm rồi tăng vọt | Thiếu warmup hoặc gradient clipping |
| Accuracy cao nhưng vô dụng | Mất cân bằng lớp, rò rỉ dữ liệu |

## 7. CNN và thị giác máy tính

Tích chập dùng **chung** một bộ lọc nhỏ trên toàn ảnh. Hai giả định: đặc trưng mang tính cục bộ, và có ích ở mọi vị trí. Nhờ vậy số tham số giảm mạnh.

Kích thước đầu ra với đầu vào `n`, bộ lọc `k`, đệm `p`, bước `s`:

```math
\left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1
```

Số tham số của `Conv2d(16, 32, 3)` là `32 × (16 × 3 × 3 + 1) = 4640`, không phụ thuộc kích thước ảnh.

**Các bài toán:** phân loại (cả ảnh), phát hiện (khung và nhãn, đo bằng mAP), phân đoạn (từng điểm ảnh, đo bằng IoU). Nhận diện ký hiệu trên bản vẽ là bài phát hiện vật thể nhỏ trên ảnh rất lớn: cần cắt ảnh thành ô chồng lấn, suy luận từng ô rồi gộp kết quả, loại khung trùng.

### Học chuyển giao

Hiếm khi nên huấn luyện từ đầu. Thứ tự thử:
1. Đóng băng model có sẵn, chỉ huấn luyện lớp cuối.
2. Mở khóa vài khối cuối với learning rate nhỏ hơn khoảng 10 lần.
3. Mở toàn bộ khi có đủ dữ liệu.

**Tăng cường dữ liệu** phải giữ nguyên ý nghĩa của nhãn. Lật ngang ảnh mèo thì được, lật chữ số hoặc ký hiệu cửa mở trái thì không.

## 8. Theo dõi thí nghiệm

Mỗi lần chạy lưu: commit, cấu hình, seed, phiên bản dữ liệu, metric theo thời gian, thời gian chạy. Dùng MLflow, Weights & Biases, hoặc bắt đầu với một file CSV. Quy tắc: **không tái lập được thì coi như chưa có kết quả**.

GPU không bảo đảm kết quả giống nhau từng bit. Hãy bật `torch.use_deterministic_algorithms(True)` khi gỡ lỗi, và báo cáo nhiều seed khi so sánh.

## 9. Bài tập

**★ Cơ bản**
1. Thêm phép `tanh`, `exp` và `mean` vào `autograd.py`, có test so với PyTorch.
2. Tính số tham số của `SmallCNN` bằng tay, rồi kiểm tra bằng code.
3. Xóa dòng `zero_grad()`. Dự đoán điều gì xảy ra, rồi chạy thử.

**★★ Vận dụng**

4. Viết Adam từ đầu bằng NumPy, so từng bước với `torch.optim.Adam`.
5. Viết BatchNorm cả hai chế độ train và eval.
6. Thêm kết nối tắt vào mạng 30 lớp. So chuẩn gradient ở lớp đầu với mạng không có.
7. Cài lần lượt 5 lỗi vào `train_digits.py`, nhờ một người bạn tìm bằng quy trình ở mục 6. Đổi vai.

**★★★ Thử thách** (chọn ít nhất một bài)

8. Fine-tune một model ảnh có sẵn trên bộ dữ liệu bạn tự gán nhãn (ít nhất 300 ảnh). Báo cáo kết quả theo số lượng ảnh train: 50, 100, 200.
9. Tái lập một con số trong một paper cũ dùng CIFAR-10. Viết báo cáo về phần chênh lệch.

## 10. Cổng kiểm tra

Một ngày. Được dùng tài liệu chính thức của NumPy và PyTorch. Không dùng trợ lý AI, không mở code của chương và lời giải.

- [ ] Viết lại bộ autograd từ trí nhớ, qua được test so với PyTorch.
- [ ] Nhận một script huấn luyện có 3 lỗi ẩn, tìm ra cả ba trong 90 phút và giải thích cách tìm.
- [ ] Cải thiện một model có sẵn, chứng minh cải thiện vượt quá dao động giữa các seed.
- [ ] Giải thích trên bảng: backprop qua lớp tuyến tính, khởi tạo He, vì sao Adam cần bù bias.

## 11. Tài liệu chính

- [*Neural Networks: Zero to Hero*](https://karpathy.ai/zero-to-hero.html) (Andrej Karpathy). Gõ theo từng video.
- [*Dive into Deep Learning*](https://d2l.ai/), sách mở có code PyTorch, miễn phí. Bản 2 đang được viết nên mục lục còn thay đổi: tìm các chương về MLP, CNN và tối ưu theo tên, đừng theo số chương.
- [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) (Karpathy). Đọc lại mỗi khi bắt đầu dự án mới.

---
[← 03 ML cổ điển](03-ml-co-dien.md) · [Mục lục](README.md) · [05 Transformer và LLM →](05-transformer-llm.md)
