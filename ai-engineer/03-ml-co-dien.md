# 03 – Machine learning cổ điển

**Thời lượng:** 8 tuần · **Code:** [`code/ch03`](code/ch03)

Đây là chương quan trọng nhất của giáo trình. Thuật toán ở đây có thể được thay thế, nhưng **cách đặt bài toán, chia dữ liệu, đo và phân tích lỗi** thì dùng nguyên cho LLM. Người yếu phần này thường xây hệ thống AI trông ấn tượng mà không biết nó có hoạt động không.

**Sau chương này bạn có thể:**
- biến một yêu cầu mơ hồ thành bài toán có metric và baseline;
- phát hiện rò rỉ dữ liệu trước khi nó thành sự cố;
- chọn metric và ngưỡng theo chi phí thật;
- giải thích model sai ở đâu và nên làm gì tiếp theo.

## 1. Đặt bài toán

Trả lời năm câu trước khi viết code:

1. **Quyết định nào** sẽ thay đổi nhờ dự đoán này? Không có quyết định thì không cần model.
2. **Tại thời điểm dự đoán**, ta biết những gì? Đặc trưng chỉ có sau đó là rò rỉ.
3. **Sai kiểu nào đắt hơn**, và đắt hơn bao nhiêu lần?
4. **Baseline** là gì? Thử luật `if-else`, đoán trung bình, hoặc cách con người đang làm.
5. **Mức nào thì đủ tốt** để dùng? Chốt con số trước khi thấy kết quả.

Nếu một luật 10 dòng đạt 90% giá trị, hãy triển khai nó trước.

## 2. Chia dữ liệu

| Tập | Dùng để | Số lần được nhìn |
|---|---|---|
| Train | Học tham số | Không giới hạn |
| Validation | Chọn model, siêu tham số, ngưỡng | Nhiều, nhưng mỗi lần đều làm nó bớt khách quan |
| Test | Ước lượng cuối cùng | Một lần |

**Cách chia phải mô phỏng cách dùng thật:**
- Dự đoán tương lai → chia theo **thời gian**, train luôn đứng trước test.
- Nhiều dòng cùng một khách hàng, bệnh nhân, tài liệu → chia theo **nhóm**.
- Lớp hiếm → chia **phân tầng** để tỷ lệ các lớp giống nhau.

### Rò rỉ dữ liệu

Rò rỉ là khi thông tin không có lúc dự đoán lọt vào lúc huấn luyện. Chạy `python code/ch03/leakage.py`:

```text
Chọn đặc trưng trước khi chia: sai=84.4%  đúng=46.8%
Chia theo dòng thay vì nhóm  : sai=99.8%  đúng=45.8%
```

**Dòng đầu:** nhãn hoàn toàn ngẫu nhiên, nên về kỳ vọng không model nào hơn được 50%. Nhưng nếu chọn 20 đặc trưng "tốt nhất" trên toàn bộ dữ liệu rồi mới cross-validation, điểm trông rất cao. Cách sửa: đặt mọi bước có `fit` vào `Pipeline`, để nó chỉ học trên phần train của từng fold.

**Dòng sau:** mỗi khách hàng có 10 dòng gần giống nhau. Chia theo dòng khiến model nhớ mặt khách hàng. Với khách hàng mới, nó không biết gì.

Hai con số ở cột "đúng" là 46.8% và 45.8% chứ không tròn 50% là do dao động của mẫu nhỏ (100 mẫu ở dòng đầu, 60 khách hàng ở dòng sau), không phải model kém hơn đoán bừa. Từng seed cho từ 37% đến 52% ở dòng đầu, và từ 34% đến 59% ở dòng sau.

**Dấu hiệu cảnh báo:** kết quả tốt bất ngờ, một đặc trưng áp đảo tất cả, điểm offline cao nhưng chạy thật thì tệ. Khi thấy kết quả quá đẹp, việc đầu tiên là đi tìm lỗi.

## 3. Model tuyến tính

### 3.1 Hồi quy tuyến tính

Cực tiểu `‖Xw - y‖²`. Cho gradient bằng 0, và giả sử `X` đủ hạng cột để `XᵀX` khả nghịch:

```math
2X^\top(Xw - y) = 0 \;\Rightarrow\; w = (X^\top X)^{-1}X^\top y
```

Trong thực tế dùng `np.linalg.lstsq`, không tính nghịch đảo trực tiếp. Khi các cột gần phụ thuộc tuyến tính, nghịch đảo khuếch đại sai số rất mạnh.

### 3.2 Regularization

```math
\text{Ridge (L2): } L + \lambda\|w\|_2^2 \qquad \text{Lasso (L1): } L + \lambda\|w\|_1
```

- **L2** kéo mọi trọng số về gần 0 và ổn định khi đặc trưng tương quan.
- **L1** đưa nhiều trọng số về đúng 0, tức là tự chọn đặc trưng. Lý do: đạo hàm của `|w|` có độ lớn không đổi, nên lực kéo không yếu đi khi `w` gần 0.
- Luôn chuẩn hóa đặc trưng trước, nếu không hình phạt phụ thuộc vào đơn vị đo.

### 3.3 Hồi quy logistic tự viết

[`logreg.py`](code/ch03/logreg.py) dùng đúng gradient đã suy ra ở chương 02:

```text
loss đầu=0.6931  cuối=0.0917
accuracy  tự viết=0.959  sklearn=0.959
lệch trọng số lớn nhất = 3.9e-07
```

Trọng số khớp với scikit-learn. Mức kiểm chứng này mạnh hơn nhiều so với "accuracy trông hợp lý", vì hai model sai khác nhau vẫn có thể có accuracy giống nhau.

## 4. Bias và variance

Sai số kỳ vọng của hồi quy tách thành ba phần:

```math
\mathbb{E}\big[(y - \hat f(x))^2\big] = \text{Bias}^2 + \text{Variance} + \sigma^2
```

| Quan sát | Chẩn đoán | Làm gì |
|---|---|---|
| Train kém, validation kém | Bias cao (chưa khớp) | Model mạnh hơn, đặc trưng tốt hơn, bớt regularization |
| Train tốt, validation kém | Variance cao (quá khớp) | Thêm dữ liệu, regularization, model đơn giản hơn, dừng sớm |
| Cả hai tốt, chạy thật kém | Phân phối khác, hoặc rò rỉ | Xem lại cách chia và dữ liệu thật |

**Learning curve** (sai số theo lượng dữ liệu) trả lời câu hỏi đắt tiền nhất: có nên đi thu thập thêm dữ liệu không? Nếu hai đường đã gặp nhau và nằm ngang, thêm dữ liệu cùng loại không giúp được.

Mạng nơ-ron rất lớn có thể khớp hoàn toàn tập train mà vẫn tổng quát tốt (*double descent*). Bảng trên vẫn là điểm khởi đầu đúng, nhưng đừng coi "nhiều tham số hơn dữ liệu" tự động là xấu.

## 5. Cây và tổ hợp cây

### 5.1 Cây quyết định

Mỗi nút chọn đặc trưng và ngưỡng làm giảm độ hỗn tạp nhiều nhất, ví dụ Gini `1 - Σ pₖ²`. Cây không cần chuẩn hóa đặc trưng và tự bắt được tương tác. Một cây sâu có variance rất cao.

### 5.2 Random forest: giảm variance

Trung bình của `B` cây có phương sai `σ²` và tương quan `ρ`:

```math
\operatorname{Var} = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2
```

Thêm cây chỉ giảm số hạng thứ hai. Muốn giảm số hạng đầu phải giảm tương quan, nên mỗi lần chia chỉ xét một tập con ngẫu nhiên các đặc trưng.

### 5.3 Gradient boosting: giảm bias

Thêm tuần tự từng cây nhỏ, mỗi cây khớp với **gradient âm** của hàm mất mát theo dự đoán hiện tại:

```math
F_{m}(x) = F_{m-1}(x) + \eta\, h_m(x), \qquad h_m \approx -\frac{\partial L}{\partial F_{m-1}}
```

Với hàm mất mát `½(y - F)²`, gradient âm chính là phần dư `y - F`. Đây là gradient descent trong không gian hàm. Kết quả của [`gbm.py`](code/ch03/gbm.py):

```text
baseline (đoán trung bình): RMSE=71.4
  1 cây: train=77.4  validation=69.9
 42 cây: train=50.6  validation=56.4
600 cây: train=26.4  validation=61.4
```

Càng nhiều cây, sai số train càng giảm, nhưng sai số validation tăng trở lại sau một điểm. Đó là lý do phải **dừng sớm** theo validation.

**Trong thực tế:** với dữ liệu bảng, LightGBM, XGBoost hoặc CatBoost là lựa chọn mặc định mạnh. Hãy vượt qua chúng trước khi nghĩ tới deep learning.

## 6. Đo đúng thứ cần đo

### 6.1 Phân loại

```math
\text{Precision} = \frac{TP}{TP+FP}, \qquad \text{Recall} = \frac{TP}{TP+FN}, \qquad F_1 = \frac{2PR}{P+R}
```

- **ROC-AUC** là xác suất một mẫu dương được chấm cao hơn một mẫu âm. Lớp dương hiếm thì ROC-AUC dễ gây ảo tưởng, nên xem thêm **PR-AUC**.
- **Hiệu chỉnh xác suất (calibration):** trong các mẫu được dự đoán 70%, có khoảng 70% dương thật không? Bắt buộc phải kiểm tra khi xác suất được dùng để tính tiền hoặc rủi ro.

### 6.2 Ngưỡng là quyết định nghiệp vụ

Nếu xác suất đã hiệu chỉnh, nên báo dương khi chi phí kỳ vọng của việc bỏ sót lớn hơn báo nhầm:

```math
p \cdot C_{FN} > (1-p)\cdot C_{FP} \;\Rightarrow\; p > \frac{C_{FP}}{C_{FP}+C_{FN}}
```

Kết quả của [`threshold.py`](code/ch03/threshold.py), với bỏ sót đắt gấp 20 lần báo nhầm:

```text
tỷ lệ dương=3.5%  accuracy nếu đoán toàn âm=96.5%
ROC-AUC=0.880  PR-AUC=0.676
mặc định      ngưỡng=0.500  precision=1.00  recall=0.43  chi phí=1980
theo chi phí  ngưỡng=0.060  precision=0.24  recall=0.73  chi phí=1344
ngưỡng lý thuyết = FP/(FP+FN) = 0.048
```

Cùng một model, chỉ đổi ngưỡng đã làm chi phí thay đổi đáng kể. Chú ý dòng đầu: đoán toàn âm cũng có accuracy rất cao.

### 6.3 Hồi quy

MAE dễ giải thích và ít bị ngoại lai chi phối. RMSE phạt nặng sai số lớn. MAPE hỏng khi giá trị thật gần 0 và thiên vị dự đoán thấp. Chọn theo việc "sai 10 đơn vị một lần" có tệ hơn "sai 1 đơn vị mười lần" hay không.

## 7. Quy trình cải thiện

1. Có baseline và metric chạy tự động.
2. Có model đơn giản chạy trọn từ đầu đến cuối.
3. **Phân tích lỗi:** đọc 50–100 mẫu sai, ghi nguyên nhân vào bảng, đếm theo nhóm.
4. Sửa nhóm lớn nhất. Đo lại. Lặp.

Bước 3 bị bỏ qua nhiều nhất và có giá trị cao nhất. Nếu 40% lỗi do nhãn sai thì không siêu tham số nào cứu được.

**Phân tích theo lát cắt:** điểm trung bình che giấu thất bại. Luôn báo cáo theo nhóm quan trọng, như khách hàng mới và cũ, theo vùng, theo loại tài liệu.

**Siêu tham số:** tìm ngẫu nhiên tốt hơn tìm lưới khi chỉ vài tham số thật sự quan trọng. Learning rate và các hệ số regularization nên lấy mẫu theo thang log.

## 8. Học không giám sát

- **K-means:** gán điểm vào tâm gần nhất rồi tính lại tâm, lặp lại. Giả định cụm hình cầu, kích thước tương đương. Kết quả phụ thuộc khởi tạo nên cần chạy nhiều lần.
- **DBSCAN/HDBSCAN:** tìm vùng dày đặc, có khái niệm nhiễu, không cần chọn số cụm.
- **PCA** để nén và khử nhiễu. **UMAP/t-SNE** chỉ để nhìn: khoảng cách giữa các cụm và kích thước cụm trên hình không đáng tin.

Cụm chỉ có giá trị khi dẫn tới hành động khác nhau. Hãy cho chuyên gia nghiệp vụ xem mẫu của từng cụm.

## 9. Bài tập

**★ Cơ bản**
1. Viết k-fold cross-validation từ đầu. So với scikit-learn.
2. Viết hàm tính precision, recall, F1, ROC-AUC bằng NumPy. AUC tính theo định nghĩa xếp hạng.
3. Chứng minh trung bình của `y` là hằng số tối ưu cho MSE, trung vị là tối ưu cho MAE.

**★★ Vận dụng**

4. Sửa `gbm.py` để phân loại nhị phân. Gradient âm lúc này là gì?
5. Vẽ learning curve cho hai model trên cùng dữ liệu. Kết luận có nên thu thập thêm dữ liệu không.
6. Vẽ biểu đồ hiệu chỉnh cho random forest và hồi quy logistic. Áp dụng `CalibratedClassifierCV`.
7. Tạo một kiểu rò rỉ thứ ba, do thời gian, và viết test phát hiện nó.

**★★★ Thử thách** (chọn ít nhất một bài)

8. Làm trọn một bài Kaggle dữ liệu bảng. Nộp kèm báo cáo hai trang: cách chia dữ liệu và lý do, baseline, bảng phân tích lỗi, ba thí nghiệm thất bại và bài học. Mục tiêu là điểm cross-validation khớp với bảng xếp hạng, không phải thứ hạng cao.
9. Viết cây quyết định từ đầu, tìm điểm chia tốt nhất trong O(n log n) cho mỗi đặc trưng.

## 10. Cổng kiểm tra

Một ngày, với một bộ dữ liệu bạn chưa thấy. Không dùng AI, được tra tài liệu chính thức của thư viện.

- [ ] Viết một trang đặt bài toán, trả lời đủ năm câu ở mục 1.
- [ ] Chọn cách chia dữ liệu và bảo vệ được lựa chọn đó.
- [ ] Có baseline, một model tuyến tính, một model boosting, đều nằm trong `Pipeline`.
- [ ] Báo cáo metric kèm khoảng tin cậy và ít nhất hai lát cắt.
- [ ] Phân tích 50 mẫu sai, đề xuất bước tiếp theo có căn cứ.
- [ ] Trả lời được: "Vì sao tôi nên tin con số này?"

## 11. Tài liệu chính

- [Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction) (Andrew Ng) để có nền tảng. Khóa dùng TensorFlow, chỉ lấy khái niệm; chứng chỉ có phí, xem điều kiện học thử trên trang khóa học.
- [*Hands-On Machine Learning with Scikit-Learn and PyTorch*](https://www.oreilly.com/library/view/hands-on-machine-learning/9798341607972/) (Aurélien Géron, 2025), trả phí; [notebook kèm sách](https://github.com/ageron/handson-mlp) miễn phí. Đọc các phần về ML cổ điển. Bản này thay TensorFlow bằng PyTorch, phù hợp với các chương sau.
- Tra cứu sâu: [*An Introduction to Statistical Learning*](https://www.statlearning.com/), PDF miễn phí, có bản Python.

---
[← 02 Toán](02-toan.md) · [Mục lục](README.md) · [04 Deep learning →](04-deep-learning.md)
