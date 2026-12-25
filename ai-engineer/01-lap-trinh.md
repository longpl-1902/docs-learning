# 01 – Lập trình cho AI

**Thời lượng:** 4 tuần · **Code:** [`code/ch01`](code/ch01)

Phần lớn lỗi trong dự án AI là lỗi dữ liệu và lỗi phần mềm, không phải lỗi thuật toán. Chương này xây thói quen để bạn tin được vào con số mình in ra.

**Sau chương này bạn có thể:**
- giải thích khi nào Python sao chép và khi nào nó chia sẻ dữ liệu;
- thay vòng lặp bằng phép tính vector hóa và kiểm soát được shape;
- làm sạch dữ liệu mà mọi dòng bị loại đều được đếm;
- viết code người khác chạy lại ra đúng kết quả của bạn.

## 1. Python: hiểu đúng mô hình dữ liệu

### 1.1 Biến là cái nhãn, không phải cái hộp

```python
a = [1, 2]
b = a          # b và a cùng trỏ tới MỘT list
b.append(3)
print(a)       # [1, 2, 3]
```

Gán không sao chép. Truyền tham số vào hàm cũng vậy. Nếu hàm sửa list, dict hoặc mảng nhận vào thì nơi gọi bị ảnh hưởng. Quy tắc an toàn: **hàm xử lý dữ liệu trả về bản mới và không sửa đầu vào**. Hàm như vậy gọi là hàm thuần, rất dễ test.

Kiểu bất biến (`int`, `str`, `tuple`, `frozenset`) không sửa được nên chia sẻ vẫn an toàn. Ngoại lệ: tuple chứa list thì bạn không thay được phần tử của tuple, nhưng list bên trong vẫn sửa được.

### 1.2 Generator: xử lý dữ liệu lớn hơn RAM

```python
def read_batches(path, size=1000):
    batch = []
    with open(path, encoding="utf-8") as f:   # with bảo đảm file được đóng cả khi có lỗi
        for line in f:                        # đọc từng dòng, không nạp cả file
            batch.append(line.rstrip("\n"))
            if len(batch) == size:
                yield batch
                batch = []
    if batch:                                 # hay bị quên: lô cuối không đầy
        yield batch
```

`yield` trả từng lô rồi tạm dừng. Bộ nhớ dùng phụ thuộc vào `size`, không phụ thuộc độ lớn file. DataLoader của PyTorch hoạt động theo cùng ý tưởng.

### 1.3 Kiểu và dataclass

Type hint không làm chương trình chạy khác đi, nhưng giúp editor và `mypy` bắt lỗi sớm. Dùng `@dataclass(frozen=True)` cho cấu hình và kết quả, thay cho dict có khóa gõ tay:

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class TrainConfig:
    lr: float = 1e-3
    batch_size: int = 64
    seed: int = 0
```

Gõ sai `config["bacth_size"]` chỉ lỗi lúc chạy. Gõ sai `config.bacth_size` thì editor báo ngay.

### 1.4 Xử lý lỗi

- Bắt đúng loại lỗi bạn biết cách xử lý. `except Exception: pass` che mất lỗi thật.
- Kiểm tra dữ liệu ở **biên** (đọc file, nhận request), bên trong thì tin tưởng.
- Thông báo lỗi phải có giá trị gây lỗi: `raise ValueError(f"batch_size phải > 0, nhận {n}")`.

## 2. NumPy: nghĩ theo mảng

### 2.1 Shape là thứ phải đọc đầu tiên

Quy ước dùng trong cả giáo trình: `X` có shape `(n, d)`, gồm `n` mẫu và `d` đặc trưng. Viết shape vào comment ở mỗi dòng biến đổi. Đây là thói quen chống lỗi hiệu quả nhất khi làm deep learning.

`axis=0` nghĩa là **gộp dọc theo các hàng**, nên trục hàng biến mất: `X.mean(axis=0)` có shape `(d,)`.

### 2.2 Broadcasting

So hai shape **từ phải sang trái**. Hai chiều tương thích khi bằng nhau, hoặc một trong hai bằng 1. Chiều thiếu coi như bằng 1.

| A | B | Kết quả |
|---|---|---|
| `(100, 5)` | `(5,)` | `(100, 5)` |
| `(100, 5)` | `(100, 1)` | `(100, 5)` |
| `(100, 5)` | `(100,)` | lỗi |
| `(100,)` | `(100, 1)` | `(100, 100)` ⚠️ |

Dòng cuối rất nguy hiểm vì **không báo lỗi**. Ví dụ `y` có shape `(n,)` còn `pred` có shape `(n, 1)`: `((pred - y)**2).mean()` vẫn ra một con số, nhưng là trung bình của `n × n` hiệu. Model học sai mà bạn không hề biết. Cách phòng: `assert pred.shape == y.shape`.

### 2.3 Khoảng cách từng cặp, không dùng vòng lặp

Cho `A` shape `(n, d)` và `B` shape `(m, d)`. Từ khai triển bình phương:

```math
\|a - b\|^2 = \|a\|^2 - 2\,a^\top b + \|b\|^2
```

```python
def pairwise_sq_dist(A, B):
    aa = (A**2).sum(axis=1, keepdims=True)    # (n, 1)
    bb = (B**2).sum(axis=1)                   # (m,)
    return np.maximum(aa - 2 * A @ B.T + bb, 0)   # (n, m); chặn số âm do sai số làm tròn
```

### 2.4 View và copy

- Cắt lát `X[2:5]` là **view**: sửa nó là sửa `X`.
- Chỉ mục bằng mảng hoặc mask `X[mask]` là **copy** khi đọc. Riêng phép gán `X[mask] = 0` sửa thẳng `X`.
- Không chắc thì dùng `np.shares_memory(a, b)`.

### 2.5 Vì sao nhanh

Chạy `python code/ch01/bench.py` để nhân hai ma trận 200×200. Trên máy soạn giáo trình:

```text
n=200  loop=320 ms  numpy=0.174 ms  nhanh gấp 1,841 lần
```

Đừng tin một con số đo một lần. Chạy lại trên chính máy đó vào lúc khác, ba lần liền cho 269, 352 và 594 lần. Kết luận chắc chắn chỉ là "nhanh hơn hàng trăm lần trở lên". Muốn so hai cách sát nhau thì phải đo nhiều lần và nhìn cả độ dao động. NumPy gọi thư viện BLAS viết bằng C/Fortran, dùng lệnh SIMD và nhiều luồng, dữ liệu nằm liền nhau trong bộ nhớ. Vòng lặp Python phải kiểm tra kiểu và tạo object ở mỗi phép tính.

### 2.6 Số thực không chính xác

```python
0.1 + 0.2 == 0.3                       # False
np.isclose(0.1 + 0.2, 0.3)             # True
np.float32(16_777_216) + np.float32(1) # 16777216.0, số 1 biến mất
```

So sánh số thực bằng `isclose`. Khi tính `log(sum(exp(x)))`, luôn trừ giá trị lớn nhất trước để không bị tràn số:

```math
\log\sum_i e^{x_i} = m + \log\sum_i e^{x_i - m}, \qquad m = \max_i x_i
```

Công thức này xuất hiện lại ở softmax trong chương 04 và 05.

## 3. Pandas và SQL: làm sạch có trách nhiệm

Đọc và chạy [`pipeline.py`](code/ch01/pipeline.py). Dữ liệu giả lập có dòng trùng, tiền dạng chữ `1.250.000`, tên viết hoa lẫn lộn và ngày không tồn tại `31/02/2026`. Kết quả:

```text
CleanReport(rows_in=1050, duplicates=50, bad_amount=20, bad_date=20, rows_out=960)
  month customer    total
2026-01       An 37392000
2026-02     Bình 26668000
2026-03       An 30070000
2026-04       An 40798000
2026-05     Bình 48464000
2026-06       An 42570000
```

**Nguyên tắc 1: mọi dòng bị loại đều phải được đếm.** `CleanReport` cho phép kiểm tra `đầu vào = trùng + tiền hỏng + ngày hỏng + đầu ra`. Nếu một ngày tỷ lệ hỏng nhảy từ 2% lên 30%, bạn thấy ngay thay vì train trên dữ liệu thiếu.

**Nguyên tắc 2: chỉ định rõ định dạng.** `pd.to_datetime("01/02/2026")` mặc định hiểu là ngày 2 tháng 1. Phải truyền `format="%d/%m/%Y"`.

**Nguyên tắc 3: merge phải có ràng buộc.** `left.merge(right, on="id", validate="many_to_one")` báo lỗi khi bảng phải có khóa trùng. Thiếu nó, số dòng có thể tăng âm thầm và doanh thu bị nhân đôi.

**Nguyên tắc 4: giá trị thiếu có ý nghĩa.** Hỏi vì sao nó thiếu trước khi điền. "Không có ngày hủy" nghĩa là chưa hủy, không phải lỗi. Thường nên thêm một cột cờ `is_missing`.

### SQL cần thành thạo

- `JOIN` (inner, left) và hiểu khi nào số dòng tăng.
- `GROUP BY`, và khác biệt giữa `WHERE` (lọc trước khi gộp) và `HAVING` (lọc sau khi gộp).
- `WITH` để tách truy vấn thành bước có tên.
- **Window function**: tính trên nhóm mà không gộp dòng. Truy vấn `TOP_PER_MONTH` dùng `RANK() OVER (PARTITION BY month ORDER BY total DESC)` để lấy khách hàng đứng đầu mỗi tháng.

Chú ý: `NULL = NULL` không đúng trong SQL, phải dùng `IS NULL`. `COUNT(cột)` bỏ qua NULL, `COUNT(*)` thì không.

## 4. Kỹ thuật phần mềm tối thiểu

### 4.1 Test

Test cho code dữ liệu nên kiểm tra **tính chất**, không chỉ một ví dụ. Xem [`test_pipeline.py`](code/ch01/test_pipeline.py):

- tổng số dòng được bảo toàn;
- chạy hai lần ra kết quả giống nhau;
- đầu vào không bị sửa;
- hai cách tính độc lập (SQL và Pandas) cho cùng kết quả.

Cách cuối đặc biệt mạnh. Bạn sẽ dùng lại nó để kiểm tra gradient ở chương 02 và KV cache ở chương 05.

### 4.2 Tái lập

Một kết quả chỉ có giá trị khi chạy lại được. Cần cố định bốn thứ:

1. **Code:** commit hash.
2. **Dữ liệu:** phiên bản hoặc checksum của file.
3. **Môi trường:** phiên bản thư viện đã khóa.
4. **Ngẫu nhiên:** seed, truyền tường minh qua `rng = np.random.default_rng(seed)` thay vì đặt seed toàn cục.

### 4.3 Git hằng ngày

- Commit nhỏ, mỗi commit một ý. Tin nhắn trả lời "vì sao", vì diff đã nói "cái gì".
- Làm trên nhánh, mở pull request ngay cả khi làm một mình. Tự đọc diff giúp phát hiện nhiều lỗi.
- Không commit dữ liệu, model hoặc bí mật. Thêm `.env` vào `.gitignore` từ đầu.
- `git bisect` tìm commit gây lỗi bằng tìm kiếm nhị phân: 1000 commit cần khoảng 10 lần thử.

### 4.4 Dòng lệnh và Docker

Cần quen: `ssh`, `rsync`, `tmux`, `grep`, `ps`, `df`, `nvidia-smi`, biến môi trường, chuyển hướng `>` và pipe `|`.

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY code/ code/
CMD ["python", "code/ch01/pipeline.py"]
```

Dockerfile này chưa được chạy thử trên máy soạn giáo trình. Build context là thư mục khóa (nơi có `requirements.txt` và `code/`).

`requirements.txt` được copy **trước** mã nguồn để Docker dùng lại lớp cài thư viện khi chỉ có code thay đổi. Đây là khác biệt giữa build vài giây và vài phút.

### 4.5 Độ phức tạp

Biết ước lượng trước khi chạy. `x in list` tốn O(n), `x in set` trung bình O(1). Lọc 1 triệu phần tử theo danh sách 100 nghìn phần tử: dùng list có thể cần tới 10¹¹ phép so sánh, dùng set chỉ cần khoảng 10⁶ lần tra.

## 5. Lỗi thường gặp

| Triệu chứng | Nguyên nhân hay gặp |
|---|---|
| Loss "đẹp" nhưng model vô dụng | Broadcasting `(n,)` với `(n,1)` |
| Số dòng tăng sau merge | Khóa trùng ở bảng phải |
| Kết quả đổi mỗi lần chạy | Quên seed, hoặc dựa vào thứ tự của `set` |
| Tiếng Việt thành ký tự lạ | Không chỉ định `encoding="utf-8"` |
| So khớp tên tiếng Việt thất bại dù nhìn giống nhau | Unicode dựng sẵn và tổ hợp khác nhau, cần `unicodedata.normalize("NFC", s)` |
| Notebook chạy được, máy khác thì không | Chạy cell không theo thứ tự. Luôn thử "Restart & Run All" |

## 6. Bài tập

**★ Cơ bản**
1. Viết `top_k(words, k)` trả về `k` từ phổ biến nhất, hòa thì theo bảng chữ cái. Viết 3 test.
2. Cho `X` shape `(n, d)`, viết hàm chuẩn hóa từng cột, xử lý được cột hằng số (độ lệch chuẩn bằng 0).
3. Tính `softmax` theo hàng cho ma trận `(n, k)`, không tràn số với đầu vào `[1000, 1001]`.

**★★ Vận dụng**

4. Viết k-NN bằng NumPy, không vòng lặp trên mẫu test, dùng `pairwise_sq_dist`. So kết quả với scikit-learn.
5. Thêm vào `pipeline.py` bước loại đơn hàng có số tiền âm. Test "mọi dòng đều được đếm" phải vẫn đúng.
6. Viết SQL tính doanh thu lũy kế theo tháng của từng khách hàng bằng window function.

**★★★ Thử thách** (chọn ít nhất một bài)

7. File log 10 GB, máy có 4 GB RAM. Tìm 100 địa chỉ IP xuất hiện nhiều nhất. Phân tích bộ nhớ khi số IP khác nhau rất lớn.
8. Lấy một bộ dữ liệu công khai bạn quan tâm. Viết pipeline hoàn chỉnh có report, test và Dockerfile. Nhờ người khác chạy trên máy họ chỉ với README.

## 7. Cổng kiểm tra

Làm trong 3 giờ, không dùng AI, được tra tài liệu chính thức của thư viện.

- [ ] Nhận một file CSV bẩn chưa từng thấy, xuất ra bảng sạch và báo cáo số dòng bị loại theo từng lý do.
- [ ] Có ít nhất 4 test, trong đó 1 test so hai cách tính độc lập.
- [ ] Không có vòng lặp Python trên từng dòng dữ liệu.
- [ ] Chạy được trên máy sạch bằng đúng một lệnh.
- [ ] Giải thích bằng lời: view và copy, broadcasting, `WHERE` và `HAVING`.

## 8. Tài liệu chính

- [*Python for Data Analysis*, 3rd ed.](https://wesmckinney.com/book/) (Wes McKinney), viết cho pandas 2.0, bản đọc online miễn phí. Đọc chương 2–10.
- [NumPy: the absolute basics](https://numpy.org/doc/stable/user/absolute_beginners.html) và [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html).
- [Pro Git](https://git-scm.com/book/en/v2), chương 1–3.

---
[← 00 Kiểm tra đầu vào](00-kiem-tra-dau-vao.md) · [Mục lục](README.md) · [02 Toán →](02-toan.md)
