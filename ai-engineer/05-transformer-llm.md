# 05 – Transformer và LLM

**Thời lượng:** 7 tuần · **Code:** [`code/ch05`](code/ch05)

**Sau chương này bạn có thể:**
- tự viết GPT, giải thích từng dòng và chứng minh nó đúng bằng test;
- giải thích một LLM được tạo ra qua những giai đoạn nào;
- fine-tune bằng LoRA và biết khi nào **không** nên fine-tune;
- ước lượng bộ nhớ và chi phí khi chạy một LLM.

## 1. Tokenizer

LLM không đọc chữ cái. Nó đọc các số nguyên ứng với mảnh văn bản. **BPE** bắt đầu từ 256 giá trị byte rồi lặp lại việc gộp cặp liền kề xuất hiện nhiều nhất thành một token mới.

[`bpe.py`](code/ch05/bpe.py) học trên một đoạn tiếng Việt ngắn:

```text
'Mô hình ngôn ngữ': 16 ký tự, 21 byte, 4 token
'The language model': 18 ký tự, 18 byte, 17 token
```

Câu tiếng Việt cần ít token vì tokenizer được học trên tiếng Việt. Câu tiếng Anh gần như mỗi byte một token. Đa số tokenizer thực tế thì ngược lại: dữ liệu học chủ yếu là tiếng Anh, nên tiếng Việt thường tốn nhiều token hơn cho cùng nội dung.

**Hệ quả cần nhớ:**
- Chi phí và giới hạn context tính theo token. Hãy đo trên dữ liệu thật của bạn, đừng ước lượng theo số từ.
- Model khó đếm chữ cái hoặc đảo ngược chuỗi, vì nó không nhìn thấy từng chữ.
- Khoảng trắng và chữ hoa làm thay đổi token.
- Mỗi họ model có tokenizer riêng, không dùng lẫn để đếm.

## 2. Self-attention

### 2.1 Ý tưởng

Mỗi token tạo ra ba vector:
- **Query:** tôi đang tìm thông tin gì?
- **Key:** tôi có thông tin loại gì?
- **Value:** nội dung tôi sẽ đưa ra nếu được chọn.

```math
\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V
```

`QKᵀ` shape `(T, T)` chứa điểm tương đồng giữa mọi cặp token. Softmax theo hàng biến điểm thành trọng số, rồi lấy trung bình có trọng số các value.

### 2.2 Vì sao chia cho căn `d_k`

Nếu các thành phần của `q`, `k` độc lập, trung bình 0, phương sai 1 thì:

```math
\operatorname{Var}(q^\top k) = \sum_{i=1}^{d_k} \operatorname{Var}(q_i k_i) = d_k
```

Mỗi số hạng có phương sai 1 vì `q_i` và `k_i` độc lập, trung bình 0: `Var(q_i k_i) = E[q_i²] · E[k_i²] - 0 = 1`.

Với `d_k = 64`, điểm số có độ lệch chuẩn 8. Softmax của các số lệch lớn như vậy gần như dồn hết vào một vị trí, và gradient gần bằng 0. Chia cho `√d_k` đưa phương sai về 1.

### 2.3 Mặt nạ nhân quả

Khi dự đoán token tiếp theo, vị trí `i` không được nhìn các vị trí sau `i`. Ma trận `M` đặt `-∞` vào các ô đó, nên sau softmax trọng số bằng 0.

Thiếu mặt nạ, loss giảm rất đẹp vì model chép đáp án, nhưng khi sinh văn bản thì hỏng. Test `test_future_tokens_never_change_past_logits` bắt đúng lỗi này: đổi các token sau, kết quả của các vị trí trước phải giữ nguyên.

### 2.4 Nhiều đầu

Chia `d_model` thành `h` phần, mỗi phần làm attention riêng rồi ghép lại. Mỗi đầu có thể học một kiểu quan hệ khác nhau. Tổng chi phí gần như không đổi so với một đầu lớn.

### 2.5 Chi phí

Chi phí của ma trận attention tăng theo **bình phương** độ dài chuỗi: số phép tính là `O(T²·d)`, bộ nhớ để lưu ma trận là `O(h·T²)` với `h` đầu. Tăng context gấp đôi thì phần này tốn gấp bốn. FlashAttention giảm bộ nhớ bằng cách không lưu trọn ma trận, nhưng số phép tính vẫn là bậc hai.

## 3. Khối Transformer

```python
x = x + attention(layer_norm(x))   # các token trao đổi thông tin
x = x + mlp(layer_norm(x))         # xử lý riêng từng token
```

Kết nối tắt tạo một "đường cao tốc" mà mỗi lớp đọc từ đó và ghi thêm vào. LayerNorm đặt **trước** (pre-norm) giúp huấn luyện ổn định hơn.

**Vị trí:** attention tự nó không phân biệt thứ tự, nên phải thêm thông tin vị trí. GPT nhỏ ở đây dùng embedding vị trí học được. Nhiều model mới dùng **RoPE**: xoay `q` và `k` theo góc tỷ lệ với vị trí, khiến tích vô hướng phụ thuộc vị trí chỉ qua khoảng cách tương đối.

**Các thay đổi phổ biến từ GPT-2 đến nay:** RMSNorm thay LayerNorm, SwiGLU thay GELU, RoPE thay vị trí học được, *grouped-query attention* để từng nhóm đầu query dùng chung một cặp K, V, và *mixture of experts* để mỗi token chỉ chạy qua một phần tham số.

### Đếm tham số

Mỗi khối có khoảng `4d²` cho attention (Q, K, V, đầu ra) và `8d²` cho MLP mở rộng 4 lần, tổng `≈ 12d²`. GPT nhỏ của ta có 2 khối, `d = 128`: `2 × 12 × 128² = 393.216`. Script in ra 400.256, phần còn lại 7.040 là embedding token (1.664), embedding vị trí (1.152), lớp đầu ra (1.664), LayerNorm (1.280) và bias của MLP (1.280).

## 4. Huấn luyện GPT của bạn

[`gpt.py`](code/ch05/gpt.py) học phép cộng hai số có hai chữ số. Chọn bài này vì chấm được chính xác, và khoảng 20% phép tính bị giữ lại để kiểm tra model có học **quy tắc** hay chỉ học thuộc.

Cách chia rất quan trọng. `a+b` và `b+a` có cùng đáp án. Nếu chia ngẫu nhiên từng phép tính, phần lớn phép tính trong test có cặp đảo nằm trong train, và model có thể đạt điểm cao chỉ nhờ nhớ rằng thứ tự không quan trọng. Vì vậy `make_data` chia theo **cặp không thứ tự** `{a, b}`: cả hai chiều cùng vào train (8.001 mẫu) hoặc cùng vào test (1.999 mẫu). Đây là một dạng rò rỉ dữ liệu như ở chương 03.

```text
tham số: 400,256
loss đầu=2.622  (kỳ vọng ln 13=2.565)
bước    0  loss=2.6100  đúng hoàn toàn trên phép tính chưa thấy=0.1%
bước  200  loss=0.1039  đúng hoàn toàn trên phép tính chưa thấy=79.9%
bước  400  loss=0.0010  đúng hoàn toàn trên phép tính chưa thấy=100.0%
bước  600  loss=0.0005  đúng hoàn toàn trên phép tính chưa thấy=100.0%
cuối cùng: train=100.0%  test=100.0%
test không có bản đổi hàng đơn vị trong train: 713 mẫu, đúng 100.0%
```

Model đạt 100% trên các phép tính mà cả chiều xuôi lẫn chiều đảo đều không có trong train. Còn một đối xứng nữa: đổi chỗ hai chữ số hàng đơn vị (`12+07` và `17+02`) cho cùng tổng, và 1.286 trong 1.999 mẫu test có bản như vậy trong train. Dòng cuối của đầu ra đo riêng 713 mẫu còn lại: vẫn đúng 100%. Model đã ghép lại được quy tắc từ các chữ số, không phải tra bảng. Kết luận này chỉ đúng trong phạm vi số có hai chữ số: chưa có gì cho thấy model cộng được số ba chữ số. Script chạy khoảng 1 đến 2 phút trên CPU một luồng, tùy máy.

Ba chi tiết đáng chú ý:

1. **Loss chỉ tính trên phần trả lời.** Phần đề bài được gán nhãn `-100` để bỏ qua. Đây là cách làm chuẩn khi fine-tune theo chỉ dẫn.
2. **Đáp án viết ngược**, hàng đơn vị trước. Khi đó số nhớ đi cùng chiều sinh token. Cách trình bày dữ liệu ảnh hưởng đến tốc độ học, nhưng đừng đoán mức độ: với số hai chữ số, khác biệt đo được khá nhỏ. Bài tập 4 cho bạn tự đo.
3. **Loss ban đầu gần `ln 13`**, vì có 13 ký tự. Đây là phép kiểm tra từ chương 04.

### KV cache

Khi sinh token thứ `t`, K và V của các token trước không đổi, nhờ mặt nạ nhân quả: chúng không nhìn thấy token mới. Vì vậy ta lưu lại dùng tiếp. Sau lượt đầu, mỗi bước chỉ đưa một token vào model. Test `test_kv_cache_equals_full_forward` chứng minh hai cách cho cùng kết quả.

Bộ nhớ KV cache cho mỗi chuỗi:

```math
2 \times L \times n_{kv} \times d_{head} \times T \times \text{byte mỗi số}
```

Ví dụ 32 lớp, 8 đầu KV, `d_head = 128`, context 8.192 token, số 16 bit: `2 × 32 × 8 × 128 × 8192 × 2 byte = 1 GiB` cho **một** người dùng. Đây thường là thứ giới hạn số người dùng đồng thời, không phải trọng số model.

## 5. Sinh văn bản

- **Temperature `τ`:** chia logits cho `τ`. Nhỏ thì chắc chắn, lớn thì đa dạng.
- **Top-p:** chỉ lấy nhóm token nhỏ nhất có tổng xác suất đạt `p`.
- **Giải mã tham lam** không bảo đảm chuỗi có xác suất cao nhất, và không bảo đảm đúng.

Temperature bằng 0 vẫn có thể cho kết quả khác nhau trên dịch vụ thật, do số học dấu phẩy động và cách ghép batch. Một số API mới không còn cho chỉnh các tham số này. Đừng xây hệ thống dựa trên giả định đầu ra luôn giống nhau.

## 6. Một LLM được tạo ra thế nào

| Giai đoạn | Dữ liệu | Mục tiêu | Kết quả |
|---|---|---|---|
| **Pretraining** | Hàng nghìn tỷ token | Dự đoán token tiếp theo | Biết nhiều, nhưng chỉ biết viết tiếp |
| **SFT** | Cặp chỉ dẫn và câu trả lời tốt | Cross-entropy trên câu trả lời | Biết làm theo chỉ dẫn |
| **Học theo sở thích** | Cặp câu trả lời tốt hơn và kém hơn | RLHF, DPO | Hữu ích, an toàn, đúng văn phong |
| **RL có kiểm chứng** | Bài toán chấm tự động được | Thưởng khi đúng | Suy luận nhiều bước tốt hơn |

### Luật co giãn

Loss giảm theo hàm lũy thừa khi tăng tham số, dữ liệu và tính toán. Nghiên cứu Chinchilla cho thấy với ngân sách tính toán cố định, nên tăng dữ liệu song song với tham số, khoảng 20 token cho mỗi tham số. Thực tế thường huấn luyện model nhỏ trên nhiều dữ liệu hơn mức đó, vì chi phí suy luận về sau rẻ hơn.

### DPO

Với câu trả lời được chọn `y_w` và bị loại `y_l`:

```math
\mathcal{L} = -\log \sigma\!\left(\beta\left[\log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\right]\right)
```

Nói bằng lời: tăng xác suất tương đối của câu tốt so với câu kém, nhưng tính so với model tham chiếu để không trôi quá xa. Dạng này giống hệt hồi quy logistic ở chương 02.

### Vì sao model bịa

Model được huấn luyện để viết tiếp hợp lý, không phải để kiểm chứng sự thật. Câu sai nhưng nghe quen có xác suất cao. Nhiều bài đánh giá còn thưởng cho việc đoán hơn là nói "không biết". Cách giảm: cung cấp nguồn, yêu cầu trích dẫn, cho phép từ chối, và đo tỷ lệ bịa.

## 7. LoRA

Thay vì sửa ma trận `W` cỡ `(d, k)`, đóng băng nó và học phần chênh có hạng thấp:

```math
W' = W + \frac{\alpha}{r} B A, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k}
```

`B` khởi tạo bằng 0, nên lúc đầu model giống hệt bản gốc. Kết quả của [`lora.py`](code/ch05/lora.py), dạy model cộng làm phép trừ:

```text
model gốc:  cộng=100.0%  trừ=1.8%
hạng 8, 800 bước, seed 0, tham số LoRA: 32,768 = 8.2% model gốc
bật LoRA:   cộng=2.7%  trừ=56.5%
trừ trên train=58.0%
đổi '-' thành '+': vẫn trả |a-b| ở 42.7% số câu
tắt LoRA:   cộng=100.0%  trừ=1.8%
```

Mỗi lần train 800 bước mất khoảng 1 phút trên CPU một luồng khi máy rảnh, vài phút khi máy bận.

**Đọc kết quả này kỹ, có bốn bài học:**

1. **LoRA tháo rời được.** Tắt đi, khả năng cộng trở lại nguyên vẹn 100%.
2. **Bật lên thì phép cộng hỏng gần hết.** Ta chỉ huấn luyện trên phép trừ và không đo phép cộng trong lúc đó. Hiện tượng này thường được gọi là *catastrophic forgetting*. Ở đây trọng số gốc còn nguyên, nên đúng hơn là phần LoRA lấn át kỹ năng cũ. Luôn đo cả những việc model vốn làm tốt.
3. **Mới đạt 56,5%, và chưa vội đổ cho hạng.** Đổi từng thứ một, mỗi cấu hình chạy hai seed (`--seed 0` và `--seed 1`, đổi khởi tạo LoRA và thứ tự batch):

| Lệnh | Test, seed 0 | Test, seed 1 | Train, seed 0 | Train, seed 1 |
|---|---|---|---|---|
| `python code/ch05/lora.py` | 56,5% | 80,2% | 58,0% | 81,1% |
| `python code/ch05/lora.py --r 16` | 67,2% | 88,9% | 70,7% | 91,4% |
| `python code/ch05/lora.py --steps 1600` | 97,7% | 94,8% | 99,2% | 96,5% |

Hạng 16 cao hơn ở cả hai seed, nhưng mức chênh (khoảng 9 đến 11 điểm) nhỏ hơn dao động giữa hai seed của cùng một cấu hình (khoảng 24 điểm ở hạng 8). Train lâu hơn thì khác: hai seed cho 94,8% và 97,7%, đều cao hơn mọi kết quả ở 800 bước. Còn khoảng của hạng 16 (67,2% đến 88,9%) vẫn chồng lên khoảng của hạng 8 (56,5% đến 80,2%). Ở 800 bước, ngay trên dữ liệu train model cũng chỉ đúng gần bằng trên test: nó **chưa học xong**, không phải học vẹt. Đừng kết luận "model thiếu năng lực" khi chưa thử train lâu hơn.

Hai lưu ý khi đọc bảng. `--steps 1600` không chỉ thêm bước mà còn kéo giãn lịch learning rate. `alpha` giữ nguyên 16, nên `--r 16` cũng đổi hệ số `alpha/r` từ 2 xuống 1.

4. **Điểm cao không cho biết model dựa vào phần nào của đề.** Dòng "đổi dấu" giữ nguyên hai số, đổi `-` thành `+`, rồi đếm số câu model vẫn trả hiệu (bỏ qua các câu mà tổng và hiệu bằng nhau). Model chọn phép tính theo dấu thì phải ra gần 0%.

| Lệnh | Vẫn trả hiệu khi đề là phép cộng, seed 0 | seed 1 |
|---|---|---|
| `python code/ch05/lora.py` | 42,7% | 75,3% |
| `python code/ch05/lora.py --r 16` | 59,6% | 87,8% |
| `python code/ch05/lora.py --steps 1600` | 69,7% | 91,6% |

Đặt cạnh bảng trước: ở cả sáu lần chạy, tỷ lệ vẫn trừ bằng khoảng 71% đến 99% tỷ lệ trừ đúng. Thấp nhất là seed 0 ở 1600 bước (69,7% so với 97,7%): ở đó dấu có ảnh hưởng, nhưng phần lớn khả năng trừ vẫn không dựa vào nó. Lý do: mọi mẫu train đều là phép trừ, nên "luôn trừ" đã đủ để giảm loss, và dấu `-` không mang thông tin gì. Đó cũng là cách dễ hiểu nhất để giải thích bài học 2: bật LoRA thì đề cộng cũng bị đem trừ. Dấu `-` chưa từng xuất hiện khi huấn luyện gốc và embedding của nó vẫn đóng băng, nhưng điều đó ít cản trở khi model không cần đọc nó nhiều.

Điểm cao trên tập test cùng kiểu với tập train không trả lời được câu hỏi "model dựa vào đâu". Muốn biết, hãy đổi đúng thứ đó trong đề rồi đo. Bài tập 7 cho bạn thấy điều gì thay đổi khi dữ liệu train buộc model phải đọc dấu.

**QLoRA** kết hợp LoRA với model gốc lượng tử hóa 4 bit, giúp fine-tune model lớn trên một GPU.

### Khi nào nên fine-tune

Thử theo thứ tự: **prompt tốt hơn → ví dụ mẫu → RAG → fine-tune**.

| Vấn đề | Giải pháp phù hợp |
|---|---|
| Thiếu kiến thức mới hoặc nội bộ | RAG. Fine-tune là cách nhét kiến thức kém tin cậy |
| Sai định dạng, văn phong không ổn định | Prompt, structured output, rồi mới fine-tune |
| Cần model nhỏ, rẻ, nhanh cho một việc hẹp | Fine-tune |
| Chưa có bộ eval | Chưa làm gì cả. Xây eval trước |

## 8. Suy luận hiệu quả

- **Bộ nhớ trọng số:** số tham số × số byte. Model 7 tỷ tham số cần khoảng 14 GB ở 16 bit, 3,5 GB ở 4 bit, chưa kể KV cache.
- **Lượng tử hóa:** giảm số bit cho mỗi trọng số. 8 bit thường mất rất ít chất lượng, 4 bit phải đo trên bài toán của bạn.
- **Continuous batching:** ghép yêu cầu mới vào batch ngay khi có chỗ trống, tăng thông lượng nhiều lần.
- **Speculative decoding:** model nhỏ đoán trước vài token, model lớn kiểm tra song song. Khi cài đúng, phân phối đầu ra không đổi.

Hai con số cần phân biệt: **TTFT** (thời gian tới token đầu tiên, phụ thuộc độ dài prompt) và **tốc độ sinh** (token mỗi giây, thường bị giới hạn bởi băng thông bộ nhớ).

## 9. Đánh giá LLM

- **Perplexity** so được hai model chỉ khi dùng cùng tokenizer và cùng dữ liệu.
- **Benchmark công khai** có thể đã lẫn vào dữ liệu huấn luyện. Dùng để lọc sơ bộ, không để quyết định.
- **Bộ eval riêng** trên dữ liệu và công việc của bạn là thứ duy nhất đáng tin để ra quyết định. Chương 07 dạy cách xây.

## 10. Lỗi thường gặp

| Lỗi | Cách phát hiện |
|---|---|
| Cặp đảo của mẫu test nằm trong train (`b+a` khi test hỏi `a+b`) | Liệt kê các đối xứng của bài toán, chia theo nhóm, viết test |
| Thiếu mặt nạ nhân quả mà tưởng model giỏi vì loss đẹp | Test đổi token tương lai; đo bằng sinh văn bản, không chỉ bằng loss |
| Quên gán `-100` cho phần đề, loss tính cả những thứ không cần học | Test so loss với cross-entropy tính tay trên phần trả lời |
| Đổ cho hạng LoRA khi thật ra chưa train đủ | Đo accuracy trên train; thử train lâu hơn trước |
| So hai cấu hình bằng một seed | Chạy ít nhất hai, ba seed và so chênh lệch với dao động giữa các seed |
| Dùng KV cache nhưng gắn sai vị trí cho token mới | Test so từng token với lượt tiến đầy đủ, chạy ở float64 |
| Điểm test cao nên tin rằng model đã dựa vào mọi phần của đề | Đổi đúng một phần của đề (ví dụ dấu phép tính) rồi đo lại |

## 11. Bài tập

**★ Cơ bản**
1. Bỏ `/ math.sqrt(k.size(-1))` khỏi `gpt.py`, train lại, so tốc độ học.
2. Bỏ mặt nạ nhân quả. Test nào hỏng? Loss và kết quả sinh thay đổi ra sao?
3. Tính KV cache cho 80 lớp, 8 đầu KV, `d_head = 128`, context 32.000, 16 bit, 50 người dùng.

**★★ Vận dụng**

4. Viết đáp án theo thứ tự thường thay vì ngược. So số bước cần để đạt 95%.
5. Thay embedding vị trí bằng RoPE. Test KV cache phải vẫn qua.
6. Thêm temperature và top-p vào `generate`.
7. Trong `lora.py`, trộn 20% phép cộng vào dữ liệu. Vẽ đánh đổi giữa hai kỹ năng.
8. Mở khóa riêng embedding của dấu `-`. Kết quả phép trừ đổi thế nào? Giải thích.

**★★★ Thử thách** (chọn ít nhất một bài)

9. Huấn luyện GPT mức ký tự trên văn bản tiếng Việt bạn có quyền sử dụng. Báo cáo perplexity trên tập giữ lại.
10. Fine-tune một model mở nhỏ bằng QLoRA cho việc trích xuất thông tin. So với chính model đó dùng prompt tốt và 5 ví dụ mẫu. Báo cáo trung thực kể cả khi fine-tune thua.
11. Viết hàm loss DPO và kiểm tra gradient bằng số.

## 12. Cổng kiểm tra

Một ngày. Được dùng tài liệu chính thức của PyTorch. Không dùng trợ lý AI, không mở code của chương và lời giải. Câu ước lượng bộ nhớ làm trên giấy.

- [ ] Viết self-attention nhiều đầu có mặt nạ từ trí nhớ, qua test nhân quả.
- [ ] Giải thích và cài KV cache, chứng minh bằng test là kết quả không đổi.
- [ ] Ước lượng trên giấy bộ nhớ để phục vụ một model 8 tỷ tham số cho 20 người dùng đồng thời.
- [ ] Trình bày 10 phút: từ dữ liệu thô đến một trợ lý trò chuyện gồm những bước nào.
- [ ] Cho ba tình huống, chọn prompt, RAG hay fine-tune và bảo vệ lựa chọn.

## 13. Tài liệu chính

- [*Build a Large Language Model (From Scratch)*](https://www.manning.com/books/build-a-large-language-model-from-scratch) (Sebastian Raschka). Sách trả phí, code miễn phí. Làm theo toàn bộ. Code ở [repo chính thức](https://github.com/rasbt/LLMs-from-scratch).
- [Stanford CS224N](https://web.stanford.edu/class/cs224n/). Xem các bài về attention, pretraining và post-training. Slide là bản Winter 2026; video công khai là bản 2024.
- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course) để quen công cụ thực tế. Có [bản tiếng Việt](https://huggingface.co/learn/llm-course/vi/chapter1/1).
- Paper gốc: [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [LoRA](https://arxiv.org/abs/2106.09685), [Chinchilla](https://arxiv.org/abs/2203.15556), [DPO](https://arxiv.org/abs/2305.18290).

---
[← 04 Deep learning](04-deep-learning.md) · [Mục lục](README.md) · [06 Backend cho AI →](06-backend.md)
