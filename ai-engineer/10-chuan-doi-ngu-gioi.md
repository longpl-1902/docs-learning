# 10 – Chuẩn của đội ngũ giỏi

**Thời lượng:** học song song từ chương 03, khoảng 1 giờ mỗi tuần, không tính thêm vào 54 tuần · **Code:** không có

Viết được code chưa đủ để một đội tin giao việc. Họ cần bạn chốt đúng bài toán, chứng minh bằng số, viết ra để người khác phản biện, và nói thật khi chưa biết. Chương này luyện các việc đó.

**Sau chương này bạn có thể:**
- tự xếp mức năng lực của mình bằng hành vi có bằng chứng;
- thiết kế một hệ thống AI trên giấy, có ước lượng và đánh đổi;
- viết, review design doc và đọc paper có phương pháp;
- trả lời câu phỏng vấn kỹ thuật bằng lời của mình.

## 1. Ma trận năng lực

Mỗi mức gồm cả mức dưới. Chỉ tính một mức khi bạn chỉ ra được **lần gần nhất** đã làm, kèm sản phẩm.

| Trục | 1 – Làm theo | 2 – Tự làm việc được giao | 3 – Chủ một hệ thống | 4 – Dẫn dắt |
|---|---|---|---|---|
| Đặt bài toán | Làm đúng yêu cầu đã viết | Hỏi lại người dùng, chốt metric và baseline trước khi code | Đổi được đề bài sai, nói rõ điều không làm | Chọn việc nào đáng làm cho cả nhóm, dừng được việc không đáng |
| Dữ liệu và đánh giá | Chạy script eval có sẵn | Tự dựng tập test, báo khoảng tin cậy, phân tích lỗi | Giữ eval sống theo traffic, phát hiện rò rỉ và judge lệch | Đặt chuẩn bằng chứng để phát hành |
| Model | Gọi API hoặc train theo hướng dẫn | Gỡ lỗi huấn luyện và prompt theo giả thuyết | Chọn giữa luật, prompt, RAG, fine-tune bằng số đo | Đoán đúng rủi ro kỹ thuật trước khi nhóm đầu tư |
| Backend | Sửa một endpoint | Dựng dịch vụ có xác thực, timeout, test | Thiết kế việc chạy lâu, idempotency, di chuyển dữ liệu | Định ranh giới giữa các dịch vụ, review thiết kế của người khác |
| Vận hành | Đọc log khi được nhờ | Thêm metric, trace, rollback cho phần mình | Đặt SLO, xử lý sự cố, viết postmortem | Sửa quy trình để cả loại sự cố không lặp lại |
| Bảo mật | Không commit bí mật | Lọc quyền dữ liệu, coi đầu ra model là không tin cậy | Mô hình hóa mối đe dọa, có ca tấn công trong CI | Quyết định việc gì không được tự động hóa |
| Giao tiếp | Báo việc đã làm | Báo cả điều chưa chắc và chỗ kẹt, đúng lúc | Viết design doc người khác phản biện được | Đưa người bất đồng tới một quyết định có ghi lại lý do |

Cách dùng: tô mức hiện tại của từng trục, chọn **hai** trục thấp nhất cần cho việc sắp tới, ghi một việc cụ thể cho mỗi trục trong quý.

## 2. Từ yêu cầu mơ hồ ra tiêu chí đo được

Năm bước: (1) ai dùng và quyết định gì; (2) xin 10 ví dụ thật; (3) hỏi sai kiểu nào đắt; (4) đề xuất metric, ngưỡng, cỡ mẫu; (5) viết điều không làm và xin xác nhận bằng văn bản.

Tự viết câu hỏi và đáp án của bạn trước khi đọc đáp án mẫu. Đáp án mẫu dựa trên giả định, không phải câu trả lời duy nhất.

### Tình huống 1: "Làm chatbot cho công ty đi"

- **Hỏi lại:** Ai đang phải trả lời hộ ai? Câu hỏi nào lặp nhiều nhất? Câu trả lời nằm ở tài liệu nào, ai được xem? Trả lời sai thì mất gì?
- **Đáp án mẫu:** hỏi–đáp quy trình nội bộ cho nhân viên mới. Đúng và có trích nguồn từ 85% trên 150 câu lấy từ câu hỏi thật; 0 lần lộ tài liệu ngoài quyền trong bộ ca kiểm quyền; không có thông tin thì nói không biết. Không trả lời về lương và hợp đồng.

### Tình huống 2: "Cho AI kiểm bản vẽ, đỡ sót lỗi"

- **Hỏi lại:** "Lỗi" là gì, cho 20 ví dụ? Bao nhiêu bản mỗi ngày? Ai xem cảnh báo và có bao nhiêu giờ? Bỏ sót và báo nhầm, cái nào tệ hơn?
- **Đáp án mẫu:** bắt ba loại lỗi quy định được bằng luật. Recall từ 90% trên 100 bản có lỗi đã biết; số cảnh báo không vượt sức xem, ví dụ 30 bản mỗi ngày; bản không đọc được phải hiện là "chưa kiểm". Không tự sửa bản vẽ.

### Tình huống 3: "Model trả lời chậm quá, làm cho nhanh"

- **Hỏi lại:** Chậm ở bước nào, đo chưa? Chờ chữ đầu tiên hay chờ xong? Bao nhiêu là đủ nhanh? Được giảm chất lượng tới đâu?
- **Đáp án mẫu:** p95 thời gian tới chữ đầu tiên dưới 2 giây và p95 hoàn tất dưới 15 giây ở tải đỉnh đo được; tỷ lệ đúng trên bộ eval không giảm quá 5 điểm (so theo cặp, khoảng 250 câu; biên 2 điểm cần khoảng 1.550 câu; giả định bất đồng 10%, hai hệ thật sự bằng nhau, một phía 5%, lực 80%). Bắt đầu bằng trace, chưa đổi model.

## 3. Khung system design

Đi đúng thứ tự, nói thành lời giả định của mình:

1. **Yêu cầu:** người dùng, quyết định, quy mô, độ trễ, quyền dữ liệu, điều không làm.
2. **Ước lượng:** dung lượng, số yêu cầu, token, chi phí. Làm tròn mạnh, ghi giả định và cách kiểm.
3. **Baseline:** cách đơn giản nhất chạy được.
4. **Kiến trúc:** luồng ghi (chuẩn bị dữ liệu) và luồng đọc (phục vụ).
5. **Đánh giá:** tập test, metric, ngưỡng phát hành, giám sát sau đó.
6. **Hỏng ở đâu:** phát hiện và giảm thiểu từng chế độ.
7. **Đánh đổi:** phương án đã loại, lý do, khi nào xét lại.

Hai bài dưới dùng giá ghi ngày soạn 2026-12-25, USD mỗi triệu token vào / ra: claude-opus-5-6 4 / 20, claude-sonnet-5-6 2 / 10, claude-haiku-5-5 0,10 / 0,50 (prompt tối đa 100K token). **Kiểm lại giá trước khi dùng.** Chưa tính cache và giảm giá theo lô.

## 4. Bài giải 1: tìm kiếm trên 50.000 tài liệu nội bộ có phân quyền

### 4.1 Yêu cầu

1.000 nhân viên hỏi bằng ngôn ngữ tự nhiên, nhận câu trả lời kèm trích dẫn. Mỗi người chỉ thấy tài liệu mình được xem. Đổi quyền có hiệu lực trong 5 phút. p95 hoàn tất dưới 15 giây. Không trả lời khi không có nguồn.

### 4.2 Ước lượng

Mọi số ở cột "Giả định" phải đo lại trên dữ liệu thật trước khi quyết định.

| Bước | Giả định | Phép tính | Kết quả |
|---|---|---|---|
| Token mỗi tài liệu | 10 trang, 500 token mỗi trang | 10 × 500 | 5.000 |
| Tổng token | 50.000 tài liệu | 50.000 × 5.000 | 250 triệu |
| Chunk mỗi tài liệu | chunk 500, overlap 50 | làm tròn lên (5.000 − 50) / 450 | 11 |
| Số chunk | | 50.000 × 11 | 550.000 |
| Token phải nhúng | tính cả overlap | 550.000 × 500 | 275 triệu |
| Vector thô | 768 chiều, float32 | 550.000 × 768 × 4 byte | 1,69 GB (1,57 GiB) |
| Kèm chỉ mục | chỉ mục tốn thêm 50% | 1,69 × 1,5 | khoảng 2,5 GB |
| Văn bản chunk | 3 byte mỗi token | 275 triệu × 3 byte | khoảng 0,83 GB |
| Lượt hỏi mỗi ngày | 40% dùng, 5 câu mỗi người | 1.000 × 0,4 × 5 | 2.000 |
| QPS đỉnh | ngày 8 giờ, đỉnh gấp 10 | 2.000 / 28.800 × 10 | khoảng 0,7 |
| Yêu cầu đang chạy lúc đỉnh | mỗi câu 8 giây | 0,7 × 8 (định luật Little) | khoảng 6 |
| Token mỗi câu | chỉ dẫn 1.000, 8 chunk, câu hỏi 100; ra 400 | 1.000 + 8 × 500 + 100 | 5.100 vào, 400 ra |
| Cập nhật mỗi ngày | 1% tài liệu đổi | 500 × 11 × 500 | 2,75 triệu token |

Chi phí sinh câu trả lời (22 ngày làm việc mỗi tháng):

| Model | Mỗi câu | Mỗi ngày | Mỗi tháng |
|---|---|---|---|
| claude-opus-5-6 | 5.100 × 4 + 400 × 20, chia 1 triệu = 0,0284 | 56,8 | 1.249,6 |
| claude-sonnet-5-6 | 0,0142 | 28,4 | 624,8 |
| claude-haiku-5-5 | 0,00071 | 1,42 | 31,24 |

Chi phí embedding: giá tùy nhà cung cấp, gọi là `p` USD mỗi triệu token thì lập chỉ mục lần đầu tốn `275 × p`. Nếu chạy model embedding tại chỗ với tốc độ giả định 200 chunk mỗi giây (giả định có GPU; CPU chậm hơn nhiều, phải đo): 550.000 / 200 = 2.750 giây, khoảng 46 phút.

Đọc ra được gì: dữ liệu nằm gọn trên một máy, QPS thấp. Phần khó là **quyền và chất lượng**, không phải quy mô.

### 4.3 Baseline

Tìm theo từ khóa (BM25), lọc quyền, hiện 5 đoạn kèm link, chưa gọi LLM. Nếu người dùng đã đủ hài lòng thì dừng ở đây.

### 4.4 Kiến trúc

```mermaid
flowchart LR
    S[Kho tài liệu<br/>và quyền] --> I[Đồng bộ, chunk,<br/>embedding]
    I --> X[(Chỉ mục từ khóa<br/>và vector, kèm ACL)]
    U[Người dùng] --> A[API xác thực]
    A --> G[Tra nhóm quyền]
    G --> R[Lọc quyền rồi<br/>lấy top-k, trộn RRF]
    X --> R
    R --> L[LLM sinh câu trả lời]
    L --> C[Kiểm trích dẫn<br/>thuộc đoạn đã đưa vào]
    C --> U
```

Điểm quyết định:
- **Lọc quyền trước khi lấy top-k.** Đoạn người dùng không được xem không bao giờ vào prompt.
- Danh tính lấy từ phiên đăng nhập, không nhận từ client. Nhóm quyền tra lại ở server mỗi yêu cầu, hoặc cache dưới 5 phút.
- Đổi quyền và xóa tài liệu đi theo luồng cập nhật riêng, ưu tiên hơn việc nhúng lại, và được đo độ trễ.
- 550.000 vector × 768 là khoảng 422 triệu phép nhân cộng mỗi câu. Đo quét toàn bộ trước; chỉ thêm chỉ mục xấp xỉ khi không đạt độ trễ, và đo recall **khi có lọc quyền**.

### 4.5 Đánh giá

200 câu lấy từ nhu cầu thật, gắn đoạn đúng. Đo riêng truy hồi (recall@8) và câu trả lời (đúng, trích dẫn đúng, từ chối đúng). Ví dụ 170/200 đúng là 85%, khoảng tin cậy Wilson 95% khoảng 79% đến 89%. Bộ ca phân quyền phải đạt 100%; một ca hỏng là chặn phát hành.

### 4.6 Hỏng ở đâu

| Chế độ hỏng | Phát hiện | Giảm thiểu |
|---|---|---|
| Rò tài liệu qua cache | Test hai người khác quyền hỏi cùng câu | Khóa cache gồm phạm vi quyền và phiên bản chỉ mục |
| Rò qua log, trace, trích dẫn | Rà trường được ghi | Mặc định không ghi nội dung; link trích dẫn kiểm quyền lần nữa |
| Quyền đã thu hồi vẫn dùng được | Đo độ trễ đồng bộ, ca kiểm định kỳ | Cảnh báo khi quá 5 phút; không đồng bộ được thì từ chối |
| Tài liệu chứa lệnh tiêm vào prompt | Ca tấn công trong CI | Không cấp tool ghi; lọc link và ảnh ra ngoài ở đầu ra |
| Tài liệu cũ mâu thuẫn tài liệu mới | Phản hồi người dùng | Hiện ngày cập nhật, ưu tiên bản hiện hành |

### 4.7 Phương án đã loại

- **Lọc quyền sau top-k:** có thể còn 0 đoạn dù có tài liệu được phép, và đoạn cấm đã đi qua thêm nhiều chỗ có thể log.
- **Fine-tune trên tài liệu nội bộ:** model không lọc theo quyền được, cập nhật chậm, khó trích nguồn.
- **Mỗi nhóm một chỉ mục:** an toàn hơn nhưng nhân bản nhiều khi nhóm chồng nhau. Xét lại nếu ít nhóm và tách bạch.
- **Đưa cả kho vào context:** 250 triệu token mỗi câu là không khả thi.

## 5. Bài giải 2: kiểm lỗi bản vẽ hàng loạt qua đêm

### 5.1 Yêu cầu

Mỗi đêm 3.000 bản vẽ, từ 22:00 đến 06:00 phải xong. Sáng ra người kiểm thấy danh sách bản nghi có lỗi, xếp theo mức nghiêm trọng, kèm vị trí và lý do. Bản không xử lý được phải hiện rõ. Không tự sửa bản vẽ.

### 5.2 Ước lượng

| Bước | Giả định | Phép tính | Kết quả |
|---|---|---|---|
| Thời gian CPU | 20 giây mỗi bản (đọc và chạy luật), chạy lại 5% | 3.000 × 1,05 × 20 | 63.000 giây |
| Số worker tối thiểu | cửa sổ 8 giờ, hiệu suất 70% | 63.000 / (28.800 × 0,7) | 3,1, lấy 4 |
| Thời gian với 6 worker | | 63.000 / (6 × 0,7) | 15.000 giây, khoảng 4,2 giờ |
| Lượt gọi LLM | 30% bản có ghi chú chữ cần đọc | 3.000 × 0,3 × 1,05 | 945 |
| Token | 3.000 vào, 500 ra mỗi lượt | 945 × 3.000 và 945 × 500 | 2,835 triệu vào, 472.500 ra |
| Đồng thời cho LLM | 10 giây mỗi lượt | 945 × 10 / (28.800 × 0,7) | 0,47; một luồng là đủ, chạy 4 cho dư |
| Dung lượng đầu vào | 2 MB mỗi bản | 3.000 × 2 MB | 6 GB mỗi đêm, 132 GB mỗi 22 đêm |

Với 6 worker, còn gần 4 giờ dư để chạy lại khi hỏng giữa đêm. Bản tối thiểu 4 worker mất 6,25 giờ, dư quá ít.

Chi phí LLM: claude-sonnet-5-6 = 2,835 × 2 + 0,4725 × 10 = khoảng 10,40 USD mỗi đêm, 228,69 mỗi 22 đêm. claude-haiku-5-5 = khoảng 0,52 mỗi đêm, 11,43 mỗi 22 đêm. claude-opus-5-6 = 20,79 mỗi đêm, 457,38 mỗi 22 đêm.

**Người xem buổi sáng**, thường là nút thắt thật:

| Giả định | Phép tính | Kết quả |
|---|---|---|
| 10% bản có lỗi, recall 0,8 | 3.000 × 0,1 × 0,8 | bắt 240 bản, **sót 60 bản** |
| Precision 0,6 | 240 / 0,6 | 400 bản bị gắn cờ |
| Xem 5 phút mỗi bản | 400 × 5 / 60 | 33,3 giờ, hơn 4 người làm cả ngày |
| Precision 0,9, cùng recall | 240 / 0,9 × 5 / 60 | khoảng 22,2 giờ |

Kể cả model rất chính xác, khối cảnh báo vẫn lớn. Phải thống nhất trước: chỉ hiện lỗi nghiêm trọng, gộp lỗi lặp theo nguyên nhân, hoặc có đủ người.

### 5.3 Baseline

Luật tất định: tên file, layer, khung tên, xref thiếu, chữ đè, đối tượng ngoài khung. Luật giải thích được, gần như không tốn tiền. LLM chỉ dùng cho phần luật không làm được, và phải chứng minh nó thêm được lỗi đúng.

### 5.4 Kiến trúc

```mermaid
flowchart LR
    D[Thư mục bản vẽ<br/>chốt lúc 22 giờ] --> E[Tạo việc,<br/>khóa = mã bản vẽ + hash file<br/>+ phiên bản luật, prompt, model]
    E --> Q[(Hàng đợi<br/>có lease)]
    Q --> W[6 worker:<br/>đọc và chạy luật]
    W -- kết quả luật --> K
    W --> M{Có ghi chú<br/>cần đọc?}
    M -- có --> L[LLM, structured output]
    M -- không --> K[(Kết quả)]
    L --> K
    L -- vẫn lỗi --> F
    W -- hỏng 3 lần --> F[Danh sách chưa kiểm]
    K --> R[Báo cáo 06 giờ,<br/>xếp theo mức nghiêm trọng]
    F --> R
```

Giao việc kiểu "ít nhất một lần" nên ghi kết quả phải idempotent. Lease dài hơn thời gian xử lý bản chậm nhất, hoặc được gia hạn. Báo cáo luôn có ba số cộng đủ 3.000: sạch theo các luật đã chạy, bị gắn cờ, chưa kiểm. Bản chưa có cờ mà còn thiếu phần chữ được tính là chưa kiểm.

### 5.5 Đánh giá

Tập test 500 bản đã được người kiểm kỹ, trong đó 50 bản có lỗi. Bắt 40/50 là recall 80%, nhưng khoảng Wilson 95% rộng: khoảng 67% đến 89%. Muốn chắc hơn phải có thêm bản có lỗi. Đo precision và recall theo từng loại lỗi và từng loại bản vẽ. Mỗi tuần lấy mẫu ngẫu nhiên bản "sạch" cho người kiểm để ước lượng tỷ lệ sót.

### 5.6 Hỏng ở đâu

| Chế độ hỏng | Phát hiện | Giảm thiểu |
|---|---|---|
| Một file làm worker treo hoặc chết | Timeout, đếm số lần thử | Tiến trình riêng, giới hạn bộ nhớ, đưa vào danh sách chưa kiểm |
| Không xong trước 06:00 | Cảnh báo theo tiến độ lúc 02:00 | Xử lý bản ưu tiên trước, giao báo cáo một phần có ghi rõ |
| Bản chưa kiểm bị hiểu là sạch | Bản "sạch" nào thiếu bản ghi hoàn tất của một bước bắt buộc; mỗi đêm cài một file hỏng biết trước, phải thấy nó ở "chưa kiểm" | Không có trạng thái mặc định là sạch; tổng ba số khác 3.000 nghĩa là mất bản |
| API LLM lỗi hoặc quá tải | Tỷ lệ lỗi theo bước | Retry có backoff; vẫn lỗi thì ghi "phần chữ chưa kiểm", không tính là sạch |
| Chữ trong bản vẽ chứa lệnh cho model | Ca tấn công trong CI | LLM không có tool ghi, đầu ra ép theo schema, escape khi hiển thị |
| Luật mới làm cảnh báo tăng vọt | So số cờ với đêm trước | Chạy thử trên tập test trước khi đổi, rollback được |

### 5.7 Phương án đã loại

- **Gửi ảnh mọi bản vẽ cho model đa phương thức:** giả định 20.000 token vào và 1.000 token ra mỗi bản (phải đo lại) và chạy lại 5% (3.000 × 1,05 bản), Sonnet tốn (63 triệu × 2 + 3,15 triệu × 10) / 1 triệu = 157,5 USD mỗi đêm, 3.465 mỗi 22 đêm, khoảng 15 lần phương án chọn. Kết quả cũng khó giải thích hơn luật. Xét lại cho loại lỗi chỉ nhìn hình mới thấy.
- **Batch API (gửi theo lô):** chưa chọn. Giá giảm 50%, nhưng tài liệu (đọc ngày 2026-12-25) chỉ nói phần lớn lô xong trong 1 giờ và lô hết hạn sau 24 giờ, nên không bảo đảm kịp 06:00. Dùng được nếu gửi sớm và có đường dự phòng gọi trực tiếp.
- **Kiểm ngay khi lưu file:** phản hồi nhanh hơn nhưng phải tích hợp vào công cụ vẽ. Xét sau khi luật đã ổn.
- **Một tiến trình chạy tuần tự:** 63.000 giây là 17,5 giờ, quá cửa sổ.

## 6. Bốn đề tự giải

Mỗi đề làm trong 60 phút theo khung mục 3, rồi nhờ người khác phản biện.

1. Trợ lý trả lời email khách hỏi tiến độ dự án, 500 email mỗi ngày, người duyệt trước khi gửi.
2. Trích bảng khối lượng từ 10.000 file PDF scan và đối chiếu với mô hình.
3. Phát hiện bản vẽ trùng hoặc gần trùng trong kho 2 triệu file.
4. Agent nhận yêu cầu đổi tên layer hàng loạt, có quyền ghi vào file thật.

## 7. Viết và review design doc

Dùng [mau/design-doc.md](mau/design-doc.md). Viết để một người chưa nghe bạn kể vẫn phản đối được.

| Đoạn yếu | Vì sao yếu | Bản sửa |
|---|---|---|
| "Hệ thống dùng AI để kiểm bản vẽ nhanh và chính xác." | Không kiểm được | "Bắt lỗi thiếu xref và sai tên layer trên 3.000 bản trước 06:00; recall từ 90% trên tập 100 bản có lỗi." |
| "Sẽ dùng RAG vì đây là cách phổ biến." | Không có so sánh | "Baseline BM25 đạt `<số>` recall@8. RAG kết hợp chỉ được chọn nếu hơn bản này khi so theo cặp." |
| "Bảo mật được đảm bảo." | Không nói chống gì | "Người nhóm A không nhận được đoạn của nhóm B; có 20 ca test chạy mỗi lần phát hành." |
| "Chi phí thấp." | Không có phép tính | "2.000 câu × 0,0142 USD = 28,4 USD mỗi ngày; giả định 5.100 token vào, sẽ đo ở tuần 2." |

(Số recall trong bản sửa để trống vì bạn phải đo, không được đoán.)

**Khi review**, hỏi theo thứ tự: bài toán đúng chưa; tiêu chí đo được chưa; baseline đâu; giả định nào làm sập thiết kế nếu sai; hỏng thì ai biết; phương án nào bị bỏ qua. Góp ý ghi rõ **chặn** hay **gợi ý**, và phản biện bản thiết kế, không phản biện người viết.

Tự học, không có người thứ hai: để bản thiết kế qua một ngày rồi tự review theo các câu trên, hoặc nhờ trợ lý AI đóng vai người phản biện. Bạn tự quyết góp ý nào đúng và ghi lý do; lời khen của nó không phải bằng chứng thiết kế đã đạt.

## 8. Đọc paper

### 8.1 Ba lượt (theo Keshav)

| Lượt | Đọc gì | Sau đó trả lời được |
|---|---|---|
| 1, khoảng 5–10 phút | Tựa, abstract, mở đầu, tên mục, kết luận, lướt tài liệu dẫn | Loại bài, đóng góp, có đáng đọc tiếp không |
| 2, khoảng 1 giờ | Toàn bài, xem kỹ hình và bảng, chưa đi sâu chứng minh | Tóm lại được ý chính và bằng chứng cho người khác |
| 3, nhiều giờ | Dựng lại công trình từ giả định, soi từng bước | Điểm mạnh, điểm yếu, giả định ngầm |

Không phải paper nào cũng cần lượt 3. Ghi theo [mau/ghi-chu-paper.md](mau/ghi-chu-paper.md).

### 8.2 14 paper theo thứ tự đọc

Thứ tự đi theo chương 04, 05, 07. Đọc sau khi học mục tương ứng.

| # | Paper | Tác giả đầu, năm | Đọc để hiểu |
|---|---|---|---|
| 1 | [Adam](https://arxiv.org/abs/1412.6980) | Kingma, 2014 | Tối ưu; paper ngắn để tập đọc |
| 2 | [Batch Normalization](https://arxiv.org/abs/1502.03167) | Ioffe, 2015 | Ổn định huấn luyện |
| 3 | [ResNet](https://arxiv.org/abs/1512.03385) | He, 2015 | Kết nối tắt |
| 4 | [Bahdanau attention](https://arxiv.org/abs/1409.0473) | Bahdanau, 2014 | Nguồn gốc attention |
| 5 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Vaswani, 2017 | Transformer |
| 6 | [BERT](https://arxiv.org/abs/1810.04805) | Devlin, 2018 | Pretraining hai chiều |
| 7 | [GPT-3](https://arxiv.org/abs/2005.14165) | Brown, 2020 | Few-shot |
| 8 | [Chinchilla](https://arxiv.org/abs/2203.15556) | Hoffmann, 2022 | Luật co giãn |
| 9 | [InstructGPT](https://arxiv.org/abs/2203.02155) | Ouyang, 2022 | SFT và RLHF |
| 10 | [LoRA](https://arxiv.org/abs/2106.09685) | Hu, 2021 | Fine-tune hiệu quả |
| 11 | [DPO](https://arxiv.org/abs/2305.18290) | Rafailov, 2023 | Học theo sở thích |
| 12 | [RAG](https://arxiv.org/abs/2005.11401) | Lewis, 2020 | Truy hồi |
| 13 | [ReAct](https://arxiv.org/abs/2210.03629) | Yao, 2022 | Agent |
| 14 | [DeepSeek-R1](https://arxiv.org/abs/2501.12948) | DeepSeek-AI, 2025 | RL cho suy luận |

Đọc thêm khi cần: [CoT](https://arxiv.org/abs/2201.11903), [RoPE](https://arxiv.org/abs/2104.09864), [FlashAttention](https://arxiv.org/abs/2205.14135), [QLoRA](https://arxiv.org/abs/2305.14314), [Speculative decoding](https://arxiv.org/abs/2211.17192), [CLIP](https://arxiv.org/abs/2103.00020).

### 8.3 Tái lập một con số

1. Chọn **một** ô trong một bảng, ưu tiên ô đỡ khẳng định chính.
2. Liệt kê mọi thứ cần để có nó: dữ liệu, model, siêu tham số, cách chấm. Chỗ paper không ghi là phát hiện đầu tiên.
3. Thu nhỏ cho vừa máy bạn và viết trước: xu hướng nào phải giữ nguyên.
4. Chạy baseline và phương pháp mới, ít nhất 3 seed.
5. So với paper. Lệch thì ghi giả thuyết. Không chỉnh tới khi ra số đẹp rồi giấu các lần khác.

## 9. 40 câu hỏi phỏng vấn

Trả lời thành lời trong 2 phút trước khi mở đáp án.

### ML (8)

<details><summary><b>1.</b> Bias và variance khác nhau thế nào? Nhìn đâu để biết đang mắc cái nào?</summary>

Bias là sai do model quá đơn giản hoặc giả định sai; variance là sai do model nhạy với tập train cụ thể. Train và validation đều kém thì nghiêng về bias; train tốt mà validation kém thì nghiêng về variance. **Đào sâu:** thêm dữ liệu giúp trường hợp nào, learning curve trông ra sao?
</details>
<details><summary><b>2.</b> Rò rỉ dữ liệu là gì? Cho hai ví dụ.</summary>

Là thông tin không có lúc dự đoán lọt vào huấn luyện hoặc đánh giá. Ví dụ: chọn đặc trưng trên toàn bộ dữ liệu trước khi chia; cùng một khách hàng nằm ở cả train và test. **Đào sâu:** viết test nào để bắt rò rỉ theo thời gian?
</details>
<details><summary><b>3.</b> Lớp dương chỉ 1%. Vì sao ROC-AUC cao vẫn có thể vô dụng?</summary>

ROC-AUC dựa trên tỷ lệ dương tính giả tính trên lớp âm rất lớn. Với recall 0,9 và tỷ lệ dương tính giả 0,05 ở tỷ lệ dương 1%, precision chỉ khoảng 15%. Nên xem PR-AUC, precision tại mức recall cần, và số cảnh báo người phải xử lý. **Đào sâu:** baseline của PR-AUC bằng bao nhiêu?
</details>
<details><summary><b>4.</b> Chọn ngưỡng phân loại thế nào?</summary>

Theo chi phí và sức xử lý, chọn trên validation. Nếu xác suất đã hiệu chỉnh và chỉ có hai loại chi phí, báo dương khi p lớn hơn <code>C_FP / (C_FP + C_FN)</code>. **Đào sâu:** nếu mỗi ngày chỉ xem được 30 ca thì đổi cách chọn ra sao?
</details>
<details><summary><b>5.</b> Random forest và gradient boosting giảm sai số khác nhau thế nào?</summary>

Random forest lấy trung bình nhiều cây sâu, ít tương quan, để giảm variance. Boosting thêm tuần tự cây nhỏ khớp gradient âm, chủ yếu giảm bias. Boosting cần dừng sớm vì quá nhiều cây sẽ quá khớp. **Đào sâu:** vì sao thêm cây vào forest không giảm được phần do tương quan?
</details>
<details><summary><b>6.</b> L1 và L2 khác nhau thế nào?</summary>

L2 co mọi trọng số về gần 0 và ổn định khi đặc trưng tương quan. L1 đưa nhiều trọng số về đúng 0 vì lực kéo không yếu đi khi gần 0. Cả hai cần đặc trưng đã chuẩn hóa. **Đào sâu:** hai đặc trưng gần trùng nhau thì L1 xử lý thế nào?
</details>
<details><summary><b>7.</b> Calibration là gì, khi nào cần?</summary>

Trong các mẫu được đoán 70%, khoảng 70% thật sự dương. Cần khi xác suất được dùng để tính tiền, đặt ngưỡng theo chi phí hoặc báo mức tin cậy. Kiểm bằng reliability diagram; sửa bằng Platt hoặc isotonic trên dữ liệu chưa dùng để fit model. **Đào sâu:** AUC cao có suy ra calibration tốt không?
</details>
<details><summary><b>8.</b> Điểm offline tốt mà chạy thật tệ. Bạn kiểm gì?</summary>

Đặc trưng lúc phục vụ có giống lúc train không, có rò rỉ không, phân phối đầu vào có đổi không, metric offline có đúng với quyết định thật không. Lấy mẫu ca sai ngoài thật và đọc từng ca. **Đào sâu:** phân biệt data drift với concept drift khi nhãn về trễ.
</details>

### Deep learning và LLM (9)

<details><summary><b>9.</b> Vì sao attention chia cho <code>√d_k</code>?</summary>

Nếu thành phần của q và k độc lập, trung bình 0, phương sai 1 thì tích vô hướng có phương sai <code>d_k</code>. Điểm lớn đẩy softmax vào vùng bão hòa, gradient rất nhỏ. Chia cho <code>√d_k</code> đưa phương sai về 1. **Đào sâu:** bỏ phép chia ảnh hưởng gì khi d_k nhỏ?
</details>
<details><summary><b>10.</b> Mặt nạ nhân quả để làm gì? Quên nó thì thấy gì?</summary>

Nó chặn vị trí i nhìn các token sau i. Quên thì loss huấn luyện đẹp bất thường vì model chép đáp án, còn lúc sinh thì hỏng. **Đào sâu:** viết test phát hiện lỗi này.
</details>
<details><summary><b>11.</b> Kết nối tắt giúp mạng sâu huấn luyện được vì sao?</summary>

Đầu ra là <code>x + f(x)</code> nên đạo hàm có thành phần đơn vị, gradient có đường đi về các lớp đầu. Lớp cũng chỉ cần học phần chênh. **Đào sâu:** pre-norm khác post-norm thế nào?
</details>
<details><summary><b>12.</b> Loss thành NaN sau vài chục bước. Kiểm gì trước?</summary>

Đầu vào và nhãn có NaN hoặc Inf; learning rate; phép <code>log</code> hay chia cho 0 trong loss; norm gradient; tràn số khi dùng độ chính xác hỗn hợp. Thu về một batch nhỏ cố định để tái hiện. **Đào sâu:** clipping che được lỗi nào mà không sửa nó?
</details>
<details><summary><b>13.</b> KV cache là gì và tốn bộ nhớ bao nhiêu?</summary>

Lưu key và value của các token đã xử lý để không tính lại khi sinh. Bộ nhớ là <code>2 × số lớp × số đầu KV × d_head × độ dài × byte</code>; ví dụ 32 lớp, 8 đầu, 128, 8.192 token, 16 bit là 1 GiB mỗi chuỗi. **Đào sâu:** vì sao grouped-query attention giảm được?
</details>
<details><summary><b>14.</b> LoRA làm gì?</summary>

Đóng băng ma trận gốc W, học phần chênh hạng thấp <code>(α/r)·BA</code> với B khởi tạo 0. Ít tham số, tháo rời được. Hạng thấp giới hạn mức thay đổi, và vẫn có thể làm hỏng khả năng cũ. **Đào sâu:** đo việc quên đó bằng cách nào?
</details>
<details><summary><b>15.</b> Khi nào dùng prompt, RAG, fine-tune?</summary>

Thử prompt và ví dụ mẫu trước. Thiếu kiến thức mới hoặc nội bộ thì RAG. Cần hành vi ổn định hay model nhỏ cho việc hẹp thì cân nhắc fine-tune. Chưa có eval thì chưa quyết được. **Đào sâu:** khi nào cần cả RAG và fine-tune?
</details>
<details><summary><b>16.</b> Temperature bằng 0 có bảo đảm đầu ra giống hệt không?</summary>

Không bảo đảm trên dịch vụ thật, do số học dấu phẩy động, cách ghép batch và phiên bản model. Một số API mới cũng không cho chỉnh tham số này. Test nên kiểm tính chất của đầu ra thay vì so chuỗi. **Đào sâu:** bạn ghim những gì để giảm biến động?
</details>
<details><summary><b>17.</b> Vì sao LLM bịa, và giảm thế nào?</summary>

Nó được huấn luyện để viết tiếp hợp lý, không để kiểm chứng; cách chấm thưởng đoán cũng góp phần. Giảm bằng cung cấp nguồn, yêu cầu và **kiểm** trích dẫn, cho phép từ chối, dùng code cho phép đếm và tính. Không loại được hết. **Đào sâu:** trích dẫn đúng id nhưng nội dung không đỡ câu trả lời thì bắt ra sao?
</details>

### Đánh giá và thống kê (8)

<details><summary><b>18.</b> Khoảng tin cậy 95% nghĩa là gì?</summary>

Nếu lặp lại việc lấy mẫu và dựng khoảng nhiều lần theo cùng cách, khoảng 95% số khoảng chứa giá trị thật. Theo cách hiểu tần suất, không được nói "xác suất giá trị thật nằm trong khoảng này là 95%". Nó cũng không bao gồm sai lệch do chọn mẫu. **Đào sâu:** 90/100 có khoảng Wilson bao nhiêu (khoảng 83% đến 94%)?
</details>
<details><summary><b>19.</b> p-value là gì?</summary>

Xác suất thấy kết quả cực đoan ít nhất như đã thấy, **giả sử** H₀ (giả thuyết gốc, ví dụ "hai hệ thống như nhau") là đúng và mô hình thống kê đúng. Nó không phải xác suất H₀ đúng, cũng không đo độ lớn hiệu ứng. **Đào sâu:** mẫu rất lớn thì p nhỏ cho chênh lệch vô nghĩa thế nào?
</details>
<details><summary><b>20.</b> Vì sao so hai hệ thống nên so theo cặp?</summary>

Hai hệ thống trả lời cùng bộ câu, nên xét hiệu trên từng câu sẽ triệt tiêu phần độ khó chung. Dùng bootstrap theo cặp hoặc McNemar cho đúng/sai. **Đào sâu:** McNemar chỉ nhìn những ô nào?
</details>
<details><summary><b>21.</b> Cần bao nhiêu câu để phát hiện cải thiện 3 điểm phần trăm?</summary>

Tùy tỷ lệ câu mà hai hệ thống bất đồng. Với so theo cặp, bất đồng 10%, mức ý nghĩa 5% hai phía và lực 80%, công thức xấp xỉ chuẩn cho khoảng 870 câu. **Đào sâu:** bất đồng tăng thì cỡ mẫu đổi thế nào?
</details>
<details><summary><b>22.</b> 100 ca bảo mật, không ca nào hỏng. Kết luận gì?</summary>

Không kết luận tỷ lệ hỏng bằng 0. Nếu các ca độc lập và đại diện, cận trên 95% một phía vẫn khoảng 3% (quy tắc 3/n). Ca do người viết tay không đại diện cho kẻ tấn công thật. **Đào sâu:** muốn cận trên dưới 0,1% cần bao nhiêu ca?
</details>
<details><summary><b>23.</b> Thử 20 prompt, một cái hơn baseline với p &lt; 0,05. Tin được không?</summary>

Chưa. Nếu không cái nào hơn thật và các phép thử độc lập, xác suất có ít nhất một báo giả khoảng 64%. Hiệu chỉnh nhiều phép so (Bonferroni: 0,05/20), hoặc xác nhận cái được chọn trên tập mới. **Đào sâu:** vì sao chọn trên dev rồi báo cáo trên test giải quyết được?
</details>
<details><summary><b>24.</b> Dùng LLM làm judge thì phải làm gì trước?</summary>

Gắn nhãn người một tập, đo độ nhạy, độ đặc hiệu và mức đồng thuận của judge; xem nó lệch theo độ dài, vị trí hay văn phong không. Ghim model và prompt của judge, kiểm lại khi đổi. **Đào sâu:** hiệu chỉnh tỷ lệ đạt từ độ nhạy và đặc hiệu thế nào?
</details>
<details><summary><b>25.</b> Vì sao test chỉ nên dùng một lần?</summary>

Mỗi quyết định dựa trên test biến nó thành validation, điểm sẽ lạc quan hơn thực tế. Đã dùng để sửa thì cần dữ liệu test mới. **Đào sâu:** khi không lấy được dữ liệu mới, bạn báo cáo thế nào?
</details>

### Hệ thống và backend (6)

<details><summary><b>26.</b> Retry đúng cách gồm gì?</summary>

Chỉ retry lỗi tạm thời (timeout, 429, 5xx), giới hạn số lần, exponential backoff có jitter, tôn trọng <code>Retry-After</code>. Đừng retry nhiều tầng chồng nhau: ba tầng cùng thử 3 lần thành 27 lần gọi. **Đào sâu:** retry một thao tác ghi cần điều kiện gì?
</details>
<details><summary><b>27.</b> Idempotency key là gì?</summary>

Mã do client gửi kèm một thao tác; server thấy mã cũ với cùng nội dung thì trả kết quả cũ thay vì làm lại, khác nội dung thì báo xung đột. Cần lưu bền và khóa theo từng người dùng. **Đào sâu:** hai yêu cầu cùng mã đến đồng thời thì sao?
</details>
<details><summary><b>28.</b> Trong FastAPI, khi nào dùng <code>def</code>, khi nào <code>async def</code>?</summary>

<code>async def</code> chạy trên event loop, chỉ hợp khi mọi việc chờ đều await được. Gọi hàm chặn trong đó làm đứng mọi yêu cầu khác. <code>def</code> được chạy trong threadpool. Việc nặng CPU thì đưa sang tiến trình hoặc worker riêng. **Đào sâu:** threadpool đầy thì triệu chứng gì?
</details>
<details><summary><b>29.</b> Hàng đợi giao "ít nhất một lần" kéo theo điều gì?</summary>

Một việc có thể chạy hai lần, ví dụ worker chết sau khi làm xong nhưng trước khi ghi nhận. Handler phải idempotent; dùng lease và kiểm lượt nhận khi ghi để worker cũ không ghi đè. **Đào sâu:** việc gửi email thì làm idempotent thế nào?
</details>
<details><summary><b>30.</b> 5 yêu cầu mỗi giây, mỗi cái 4 giây. Cần chứa bao nhiêu yêu cầu đồng thời?</summary>

Định luật Little: trung bình 5 × 4 = 20. Thiết kế cần dư cho đỉnh và cho lúc phía sau chậm lại, vì thời gian xử lý tăng thì số đang chờ tăng theo. **Đào sâu:** khi quá tải, từ chối sớm hay xếp hàng vô hạn?
</details>
<details><summary><b>31.</b> Vì sao báo p95 thay vì trung bình? Cần bao nhiêu mẫu?</summary>

Trung bình che đuôi chậm mà người dùng gặp. Quy tắc thô: cần ít nhất khoảng 10 mẫu nằm trên phân vị, tức p95 cần từ khoảng 200 mẫu, p99 từ khoảng 1.000. Với 100 mẫu, p99 gần như chỉ là một điểm. **Đào sâu:** trung bình cộng p95 của hai máy có ra p95 chung không?
</details>

### Bảo mật (4)

<details><summary><b>32.</b> Prompt injection gián tiếp là gì? Chặn thế nào?</summary>

Lệnh độc nằm trong dữ liệu model đọc (tài liệu, web, email). Không có prompt nào chặn chắc chắn, nên giới hạn bằng kiến trúc: quyền tối thiểu, duyệt thao tác ghi, chặn kênh gửi ra ngoài, coi đầu ra là không tin cậy. **Đào sâu:** bộ ba nguy hiểm gồm những gì (dữ liệu riêng tư, nội dung không tin cậy, khả năng gửi ra ngoài)?
</details>
<details><summary><b>33.</b> Thiết kế quyền cho một agent thế nào?</summary>

Chỉ cấp tool cần cho việc, tách đọc và ghi, quyền theo người dùng đang yêu cầu chứ không theo tài khoản dịch vụ rộng, thao tác khó hoàn tác phải người duyệt, có giới hạn số bước và chi phí. **Đào sâu:** người duyệt bấm đồng ý theo thói quen thì sao?
</details>
<details><summary><b>34.</b> RAG nhiều người dùng: phân quyền đặt ở đâu?</summary>

Ở bước truy hồi, lọc trước top-k, theo danh tính xác thực ở server. Không giao cho model việc giấu nội dung. Kiểm cả cache, log, trích dẫn và độ trễ thu hồi quyền. **Đào sâu:** chỉ mục embedding có lộ thông tin không?
</details>
<details><summary><b>35.</b> Bạn lỡ push API key. Làm gì?</summary>

Thu hồi và cấp key mới trước, rồi kiểm log sử dụng, sau đó mới dọn lịch sử git và báo người liên quan. Xóa bằng commit mới không đủ. Thêm quét bí mật để chặn lần sau. **Đào sâu:** dọn lịch sử rồi, vì sao vẫn coi key đã lộ?
</details>

### Hành vi (5)

Đây là khung trả lời. Điền bằng chuyện thật của bạn, kể cả từ đồ án hoặc công việc cũ ngoài AI. Không bịa trải nghiệm.

<details><summary><b>36.</b> Kể một dự án thất bại.</summary>

Khung: bối cảnh và mục tiêu; phần **bạn** chịu trách nhiệm; dấu hiệu bạn thấy muộn; hậu quả; việc bạn đổi sau đó và một lần đã áp dụng. **Đào sâu:** nếu làm lại, quyết định đầu tiên nào khác đi?
</details>
<details><summary><b>37.</b> Kể một lần bất đồng kỹ thuật.</summary>

Khung: hai phương án và điều mỗi bên lo; dữ liệu hay thử nghiệm bạn đưa ra; ai quyết, lý do; bạn làm gì sau khi quyết, nhất là khi thua. **Đào sâu:** bằng chứng nào sẽ làm bạn đổi ý?
</details>
<details><summary><b>38.</b> Nhận yêu cầu mơ hồ, bạn làm gì?</summary>

Khung: người dùng và quyết định; câu hỏi bạn đã hỏi; tiêu chí và điều không làm đã viết ra; chỗ bạn làm thử để hỏi tiếp; kết quả. **Đào sâu:** người yêu cầu không trả lời thì sao?
</details>
<details><summary><b>39.</b> Vì sao chuyển sang AI, và bạn mang theo gì?</summary>

Khung: một vấn đề cụ thể trong nghề cũ khiến bạn quan tâm; việc đã tự làm kèm bằng chứng; hiểu biết miền giúp đặt bài toán và đánh giá; điều còn thiếu và kế hoạch bù. **Đào sâu:** chỗ nào kinh nghiệm cũ có thể làm bạn chủ quan?
</details>
<details><summary><b>40.</b> Giải thích một quyết định kỹ thuật cho người không làm kỹ thuật.</summary>

Khung: nói quyết định họ cần đưa ra; hai lựa chọn với được và mất bằng tiền, thời gian, rủi ro; đề xuất của bạn; điều bạn chưa chắc. **Đào sâu:** họ đòi "chính xác 100%" thì trả lời thế nào?
</details>

## 10. Thực tế nghề

Khi soạn giáo trình (25/12/2026) đã đọc 12 tin tuyển AI Engineer. Đây là **mẫu nhỏ, chọn theo tìm kiếm, nghiêng về senior, không đại diện** cho thị trường. Số đếm bằng tay, có thể lệch một đơn vị, tính cả yêu cầu bắt buộc lẫn ưu tiên. Bảng dưới là trích, không phải mọi kỹ năng đã đếm.

| Kỹ năng được nhắc | Số tin trên 12 | Học ở đâu |
|---|---|---|
| Ứng dụng LLM, prompt, API model | 12 | 05, 07 |
| Đưa lên và vận hành production | 12 | 08 |
| Agent, tool use, MCP | 11 | 07 |
| Python | 9 | 01 |
| Backend và API (8 trên 12 nếu tính cả tích hợp) | 6 | 06 |
| RAG, retrieval | 8 | 07 |
| Làm việc với khách hàng, bên liên quan | 8 | 09, 10 |
| Biến yêu cầu mơ hồ thành tiêu chí | 8 | 03, 09, 10 |
| Eval | 7 | 02, 03, 07 |
| Fine-tuning; monitoring; độ trễ và chi phí; bảo mật (mỗi mục) | 6 | 05, 07, 08 |
| Cloud | 5 | Mới giới thiệu ở 08 |
| Docker, Kubernetes, CI/CD | 5 | 01, 08 (một phần) |
| TypeScript, full-stack | 5 | Không dạy |

Nhiều tin nước ngoài trong mẫu yêu cầu từ 5 năm kinh nghiệm: đó là đích xa, không phải chuẩn đầu vào.

**Khóa không dạy sâu cloud, Kubernetes, TypeScript.** Tự bù sau khi xong đồ án, mỗi lần một thứ:
- **Cloud:** đưa dịch vụ đồ án lên một nhà cung cấp mà nơi bạn muốn làm dùng. Đặt cảnh báo ngân sách trước, rồi làm bí mật, quyền tối thiểu, log, rollback, và xóa tài nguyên khi xong.
- **Kubernetes:** chỉ học khi công việc cần. Bắt đầu bằng cụm chạy tại chỗ, theo tài liệu chính thức.
- **TypeScript:** làm giao diện nhỏ ở chương 09 mục 7.

## 11. Lỗi thường gặp

| Lỗi | Cách sửa |
|---|---|
| Học thuộc đáp án phỏng vấn | Với mỗi câu, tự nêu một ví dụ từ code của mình |
| Vẽ kiến trúc trước khi hỏi yêu cầu | Đi đúng thứ tự mục 3 |
| Ước lượng không ghi giả định | Mỗi số có nguồn hoặc cách đo |
| Đọc nhiều paper, không nhớ gì | Một ghi chú cho mỗi paper, tái lập ít nhất một số |
| Tự xếp mức theo cảm giác | Chỉ tính khi có sản phẩm làm chứng |

## 12. Bài tập

**★ Cơ bản**
1. Tự xếp mức theo mục 1, mỗi trục một bằng chứng hoặc ghi "chưa có".
2. Đọc lượt 1 ba paper đầu, viết năm câu cho mỗi bài.
3. Tính lại mọi phép ước lượng ở mục 4.2 và 5.2 với số tài liệu và số bản vẽ gấp mười.

**★★ Vận dụng**

4. Viết design doc cho đề đồ án, nhờ một người review, ghi cách bạn xử lý từng góp ý.
5. Giải một trong bốn đề ở mục 6 trong 60 phút, có ghi âm, rồi nghe lại.
6. Review bài giải 1 hoặc 2 như review của đồng nghiệp: tìm ba giả định yếu nhất.

**★★★ Thử thách** (chọn ít nhất một bài)

7. Tái lập một con số trong một paper ở bảng mục 8.2, viết ghi chú đến mục 7 của mẫu.
8. Đóng góp một sửa nhỏ cho một dự án mã nguồn mở bạn dùng, theo quy trình của dự án.

## 13. Checklist tự đánh giá mỗi quý

- [ ] Cập nhật ma trận mục 1, kèm bằng chứng mới.
- [ ] Chọn hai trục cho quý sau, mỗi trục một việc có hạn.
- [ ] Trả lời lại 10 câu ngẫu nhiên ở mục 9, ghi câu còn vấp.
- [ ] Xem lại một thiết kế cũ: giả định nào đã sai?
- [ ] Nhờ một người nhận xét về cách bạn viết và trình bày.
- [ ] Kiểm lại giá model, phiên bản thư viện và tài liệu mình đang dựa vào.

## 14. Cổng kiểm tra

Qua dần trong suốt khóa; chốt sau đồ án.

- [ ] Có 2 design doc đã được review (người khác, hoặc theo cách tự học ở mục 7) và đã sửa theo góp ý.
- [ ] Có 6 ghi chú paper theo mẫu.
- [ ] Đã qua 3 buổi phỏng vấn thử, mỗi buổi 45–60 phút: một system design, câu hỏi kỹ thuật, một câu hành vi. Người hỏi ghi điểm yếu; buổi sau phải đỡ hơn ở đúng điểm đó. Không có người hỏi thì ghi âm câu trả lời, hôm sau tự chấm theo đáp án ở mục 9 và khung mục 3; trợ lý AI có thể đóng vai người phỏng vấn, nhưng bạn chấm theo các tiêu chí đó, không lấy lời khen của nó làm điểm.

## 15. Tài liệu chính

- [ML Systems Design booklet](https://huyenchip.com/machine-learning-systems-design/toc.html) ([repo](https://github.com/chiphuyen/machine-learning-systems-design)) (Chip Huyen), miễn phí; tác giả ghi là cũ hơn sách DMLS.
- [DMLS](https://github.com/chiphuyen/dmls-book) và [AI Engineering](https://github.com/chiphuyen/aie-book) (Chip Huyen, 2022 và 2025), sách trả phí; link là repo tóm tắt.
- [Design Docs at Google](https://www.industrialempathy.com/posts/design-docs-at-google/) (Malte Ubl, 2020), [Design docs for ML](https://eugeneyan.com/writing/ml-design-docs/) (Eugene Yan, 2021).
- [What We've Learned From a Year of Building with LLMs](https://applied-llms.org/) (2024), [Patterns for LLM-based Systems](https://eugeneyan.com/writing/llm-patterns/) (2023).
- [How to Read a Paper](http://ccr.sigcomm.org/online/files/p83-keshavA.pdf) (Keshav, 2007).

---
[← 09 Đồ án](09-do-an.md) · [Mục lục](README.md)
