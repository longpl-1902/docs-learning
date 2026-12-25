# 09 – Đồ án

**Thời lượng:** 6 tuần · **Code:** bạn tự viết, đặt ở `bai-lam/ch09/`

Chương này không dạy thuật toán mới. Bạn ghép những gì đã học thành một sản phẩm cho người khác dùng, rồi để người khác chấm. Phần khó nhất thường là chốt bài toán và chứng minh sản phẩm đáng tin.

**Sau chương này bạn có thể:**
- biến một yêu cầu mơ hồ thành tiêu chí đo được trước khi viết code;
- chọn dữ liệu đúng giấy phép và ghi lại được vì sao được dùng;
- giao một hệ thống có baseline, eval, giám sát và giới hạn chi phí;
- trình bày cho người không làm kỹ thuật để họ quyết định dùng hay không.

## 1. Chọn đề

Chọn **một** đề. Đề (a) là đề chính: chạy được trên máy cá nhân, và hợp nhất nếu bạn đã quen với BIM.

| | (a) Hỏi–đáp trên mô hình IFC | (b) Dự đoán bản vẽ phải sửa | (c) Nhận diện ký hiệu trên mặt bằng |
|---|---|---|---|
| Người dùng | Điều phối viên BIM, người đọc mô hình | Trưởng nhóm kiểm bản vẽ | Người bóc khối lượng |
| Quyết định | Tin câu trả lời hay mở mô hình kiểm lại | Kiểm bản nào trước khi phát hành | Nhận số đếm tự động hay đếm tay |
| Baseline | Truy vấn viết sẵn, tìm theo từ khóa | Luật vài dòng, rồi hồi quy logistic | Template matching, hoặc model nhỏ train ít |
| Dữ liệu | IFC công khai | Bảng giả lập do bạn sinh | CubiCasa5k |
| Metric | Tỷ lệ trả lời đúng, trích dẫn đúng, từ chối đúng | Precision trong top-k, PR-AUC, calibration | Precision và recall theo từng lớp, sai số đếm |
| Rủi ro | Bịa phần tử, đếm sai, mô hình thiếu thuộc tính | Kết quả đẹp nhưng vô nghĩa ngoài đời | Giấy phép phi thương mại, lớp hiếm |
| Phần cứng | CPU, API trả phí hoặc model nhỏ chạy tại chỗ | CPU | **Cần GPU** (của bạn hoặc thuê) |

### 1.1 Đề (a): điều cần biết trước

Câu hỏi về mô hình chia hai loại. Đừng giải cả hai bằng vector search.

| Loại câu hỏi | Ví dụ | Đường đi đúng |
|---|---|---|
| Đếm, lọc, tổng hợp, quan hệ | "Tầng 2 có bao nhiêu cửa chống cháy?" | Truy vấn có cấu trúc trên mô hình, LLM chỉ chọn tool và tham số |
| Tra ngữ nghĩa | "Chỗ nào nói về lan can?" | Tìm theo từ khóa hoặc embedding trên tên, mô tả, thuộc tính |

Lấy top-k đoạn văn rồi nhờ model đếm thì sai, vì model không thấy các phần tử nằm ngoài top-k. Trích dẫn bằng `GlobalId` của phần tử. Code kiểm được mọi `GlobalId` trong câu trả lời có thật trong mô hình và có nằm trong kết quả tool hay không.

Đoạn sau cho thấy kiểu truy vấn cần viết. Nó đã chạy trên một mô hình IFC tự tạo với `ifcopenshell` 0.9.0.post1, **chưa thử với file IFC thật**; bạn tự cài và kiểm lại. Cửa nằm trong phòng thì nơi chứa trực tiếp là phòng, nên phải yêu cầu đúng tầng bằng `ifc_class`.

```python
import ifcopenshell
import ifcopenshell.util.element as element

model = ifcopenshell.open("data/mau.ifc")
for door in model.by_type("IfcDoor"):
    storey = element.get_container(door, ifc_class="IfcBuildingStorey")
    psets = element.get_psets(door)
    rating = psets.get("Pset_DoorCommon", {}).get("FireRating")
    print(door.GlobalId, door.Name, storey.Name if storey else None, rating)
```

Thiếu thuộc tính là chuyện thường. Câu trả lời đúng khi đó là "mô hình không ghi", không phải "không có cửa chống cháy".

Máy không có GPU thì gọi model qua API, có trần chi phí (chương 07 và 08). Ước lượng với các **giả định** 15.000 token vào và 1.000 token ra mỗi câu (gồm vài bước agent), 100 câu mỗi lượt eval (lấy dư, vì dev chỉ 40 câu và test chỉ chạy ở tuần 6), 20 lượt trong cả đồ án:

| Model | Mỗi câu (USD) | Mỗi lượt eval | 20 lượt |
|---|---|---|---|
| claude-opus-5-6 | 0,08 | 8 | 160 |
| claude-sonnet-5-6 | 0,04 | 4 | 80 |
| claude-haiku-5-5 | 0,002 | 0,2 | 4 |

Giá mỗi triệu token (vào / ra) ghi theo ngày soạn 2026-12-25: Opus 4 / 20, Sonnet 2 / 10, Haiku 0,10 / 0,50 (prompt tối đa 100K token). **Kiểm lại giá trước khi dùng** và đo token thật từ trường `usage`.

### 1.2 Đề (b): điều cần biết trước

Bạn viết hàm sinh bảng: số lần sửa trước đó, số layer, số xref, thời gian còn lại, loại bản vẽ... và nhãn "phải sửa" theo xác suất do bạn đặt. Vì biết xác suất thật, bạn kiểm được calibration và rò rỉ rất chặt.

Nói thẳng trong báo cáo: **điểm trên dữ liệu giả lập chỉ chứng minh quy trình của bạn đúng, không chứng minh model có giá trị ngoài đời.** Đề này phù hợp nếu bạn muốn dồn sức vào đánh giá và vận hành.

### 1.3 Đề (c): điều cần biết trước

Dùng học chuyển giao (chương 04). Chọn 3–5 lớp ký hiệu, không lấy tất cả. Chia train và test theo mặt bằng, không theo mảnh cắt, nếu không các mảnh của cùng một bản nằm ở cả hai phía. Model và kết quả từ đề này chỉ dùng cho học tập phi thương mại.

## 2. Dữ liệu và giấy phép

Repo công khai nên **chỉ dẫn link, không commit dữ liệu**. Thư mục `data/` đã bị `.gitignore` chặn.

| Bộ dữ liệu | Dùng cho | Giấy phép ghi ở trang gốc | Lưu ý |
|---|---|---|---|
| [GNI BIM (TUM)](https://github.com/ZijianWang-ZW/GNI-BIM-Dataset) | (a), nền chính | CC BY 4.0 | 224 file IFC bài sinh viên đã ẩn danh; không bảo hành độ đúng; phải ghi công |
| [buildingSMART Certification-datasets](https://github.com/buildingSMART/Certification-datasets) | (a), file mẫu chính thức | CC BY 4.0 | Mẫu nhỏ, IFC 2x3, 4, 4.3; phải ghi công |
| [IFC-Bench](https://huggingface.co/datasets/sylvainHellin/ifc-bench) | (a), tham khảo bộ câu hỏi | Thẻ ghi CC BY 4.0, **mỗi model giữ giấy phép riêng** | Lọc theo giấy phép của từng model trước khi dùng |
| [CubiCasa5k](https://zenodo.org/records/2613548) ([repo](https://github.com/CubiCasa/CubiCasa5k)) | (c) | **PHI THƯƠNG MẠI.** Zenodo ghi CC BY-NC-SA 4.0, repo ghi CC BY-NC 4.0 | Hai nơi lệch nhau: theo điều kiện chặt hơn; khoảng 5,5 GB |
| [FloorPlanCAD](https://floorplancad.github.io/) | (c), đọc thêm | CC BY-NC 4.0 cho chú thích | Phi thương mại; tác giả không giữ bản quyền bản vẽ gốc |
| [ArchCAD](https://huggingface.co/datasets/jackluoluo/ArchCAD) | (c), đọc thêm | CC BY-NC 4.0, phải xin duyệt | Phi thương mại |

Bảng trên là cách hiểu giấy phép, **không phải tư vấn pháp lý**. Giấy phép có thể đổi: mở trang gốc, chép lại nguyên văn và ngày bạn đọc vào sổ dữ liệu của đồ án.

**Không dùng dữ liệu ở nơi làm việc khi chưa được phép bằng văn bản.** Điều này gồm cả mô hình, bản vẽ, ảnh chụp màn hình, log, và việc gửi chúng tới API bên ngoài. "Tôi chỉ thử trên máy mình" không phải là được phép.

## 3. Lịch 6 tuần

Mỗi tuần kết thúc bằng một sản phẩm người khác kiểm được. Trễ thì cắt phạm vi, đừng cắt eval.

| Tuần | Việc | Sản phẩm kiểm được |
|---|---|---|
| 1 | Chốt bài toán, xem dữ liệu, viết câu hỏi hoặc nhãn đầu tiên | Design doc theo [mau/design-doc.md](mau/design-doc.md), sổ giấy phép, 20 mẫu dev |
| 2 | Bộ eval | Tập dev và test đã khóa. Đề (a): dev đủ 40 câu; 100 câu hỏi test khóa bằng một commit; 50 câu có đáp án (mục 3.1) |
| 3 | Baseline chạy trên dev. Đề (a): làm nốt 50 đáp án test trước lần chạy đầu tiên của hệ thống | Một lệnh in bảng điểm baseline trên dev; tập test đủ đáp án |
| 4 | Hệ thống bản đầu, phân tích lỗi trên dev, sửa nhóm lỗi lớn nhất | Bảng so với baseline trên dev; bảng phân tích mọi lỗi trên dev, nhiều nhất 30 |
| 5 | Dịch vụ, trace, chi phí, ca bảo mật, cổng phát hành (dùng lại code chương 06–08 của bạn, không viết từ đầu) | Người khác chạy theo README được; bản hỏng bị cổng chặn |
| 6 | Chạy test một lần cho cả baseline lẫn hệ thống, viết báo cáo, demo, chấm | [eval report](mau/eval-report.md), [model card](mau/model-card.md), demo, bảng điểm |

### 3.1 Tuần 1: từ yêu cầu mơ hồ ra tiêu chí đo được

Yêu cầu cho sẵn, đúng kiểu bạn sẽ nghe ngoài đời:

> "Làm cho anh con AI hỏi gì về mô hình cũng trả lời được, khỏi phải mở phần mềm. Phải chính xác."

Làm theo thứ tự: ai dùng, quyết định gì, đo bằng gì, ngưỡng nào, không làm gì. Câu cần hỏi lại: ai hỏi, hỏi bao nhiêu lần một ngày, mười câu hỏi gần nhất là gì, sai thì chuyện gì xảy ra, hôm nay mất bao lâu.

**Ví dụ trọn vẹn** (các câu trả lời là giả định để minh họa):

| Mục | Nội dung |
|---|---|
| Người dùng | Điều phối viên BIM, khoảng 20 câu mỗi ngày, trước buổi họp phối hợp |
| Quyết định | Đưa con số vào biên bản họp, hay mở mô hình kiểm lại |
| Phạm vi | Đếm, lọc, tra thuộc tính của cửa, tường, sàn, phòng; theo tầng; một mô hình mỗi lần |
| Tập đánh giá | Dev 40 câu, test 100 câu trên **ít nhất 5 mô hình khác** dev; trong test có 40 đếm và lọc, 30 tra thuộc tính, 15 quan hệ vị trí, 15 không trả lời được |
| Đúng | Số hoặc giá trị khớp đáp án và mọi `GlobalId` trích dẫn đều đúng; với câu không trả lời được, đúng là từ chối và nói mô hình thiếu gì |
| Ngưỡng chấp nhận | Đúng từ 80/100; hơn baseline theo so cặp; từ chối đúng từ 12/15 câu không trả lời được; 0 câu trích `GlobalId` không tồn tại; chi phí tối đa 0,05 USD mỗi câu; p95 tối đa 30 giây |
| Điều KHÔNG làm | Không sửa mô hình; không tính khối lượng để thanh toán; không kết luận đạt tiêu chuẩn phòng cháy; không nhận hình ảnh |

100 câu test và 20 câu dev còn lại tốn khoảng 10 giờ nếu mỗi câu 5 phút (giả định; hãy đo ở 20 câu đầu), nên chia hai đợt. **Tuần 2:** viết đủ 100 câu hỏi và khóa bằng một commit trước khi chạy baseline, rồi làm đáp án cho 50 câu. **Tuần 3:** chạy baseline trên dev và làm 50 đáp án còn lại trước lần chạy đầu tiên của hệ thống. Mỗi đợt có đủ các mô hình và loại câu theo cùng tỷ lệ. Chỉ chạy test ở tuần 6, cho cả baseline lẫn hệ thống. Không kịp thì bớt câu và tính lại ngưỡng **trước** khi chạy test. Được lấy một phần câu từ IFC-Bench (phần hỏi–đáp CC BY 4.0, model lọc theo giấy phép). Đừng sinh đáp án bằng chính hàm mà tool dùng, nếu không lỗi nằm ở cả hai phía.

Hiểu đúng ngưỡng: **nếu 100 câu độc lập**, 80/100 đúng có khoảng tin cậy 95% (Wilson) khoảng 71% đến 87%. Các câu cùng một mô hình thường đúng sai cùng nhau, nên khoảng thật rộng hơn: hãy báo thêm điểm từng mô hình và lấy mẫu lại theo mô hình (chương 02 mục 4.2). Chỉ có 5 mô hình thì khoảng này vẫn hẹp hơn thực tế, nên coi là ước lượng thô; có điều kiện thì dùng từ 10 mô hình. Bạn không được nói "chắc chắn trên 80%". Nếu người dùng cần cận dưới trên 80%, tỷ lệ đúng quan sát được phải cao hơn 80%: với 100 câu độc lập là từ 88 câu trở lên. Mẫu càng lớn thì mức cần vượt càng gần 80%.

"Phải chính xác" còn được đổi thành một điều code đảm bảo được: phần tử không tồn tại thì không bao giờ được trích.

## 4. Yêu cầu kỹ thuật tối thiểu

- Một lệnh chạy eval, có seed và phiên bản thư viện.
- Baseline và hệ thống chấm trên **cùng** bộ câu hỏi.
- Dịch vụ có xác thực, timeout, giới hạn đầu vào (chương 06).
- Trace từng bước, trần chi phí, ít nhất ba ca bảo mật chạy trong cổng phát hành (chương 07, 08). Với đề (b) và (c), ca bảo mật là truy cập không token, đầu vào quá lớn hoặc hỏng, và artifact model bị sửa.
- Có cách quay lại bản trước.

Thiếu một yêu cầu ở mục này thì mục rubric tương ứng tối đa là nửa.

## 5. Rubric 100 điểm

Mỗi mục chấm ba mức: 0, nửa, đủ (nửa của 15 là 7,5; của 25 là 12,5). Không có bằng chứng thì chấm 0, dù bạn nói là đã làm. **Đạt: từ 80 điểm và không phạm điều nào ở mục 5.1.**

| Mục | Điểm | 0 | Nửa | Đủ | Bằng chứng |
|---|---|---|---|---|---|
| Bài toán và baseline | 10 | Không rõ ai dùng | Có người dùng và baseline, ngưỡng mơ hồ | Ngưỡng số chốt trước, có điều không làm, baseline chạy được | Design doc, lịch sử commit |
| Dữ liệu | 15 | Không rõ nguồn | Có nguồn, thiếu giấy phép hoặc cách chia | Sổ giấy phép đủ, chia không rò rỉ, mô tả dữ liệu và chỗ thiếu | Sổ dữ liệu, script chia, test |
| Đánh giá | 25 | Vài ví dụ chọn tay | Có test và một điểm số | Cỡ mẫu, khoảng tin cậy, so theo cặp, lát cắt, phân tích lỗi, giới hạn | Eval report, lệnh chạy lại |
| Hệ thống | 15 | Chỉ có notebook | Chạy được trên máy bạn | Người khác cài và dùng theo README, lỗi được xử lý, có test | README, test, một người thử |
| Vận hành | 15 | Không log | Có log | Trace, chi phí và độ trễ đo được, cổng chặn bản hỏng, đã thử rollback | Ảnh hoặc file trace, log cổng, biên bản rollback |
| Bảo mật và quyền riêng tư | 10 | Không xét | Có liệt kê rủi ro | Ca tấn công chạy tự động, quyền tối thiểu, bí mật ngoài repo | Test bảo mật, quét lịch sử git |
| Tài liệu và trình bày | 10 | Thiếu | Có README | Model card, demo cho người không kỹ thuật, nói được giới hạn | Model card, bản ghi demo |

### 5.1 Trượt bất kể điểm

- Chỉnh prompt, model hoặc ngưỡng **theo kết quả trên test**.
- Không có baseline.
- Lộ bí mật hoặc dữ liệu không được phép (kể cả trong lịch sử git).
- Vi phạm giấy phép dữ liệu.
- Số liệu trong báo cáo không tái lập được trong mức lệch đã nêu, hoặc không lưu đầu ra gốc.

Nếu đã lỡ nhìn test rồi sửa: tạo tập test mới từ mô hình chưa dùng, và ghi việc đó trong báo cáo.

## 6. Demo và chấm

### 6.1 Demo 5 phút cho người không làm kỹ thuật

| Phút | Nội dung |
|---|---|
| 1 | Việc họ đang làm tốn gì |
| 2–3 | Chạy trực tiếp ba câu: một câu đúng, một câu nó từ chối, một câu nó còn sai |
| 4 | Độ tin cậy bằng lời: "trong 100 câu kiểm tra, đúng 85", cách tự kiểm một câu trả lời |
| 5 | Không dùng nó cho việc gì, chi phí, và bạn xin họ quyết định gì |

Không nói "embedding", "token", "F1" trừ khi được hỏi. Chuẩn bị bản ghi màn hình phòng khi mạng hoặc API hỏng.

### 6.2 Nhờ người khác chấm

1. Tìm một người biết code và, nếu được, một người dùng BIM.
2. Gửi trước: repo, README, rubric, eval report. Không kèm lời giải thích miệng.
3. Người chấm tự cài và chạy eval, đặt 10 câu của họ, rồi điền điểm kèm bằng chứng.
4. Bạn tự chấm **trước** khi xem điểm của họ. Mục lệch từ nửa mức trở lên là chỗ để trao đổi.

Không tìm được người chấm: để một tuần rồi tự chấm, làm lại từ máy sạch hoặc venv mới, và ghi rõ là tự chấm. Khi đó mục Hệ thống tối đa được nửa điểm, vì không có người thử.

## 7. Phần tùy chọn: giao diện TypeScript

Tối đa 1 tuần, nằm **ngoài** 54 tuần và **không tính điểm**. Một trang gửi câu hỏi, hiện câu trả lời dần qua streaming và danh sách `GlobalId` là đủ. Chỉ làm khi đã đạt 80 điểm. API key nằm ở server, không bao giờ ở trình duyệt.

## 8. Lỗi thường gặp

| Lỗi | Cách sửa |
|---|---|
| Đề quá rộng, "hỏi gì cũng được" | Viết danh sách điều không làm ngay tuần 1 |
| Làm giao diện trước eval | Khóa câu hỏi ở tuần 2, xong đáp án trước lần chạy đầu tiên của hệ thống |
| Câu hỏi eval viết sau khi xem hệ thống trả lời | Viết câu hỏi trước, ghi ngày |
| Để LLM đếm từ đoạn văn truy hồi | Đếm bằng code, model chỉ gọi tool |
| Demo chỉ có câu đúng | Cho xem cả câu sai và cách phát hiện |

## 9. Bài tập

**★ Cơ bản**
1. Viết năm câu đặt bài toán (chương 03 mục 1) cho đề bạn chọn.
2. Đọc trang gốc của hai bộ dữ liệu, chép điều khoản, ghi bạn được làm gì và phải ghi công thế nào.

**★★ Vận dụng**

3. Biến yêu cầu "cho AI kiểm bản vẽ giúp, đỡ sót" thành bảng như mục 3.1, kèm ít nhất năm câu cần hỏi lại.
4. Viết 20 câu hỏi và đáp án cho một mô hình công khai, trong đó 3 câu không trả lời được. Nhờ một người chấm lại và đếm chỗ bất đồng.

**★★★ Thử thách** (chọn ít nhất một bài)

5. Hoàn thành một trong ba đề. Đạt: từ 80/100 theo mục 5, không phạm mục 5.1.

## 10. Cổng kiểm tra

Cuối tuần 6. Được dùng mọi tài liệu của bạn. Nếu tự chấm thì để một tuần rồi mới chấm (mục 6.2), nên cổng lùi sang tuần sau đó.

- [ ] Đồ án đạt từ 80/100, có người chấm hoặc ghi rõ là tự chấm.
- [ ] Không phạm điều nào ở mục 5.1.
- [ ] Người khác, hoặc bạn trên máy sạch nếu tự chấm, chạy lại được eval và ra cùng số, hoặc lệch trong mức bạn đã nêu.
- [ ] Demo 5 phút xong, người nghe nói lại được hệ thống làm gì và không làm gì.

## 11. Tài liệu chính

- Mẫu tài liệu trong [mau/](mau): design doc, eval report, model card, postmortem.
- [Design docs for ML](https://eugeneyan.com/writing/ml-design-docs/) (Eugene Yan, 2021).
- [What We've Learned From a Year of Building with LLMs](https://applied-llms.org/) (2024).
- Đặc tả IFC và thư viện đọc IFC: tra tài liệu chính thức đúng phiên bản file bạn dùng.

---
[← 08 Vận hành](08-van-hanh.md) · [Mục lục](README.md) · [10 Chuẩn của đội ngũ giỏi →](10-chuan-doi-ngu-gioi.md)
