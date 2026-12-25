# Báo cáo eval: `<hệ thống, phiên bản>`

Người viết: `<bạn>` · Ngày: `<ngày>` · Commit: `<hash>`

## 1. Kết luận
*Vì sao cần: người đọc cần quyết định, không cần toàn bộ số.*

`<Phát hành / không phát hành / cần thêm dữ liệu, và một con số chính kèm khoảng tin cậy.>`

## 2. Câu hỏi và ngưỡng
*Vì sao cần: số chỉ có nghĩa khi so với mức đã chốt trước.*

- Câu hỏi eval trả lời: `<...>`
- Ngưỡng chốt ngày `<ngày>`: `<metric, mức>`

## 3. Dữ liệu và cỡ mẫu
*Vì sao cần: người đọc tự đánh giá được độ tin của con số.*

- Nguồn câu hỏi hoặc mẫu: `<...>`
- Cỡ mẫu: `<n>`, từ `<số>` mô hình hoặc tài liệu gốc, chia theo nhóm: `<nhóm: số mẫu>`
- Cách chia dev và test, test đã được nhìn mấy lần: `<...>`
- Ai gắn nhãn, độ đồng thuận (ví dụ Cohen's kappa): `<...>`

## 4. Cách chấm
*Vì sao cần: chấm khác nhau thì số không so được.*

`<Định nghĩa "đúng". Nếu dùng LLM judge: model, prompt, độ nhạy và độ đặc hiệu đo trên nhãn người.>`

## 5. Kết quả so với baseline
*Vì sao cần: khoảng tin cậy cho biết chênh lệch có thể chỉ là nhiễu.*

| Cấu hình | Số đúng trên tổng | Tỷ lệ | Khoảng tin cậy 95% |
|---|---|---|---|
| Baseline | `<k/n>` | `<%>` | `<thấp, cao>` |
| Hệ thống mới | `<k/n>` | `<%>` | `<thấp, cao>` |

## 6. So theo cặp
*Vì sao cần: hai cấu hình chạy trên cùng mẫu, so từng mẫu thì bớt nhiễu hơn so hai tỷ lệ.*

- Mới đúng, cũ sai: `<số>` · Cũ đúng, mới sai: `<số>`
- Hiệu (mới trừ cũ) và khoảng tin cậy bootstrap theo cặp: `<hiệu, thấp, cao>`
- Kết luận: `<khoảng có chứa 0 không, và nghĩa là gì>`

## 7. Lát cắt
*Vì sao cần: điểm trung bình che được một nhóm hỏng nặng.*

| Lát cắt | n | Baseline | Mới | Ghi chú |
|---|---|---|---|---|
| `<loại câu hỏi, dự án, ngôn ngữ>` | `<n>` | `<%>` | `<%>` | `<mẫu quá nhỏ thì nói rõ>` |

## 8. Phân tích lỗi
*Vì sao cần: đây là phần chỉ ra việc làm tiếp theo.*

| Nhóm lỗi | Số mẫu | Ví dụ | Nguyên nhân nghi ngờ | Việc làm |
|---|---|---|---|---|
| `<nhóm>` | `<số>` | `<id mẫu>` | `<...>` | `<...>` |

## 9. An toàn, chi phí, độ trễ
*Vì sao cần: đúng mà đắt, chậm hoặc rò dữ liệu thì vẫn không dùng được.*

- Ca bảo mật: `<số hỏng / số ca>`; 0 ca hỏng không có nghĩa tỷ lệ hỏng bằng 0.
- Chi phí mỗi yêu cầu: `<...>` · p50 và p95 độ trễ: `<...>`

## 10. Giới hạn
*Vì sao cần: nói trước điều con số KHÔNG chứng minh được.*

`<Dữ liệu giả lập, mẫu nhỏ, judge chưa hiệu chỉnh, nhóm chưa được thử...>`

## 11. Tái lập
*Vì sao cần: số không chạy lại được thì không phải bằng chứng.*

```bash
<lệnh chạy, phiên bản thư viện, seed, nơi lấy dữ liệu>
```
