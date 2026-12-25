# Model card: `<tên model hoặc hệ thống>`

Phiên bản: `<v...>` · Ngày: `<ngày>` · Người chịu trách nhiệm: `<bạn>`

Ghi cho người sẽ **dùng** model. Với hệ thống gọi API, mô tả cả model nền, prompt và dữ liệu truy hồi.

## 1. Model làm gì
*Vì sao cần: tránh dùng sai việc.*

- Đầu vào: `<...>` · Đầu ra: `<...>`
- Loại: `<luật / model tự train / API của nhà cung cấp + tên model đã ghim>`
- Phiên bản prompt hoặc tham số: `<...>`

## 2. Dùng và không dùng cho việc gì
*Vì sao cần: giới hạn phạm vi trước khi người khác đoán.*

- Dùng cho: `<...>`
- KHÔNG dùng cho: `<...>`
- Người phải kiểm lại kết quả khi nào: `<...>`

## 3. Nguồn và giấy phép dữ liệu
*Vì sao cần: giấy phép quyết định ai được dùng model và để làm gì.*

| Bộ dữ liệu | Nguồn | Giấy phép | Dùng để | Ghi công |
|---|---|---|---|---|
| `<tên>` | `<link>` | `<giấy phép, ngày kiểm>` | `<train / dev / test / truy hồi>` | `<câu ghi công>` |

Nếu giấy phép cấm thương mại, ghi ngay ở đầu file.

## 4. Cách xử lý dữ liệu
*Vì sao cần: người khác tái lập và phát hiện được rò rỉ.*

- Lọc, làm sạch, loại bỏ: `<...>`
- Cách chia: `<...>`
- Dữ liệu cá nhân hoặc bí mật: `<có hay không, đã che thế nào>`

## 5. Kết quả đánh giá
*Vì sao cần: kỳ vọng đúng mức.*

| Metric | Toàn bộ | Lát cắt yếu nhất | n |
|---|---|---|---|
| `<metric>` | `<số, khoảng tin cậy>` | `<lát, số>` | `<n>` |

Báo cáo đầy đủ: `<đường dẫn tới eval report>`.

## 6. Giới hạn và rủi ro đã biết
*Vì sao cần: người dùng tự phòng được.*

- `<Trường hợp model hay sai, kèm ví dụ>`
- `<Nhóm dữ liệu chưa được thử>`
- `<Cách bị lạm dụng, ví dụ tiêm lệnh qua tài liệu>`

## 7. Vận hành
*Vì sao cần: biết gọi ai và quay lại đâu khi hỏng.*

- Giám sát: `<metric, ngưỡng cảnh báo>`
- Rollback: `<cách làm, phiên bản ổn định trước đó>`
- Liên hệ khi có sự cố: `<vai trò>`
- Ngày xem lại model card: `<ngày>`
