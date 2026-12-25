# Postmortem: `<sự cố, một câu>`

Ngày xảy ra: `<ngày>` · Người viết: `<bạn>` · Trạng thái: `<nháp / đã chốt>`

Không đổ lỗi cá nhân. Câu hỏi đúng là "hệ thống đã cho phép chuyện này xảy ra thế nào".

## 1. Tóm tắt
*Vì sao cần: người không dự vẫn nắm được trong một phút.*

`<Chuyện gì xảy ra, ai bị ảnh hưởng, kéo dài bao lâu, đã hết chưa.>`

## 2. Ảnh hưởng
*Vì sao cần: quyết định mức ưu tiên của việc sửa.*

- Số người dùng hoặc yêu cầu bị ảnh hưởng: `<...>`
- Kết quả sai, dữ liệu lộ, tiền tốn thêm: `<...>`
- Ngân sách lỗi đã dùng: `<...>`

## 3. Dòng thời gian
*Vì sao cần: thấy chỗ chậm giữa các bước.*

| Thời điểm | Sự kiện hoặc hành động | Nguồn |
|---|---|---|
| `<giờ>` | `<thay đổi được phát hành>` | `<log, commit>` |
| `<giờ>` | `<phát hiện>` | `<cảnh báo hay người dùng báo>` |
| `<giờ>` | `<giảm thiểu: rollback, tắt tính năng>` | `<...>` |
| `<giờ>` | `<khôi phục hoàn toàn>` | `<...>` |

## 4. Phát hiện
*Vì sao cần: nếu người dùng báo trước hệ thống thì giám sát đang thiếu.*

`<Ai hoặc cái gì phát hiện, mất bao lâu, cảnh báo nào đáng lẽ phải kêu.>`

## 5. Nguyên nhân
*Vì sao cần: sửa triệu chứng thì sự cố quay lại.*

- Nguyên nhân trực tiếp: `<...>`
- Vì sao nó lọt qua test, eval, review: `<hỏi "vì sao" nhiều lần>`
- Yếu tố góp phần: `<...>`

## 6. Điều đã làm tốt và điều may mắn
*Vì sao cần: giữ cái tốt, và không dựa vào may mắn lần sau.*

- Tốt: `<...>`
- May: `<...>`

## 7. Việc cần làm
*Vì sao cần: không có chủ và hạn thì sẽ không ai làm.*

| Việc | Loại (ngăn chặn, phát hiện, giảm nhẹ) | Người làm | Hạn | Kiểm bằng gì |
|---|---|---|---|---|
| `<việc>` | `<loại>` | `<ai>` | `<ngày>` | `<test, cảnh báo, diễn tập>` |

Ít nhất một việc phải là **test hoặc ca eval mới** tái hiện đúng sự cố này.

## 8. Bài học
*Vì sao cần: người khác dùng được mà không phải trải qua.*

`<Một đến ba câu áp dụng được cho hệ thống khác.>`
