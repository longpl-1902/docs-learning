nhom: chung
# Quy ước layer

## Cách đặt tên layer
Tên layer viết theo mẫu bộ môn, nhóm đối tượng, trạng thái. Ví dụ KT-TUONG-MOI là tường xây mới của kiến trúc, KC-COT-GIU là cột hiện trạng được giữ lại. Hậu tố PHA dùng cho phần sẽ tháo dỡ. Không vẽ trên layer 0, trừ khi đang dựng block.

## Màu và nét
Màu và độ dày nét gán theo layer, không gán riêng cho từng đối tượng. Đối tượng phải để ByLayer. Nét cắt dùng bề rộng 0,50 mm, nét thấy 0,25 mm, đường kích thước và ghi chú 0,18 mm. Bảng màu in được lưu cùng file mẫu của công trình.

## Layer không in
Các đường dựng hình, khung nhìn và ghi chú nội bộ đặt trên layer bắt đầu bằng chữ XX. Những layer này bị tắt chế độ in ngay trong file mẫu. Khi thấy đường phụ xuất hiện trên bản giấy, hãy kiểm tra xem đối tượng có bị vẽ nhầm sang layer khác hay không.

## Dọn layer thừa
Trước khi gửi bản vẽ, chạy lệnh PURGE để xóa layer, block và kiểu chữ không dùng. File nhận từ đơn vị ngoài thường mang theo hàng trăm layer rác; hãy chuyển đổi chúng về layer chuẩn bằng bảng ánh xạ thay vì xóa tay từng cái.
