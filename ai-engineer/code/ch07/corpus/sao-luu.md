nhom: chung
# Sao lưu dữ liệu

## Lịch sao lưu
Máy chủ dự án được sao lưu tăng dần mỗi đêm lúc 23 giờ và sao lưu toàn bộ vào chủ nhật. Bản hằng đêm giữ 30 ngày, bản hằng tuần giữ sáu tháng. Dữ liệu trên ổ đĩa riêng của máy trạm không nằm trong lịch này.

## Nơi cất bản sao
Theo nguyên tắc ba hai một: ba bản, trên hai loại thiết bị, có một bản đặt ngoài văn phòng. Bản ngoài văn phòng được mã hóa trước khi đẩy lên kho lưu trữ đám mây.

## Khôi phục file
Cần lấy lại file bị xóa hoặc hỏng, gửi phiếu cho tổ hạ tầng gồm đường dẫn thư mục, tên file và thời điểm còn nguyên. File được khôi phục vào một thư mục tạm để người yêu cầu đối chiếu, không chép thẳng đè lên chỗ cũ.

## Diễn tập phục hồi
Mỗi quý, tổ hạ tầng chọn ngẫu nhiên một công trình và dựng lại từ bản sao trên máy trống. Bản sao chưa từng khôi phục thử thì chưa được coi là dùng được. Kết quả diễn tập ghi vào sổ kèm thời gian hoàn tất.
