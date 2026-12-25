nhom: chung
# Xuất file IFC

## Phiên bản và thiết lập
Công trình dùng IFC4 làm định dạng trao đổi. Chỉ dùng IFC2x3 khi đơn vị nhận xác nhận phần mềm của họ không đọc được IFC4. Bộ thiết lập xuất được lưu thành file cấu hình chung; mọi người nạp file đó, không tự tích chọn lại từng ô.

## Ánh xạ loại đối tượng
Mỗi nhóm đối tượng phải được ánh xạ sang lớp IFC tương ứng: tường thành IfcWall, dầm thành IfcBeam, ống gió thành IfcDuctSegment. Đối tượng rơi vào IfcBuildingElementProxy là dấu hiệu ánh xạ thiếu. Hãy rà danh sách proxy sau mỗi lần xuất và sửa bảng ánh xạ.

## Kiểm tra sau khi xuất
Mở file IFC bằng một phần mềm xem độc lập, không dùng chính công cụ đã tạo ra nó. So số tầng, cao độ tầng và số cấu kiện chính với mô hình gốc. Xoay mô hình để tìm đối tượng bay lơ lửng hoặc nằm xa công trình.

## Giảm dung lượng
Lọc bỏ đồ nội thất rời, cây xanh và lưới phụ nếu bên nhận không cần. Xuất theo từng khối nhà thay vì cả công trường. File vượt 300 MB phải tách ra trước khi tải lên thư mục chia sẻ.
