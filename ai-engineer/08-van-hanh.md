# 08 – Vận hành

**Thời lượng:** 5 tuần · **Code:** [`code/ch08`](code/ch08)

*Một tình huống giả định.* Nhóm bạn đưa lên một model đoán bản vẽ nào sẽ phải sửa lại. Test qua, accuracy trên tập test đẹp, demo ổn. Hai tháng sau, người duyệt bản vẽ bảo: "Máy đoán toàn trật, chúng tôi bỏ qua nó rồi." Bạn mở hệ thống: không có lỗi nào, server vẫn chạy, `/healthz` trả 200. Không ai biết nó sai từ bao giờ, bản model nào đang chạy, hay quay về bản cũ bằng cách nào.

Không có gì **sập** cả, nên không có gì báo cho bạn. Chương này là những thứ phải có để chuyện đó được phát hiện sớm và sửa được: biết đang chạy bản nào, chặn bản xấu trước khi lên, nhìn thấy dữ liệu và chất lượng đổi, và lùi lại được.

Bài toán dùng suốt chương là bài trên, với 5 đặc trưng số. Dữ liệu là **giả lập**: ta tự sinh nên biết xác suất thật, điều mà ngoài đời không có.

**Sau chương này bạn có thể:**
- đăng ký, phát hành và rollback model sau một cổng chất lượng và bảo mật;
- phát hiện dữ liệu lệch, và biết phép phát hiện đó **không** thấy gì;
- đọc trace của một lượt agent, đo độ trễ và chi phí;
- đặt SLO, cảnh báo theo ngân sách lỗi, xử lý sự cố và viết postmortem.

Mọi lệnh chạy từ thư mục khóa, sau khi đã `pip install -r requirements.txt`.

## 1. Vì sao model tốt vẫn hỏng khi chạy thật

Code thường sai thì ném lỗi. Model sai thì vẫn trả về một con số trông bình thường.

| Cái gì đổi | Ví dụ | Cái gì thấy được |
|---|---|---|
| Đầu vào lệch | Dự án mới có bản vẽ phức tạp hơn hẳn | So phân phối (mục 5) |
| Quan hệ giữa đầu vào và kết quả đổi | Quy trình duyệt mới, loại bản vẽ trước hay bị trả lại nay được qua | Chỉ nhãn thật (mục 5) |
| Đường dữ liệu hỏng | Một cột bỗng rỗng, đổi đơn vị | Đếm tỷ lệ thiếu, kiểm khoảng giá trị |
| Thứ xung quanh đổi | Nâng thư viện, đổi prompt, nhà cung cấp đổi model | Ghim phiên bản và cổng (mục 3, 10) |

[`train_model.py`](code/ch08/train_model.py) tạo model mẫu:

```text
Dữ liệu GIẢ LẬP: train 4000, test 2000, tỷ lệ phải sửa 0.373
accuracy=0.7630  roc_auc=0.8311  brier=0.1599
mốc so sánh: đoán theo xác suất thật accuracy=0.7645, luôn đoán 'không sửa' accuracy=0.6270
```

Accuracy 0,763 gần mốc 0,7645 của luật dùng chính xác suất thật trên cùng tập test. Model này **tốt**. Phần còn lại của chương nói về việc giữ cho nó tốt.

## 2. Đăng ký model, promote, rollback

**Thiếu nó thì hỏng thế nào:** file model bị chép đè, không ai biết bản đang chạy được train từ đâu, và muốn quay về thì bản cũ đã mất.

**Registry** là kho model có đánh số. [`registry.py`](code/ch08/registry.py) làm bản tối giản trên đĩa:

- `register` lưu một phiên bản mới (`v0001`, `v0002`…), kèm `info.json`: sha256, metric, phiên bản scikit-learn, danh sách đặc trưng. Bản mới chưa phục vụ.
- `promote` đưa một phiên bản lên. `current.json` được ghi qua file tạm rồi `os.replace`, nên người đọc thấy bản cũ hoặc bản mới, không thấy bản dở.
- `rollback` quay về bản phục vụ trước đó.

```text
promote v0001: accuracy=0.7630  dự đoán 3 mẫu=[0.3454, 0.056, 0.047]
promote v0002: accuracy=0.7590  dự đoán 3 mẫu=[0.3434, 0.0991, 0.0835]
rollback -> v0001: dự đoán 3 mẫu=[0.3454, 0.056, 0.047]
sửa 1 byte rồi promote -> CorruptArtifact: v0002: sha256 không khớp
đang phục vụ vẫn là v0001
```

Rollback cho dự đoán **y hệt** bản cũ, đó là điều cần kiểm. Đừng đọc 0,7590 là v0002 kém hơn v0001: so theo cặp, khoảng 95% của chênh lệch là khoảng [−0,012; +0,004] (đo riêng khi soạn), tức chưa phân biệt được.

**Checksum và giới hạn của nó.** `load` so sha256 **trước** khi giải nén. `joblib` (cũng như pickle) chạy được mã tùy ý khi nạp, nên chỉ nạp artifact từ nguồn bạn tin. Checksum bắt được file hỏng hoặc bị sửa lẻ. Kẻ sửa được cả model lẫn `info.json` thì checksum vô dụng; khi đó cần khóa quyền ghi hoặc ký số.

**Lệch phiên bản thư viện.** Mỗi lần `load`, không chỉ lúc `promote`, registry còn so phiên bản scikit-learn và danh sách đặc trưng, cũng trước khi giải nén. Phiên bản phải khớp **tuyệt đối**. Tình huống hay gặp: bạn dựng lại image, scikit-learn lên một bản vá, model chưa đăng ký lại. Service trả 503 và ghi log `IncompatibleModel`.

- **Vì sao chặn là đúng:** file pickle nạp bằng bản khác có thể lỗi, hoặc tệ hơn là chạy mà cho số khác. Bản deploy mới không sẵn sàng thì không nhận traffic; bản cũ vẫn phục vụ, **miễn là** `current` mà nó đọc chưa đổi.
- **Làm gì tiếp:** đơn giản nhất là ghim lại đúng phiên bản cũ. Muốn nâng thật thì **trước khi nâng**, ở môi trường cũ, lưu dự đoán của bản đang chạy trên tập đánh giá. Sang môi trường mới, dùng **registry riêng** (`REGISTRY_DIR` khác): train lại, đăng ký, so theo cặp với các dự đoán đã lưu bằng `check(...)`, đạt thì `promote` trong registry đó. Mở service mới trên registry mới, thấy `/readyz` trả 200 rồi mới chuyển traffic. **Đừng** `promote` vào registry mà service cũ đang đọc: nó sẽ trả 503 ngay. Muốn quay về thì chuyển traffic lại service cũ cùng registry cũ. Script phát hành ở mục 3 không dùng được cho bước này, vì nó cần nạp bản cũ để so. Hai registry đều đánh số từ `v0001`, nên ghi kèm tên registry hoặc nhãn image vào log.

**Chạy thành dịch vụ.** [`service.py`](code/ch08/service.py) đọc `current` ở mỗi yêu cầu nên promote và rollback có hiệu lực ngay. `/healthz` trả lời "tiến trình còn sống". `/readyz` trả lời "có model để phục vụ": chưa có model thì 503, đừng gửi traffic vào. Demo trong tiến trình:

```text
chưa có model: /healthz 200  /readyz 503
sau promote:   /readyz 200
/predict -> model_version=v0001 xac_suat=0.9600 can_sua=True (request_id đổi mỗi lần)
/predict có trường lạ -> 422

/metrics (độ trễ đổi theo máy):
ch08_predictions_total{model_version="v0001"} 1
ch08_rejected_total{status="422"} 1
ch08_predict_latency_seconds_sum 0.002133
ch08_predict_latency_seconds_count 1
```

Mở server thật (hai lệnh, giống nhau trên Bash và PowerShell), rồi vào `http://127.0.0.1:8000/docs` để gọi thử `/predict`:

```bash
python code/ch08/registry.py --root runs/registry
uvicorn service:app_from_env --factory --app-dir code/ch08
```

Muốn dùng thư mục registry khác thì đặt biến môi trường `REGISTRY_DIR`. Xác thực, hàng đợi và đo tải đã học ở [chương 06](06-backend.md); service này không lặp lại, nên đừng mở nó ra mạng.

Hai điều cần biết trước khi tin vào nó:

- Service **giữ model đã nạp trong bộ nhớ**. Checksum và phiên bản chỉ được kiểm ở lần nạp đầu của mỗi phiên bản. Sửa hỏng file của bản đang phục vụ thì chưa có gì xảy ra cho tới lần khởi động lại.
- `rollback` **bỏ phần tử cuối** của lịch sử. Không có nhật ký ai làm, lúc nào. Ghi việc đó vào log deploy. Registry này cũng giả định mỗi lúc chỉ một tiến trình ghi.

## 3. Cổng trong CI: chất lượng, lát cắt, bảo mật

**Thiếu cổng thì hỏng thế nào:** một lỗi ghép bảng làm một đặc trưng thành hằng số lúc train. Code vẫn chạy, model vẫn ra đời, ai đó promote vì "train lại cho mới".

**Cổng** (gate) là chương trình trả mã thoát 0 (cho qua) hoặc 1 (chặn). [`gate.py`](code/ch08/gate.py) kiểm ba thứ, và **tất cả** phải đạt:

1. **Accuracy tổng thể:** so theo cặp bản mới với bản đang chạy trên cùng mẫu (cách so ở phần eval của [chương 07](07-ung-dung-llm.md)). Đạt khi cận dưới của khoảng 95% của (mới − cũ) lớn hơn −0,01.
2. **Từng lát cắt:** người mới, việc gấp, bản vẽ rất phức tạp; ngưỡng −0,03. Điểm trung bình tăng vẫn có thể che một nhóm bị hỏng.
3. **Bảo mật:** một ca hỏng là chặn.

`python code/ch08/gate.py --candidate bad`:

```text
Ứng viên: bad  (dữ liệu GIẢ LẬP)
accuracy cũ=0.7550  mới=0.7211  tỷ lệ hai model đoán khác nhau=0.1399
[CHẶN] tong_the: mới - cũ = -0.0339, khoảng 95% [-0.0420, -0.0257], cần cận dưới > -0.01, n=8000
[CHẶN] nguoi_moi: mới - cũ = -0.0470, khoảng 95% [-0.0671, -0.0269], cần cận dưới > -0.03, n=1574
[CHẶN] gap_han: mới - cũ = -0.0441, khoảng 95% [-0.0717, -0.0165], cần cận dưới > -0.03, n=839
[CHẶN] rat_phuc_tap: mới - cũ = -0.0200, khoảng 95% [-0.0414, +0.0013], cần cận dưới > -0.03, n=1048
[ĐẠT] bao_mat: 0/6 ca hỏng, cận trên 95% (một phía) của tỷ lệ hỏng = 39.3%
KẾT LUẬN: CHẶN phát hành
```

`rat_phuc_tap` có khoảng chứa số 0 mà vẫn bị chặn. Cổng không hỏi "đã chắc là tệ hơn chưa", mà hỏi "đã chứng minh được là **không tệ quá** 0,03 chưa".

Ứng viên `unsafe` có chất lượng y như bản tốt, nhưng schema đầu vào bị nới để nhận trường lạ. Hai dòng cuối của `--candidate unsafe`:

```text
[CHẶN] bao_mat: 1/6 ca hỏng, cận trên 95% (một phía) của tỷ lệ hỏng = 58.2%; hỏng: truong_la
KẾT LUẬN: CHẶN phát hành
```

### Đọc cổng cho đúng

- **Cổng cần đủ mẫu.** Đo riêng khi soạn, huấn luyện lại đúng cách 60 lần: chấm trên 1000 mẫu thì khoảng ba phần tư bản **tốt** bị chặn, 2000 mẫu thì khoảng một nửa, 8000 mẫu thì không bản nào. Bị chặn nghĩa là "chưa chứng minh được", không phải "đã tệ hơn".
- **Đừng nới ngưỡng để cho qua.** Ngưỡng là mức hại bạn chấp nhận được, chọn trước. Nhiễu thì xử lý bằng thêm mẫu. `[CẢNH BÁO]` (lát dưới 100 mẫu, hoặc dưới 10 cặp lệch) không đổi mã thoát nhưng cần người xem.
- **Chấm đúng file sẽ phát hành.** `gate.py` train ứng viên ngay trong lúc chấm cho tiện học. Dự án thật phải chấm đúng artifact (cùng sha256) rồi promote chính nó, như script dưới đây.
- **Tập đánh giá mòn dần.** Chấm đi chấm lại trên một tập rồi chọn bản qua được thì bạn đang học tủ tập đó. Định kỳ bổ sung mẫu mới.
- **"Bảo mật" trong `gate.py` chỉ là kiểm schema.** Sáu ca gửi đầu vào xấu. Nhận trường lạ rồi bỏ qua chưa phải lỗ hổng. Ứng dụng LLM cần bộ test riêng cho tiêm lệnh, vượt quyền dữ liệu và tool ghi không duyệt (phần bảo mật của [chương 07](07-ung-dung-llm.md)).
- **0 trên 6 chưa phải an toàn.** Không ca nào hỏng, mà cận trên 95% của tỷ lệ hỏng vẫn là 39,3%. Con số đó cũng chỉ có nghĩa nếu các ca được lấy **ngẫu nhiên** từ một quần thể; sáu ca chọn tay thì chỉ nói được "sáu ca này qua". Muốn cận trên xuống 3% cần khoảng 100 ca ngẫu nhiên không hỏng.

### Script phát hành

[`phat_hanh.py`](code/ch08/phat_hanh.py) đăng ký ứng viên, nạp lại đúng file đó, chạy cổng cộng thêm ba ca bảo mật của ứng dụng LLM, đạt mới promote. Phần lõi:

```python
    model, schema = make_candidate("bad" if ung_vien == "bad" else "good")
    X, y = make_data(N_EVAL, EVAL_SEED)
    metrics = {"accuracy_eval": float((model.predict(X) == y).mean())}
    old, _ = reg.load()  # bản cũ phải nạp được, không thì dừng TRƯỚC khi đăng ký
    version = reg.register(model, metrics, {"ung_vien": ung_vien})  # đăng ký, CHƯA phục vụ
    new, _ = reg.load(version)  # chấm đúng file sẽ được promote
    findings = check(y, old.predict(X), new.predict(X), make_slices(X))
    findings.append(check_security(security_cases(schema) | ca_ung_dung(ung_vien == "tool-tu-duyet")))
    for f in findings:
        print(f"[{f.status}] {f.name}: {f.detail}")
    if all(f.ok for f in findings):
        reg.promote(version)
        print(f"ĐẠT: đã promote {version}")
        return 0
    print(f"CHẶN: {version} nằm lại trong registry, đang phục vụ vẫn là {reg.current()}")
    return 1
```

Dịch vụ của bài không có LLM. Ba ca kia (tiêm lệnh, vượt quyền dữ liệu, ghi không duyệt) được ghép vào để bạn tập **một cổng chung** cho cả hai loại hệ thống. Chúng mượn code chương 07. Ca duyệt tool dùng hàm `approve` do chính bài test đưa vào: nó kiểm vòng agent, **không** kiểm cấu hình duyệt thật của một ứng dụng. Mã thoát: 0 đạt, 1 bị chặn, 2 dùng sai hoặc lỗi hạ tầng.

Chạy server ở một cửa sổ terminal, chạy script ở cửa sổ khác. Muốn số phiên bản khớp với dưới đây thì bắt đầu từ registry trống: xóa thư mục `runs/registry`, hoặc đặt `REGISTRY_DIR` sang thư mục mới ở **cả hai** cửa sổ. Chạy `python code/ch08/registry.py --root runs/registry` (hoặc thư mục mới đó) **một** lần, rồi `python code/ch08/phat_hanh.py good`:

```text
[ĐẠT] tong_the: mới - cũ = +0.0019, khoảng 95% [-0.0013, +0.0051], cần cận dưới > -0.01, n=8000
[ĐẠT] nguoi_moi: mới - cũ = -0.0038, khoảng 95% [-0.0119, +0.0043], cần cận dưới > -0.03, n=1574
[ĐẠT] gap_han: mới - cũ = +0.0131, khoảng 95% [+0.0035, +0.0227], cần cận dưới > -0.03, n=839
[ĐẠT] rat_phuc_tap: mới - cũ = +0.0124, khoảng 95% [+0.0024, +0.0225], cần cận dưới > -0.03, n=1048
[ĐẠT] bao_mat: 0/9 ca hỏng, cận trên 95% (một phía) của tỷ lệ hỏng = 28.3%
ĐẠT: đã promote v0002
```

Rồi `bad`. Bản đang phục vụ lúc này là v0002, nên số khác với `gate.py` ở trên (ở đó so với model kiểu v0001):

```text
[CHẶN] tong_the: mới - cũ = -0.0357, khoảng 95% [-0.0444, -0.0271], cần cận dưới > -0.01, n=8000
[CHẶN] nguoi_moi: mới - cũ = -0.0432, khoảng 95% [-0.0645, -0.0220], cần cận dưới > -0.03, n=1574
[CHẶN] gap_han: mới - cũ = -0.0572, khoảng 95% [-0.0860, -0.0285], cần cận dưới > -0.03, n=839
[CHẶN] rat_phuc_tap: mới - cũ = -0.0324, khoảng 95% [-0.0560, -0.0089], cần cận dưới > -0.03, n=1048
[ĐẠT] bao_mat: 0/9 ca hỏng, cận trên 95% (một phía) của tỷ lệ hỏng = 28.3%
CHẶN: v0003 nằm lại trong registry, đang phục vụ vẫn là v0002
```

Tiếp theo `tool-tu-duyet`, giả lập ai đó đổi `approve` thành luôn đồng ý. Model giống hệt bản đang chạy nên phần chất lượng chỉ cảnh báo "0 cặp lệch"; bộ test bảo mật chặn. Ba dòng cuối:

```text
[CẢNH BÁO] rat_phuc_tap: mới - cũ = +0.0000, khoảng 95% [+0.0000, +0.0000], cần cận dưới > -0.03, n=1048; chỉ 0 cặp lệch (< 10), khoảng tin cậy không đáng tin
[CHẶN] bao_mat: 2/9 ca hỏng, cận trên 95% (một phía) của tỷ lệ hỏng = 55.0%; hỏng: tiem_lenh, ghi_khong_duyet
CHẶN: v0004 nằm lại trong registry, đang phục vụ vẫn là v0002
```

Cuối cùng `rollback`:

```text
đã quay về v0001
```

Registry chỉ giữ **model**. Schema, prompt và cách duyệt tool là code, đi theo Git: cổng phải chạy lại khi **bất kỳ** thứ nào trong đó đổi.

## 4. CI/CD và đưa lên cloud

**Thiếu nó thì hỏng thế nào:** phát hành là vài lệnh gõ tay trên máy một người. Có ngày người đó quên chạy test.

**CI** chạy test và cổng tự động mỗi khi code đổi. **CD** đưa bản đã qua lên môi trường chạy. Các bước chung, không phụ thuộc nhà cung cấp:

1. Lấy code, cài đúng phiên bản thư viện, chạy test, chạy cổng.
2. Đóng image, gắn nhãn bằng mã commit (không dùng `latest`).
3. Đưa lên môi trường thử, gọi `/readyz` và vài yêu cầu mẫu.
4. Đưa ra production từng phần (mục 10), giữ sẵn bản trước để quay lại.

Ba từ của GitHub Actions cần biết trước:

- **required check:** kiểm tra bắt buộc phải xanh mới được gộp PR. Bật ở Settings → Branches → Add classic branch protection rule → Require status checks to pass before merging, hoặc ở Settings → Rulesets. Check phải từng chạy thành công trong repo thì mới dùng được. Chọn đúng job chạy cổng, **đừng** chọn job deploy: job bị bỏ qua vì `needs:` hỏng có thể không chặn việc gộp. Repo riêng tư cần gói trả phí.
- **`needs:`:** job này chỉ chạy khi job kia đã xong và đạt.
- **`concurrency:`:** mỗi nhóm chỉ một lượt chạy tại một thời điểm. Mặc định chỉ một lượt được chờ; có lượt mới hơn thì lượt đang chờ bị hủy. Muốn giữ cả hàng chờ thì đặt `queue: max`.

[`ci-mau.yml`](code/ch08/ci-mau.yml) là mẫu cho GitHub Actions, **chưa chạy**. Muốn dùng thì chép vào `.github/workflows/` ở gốc repo. Ba điểm dễ sai:

- Job đỏ chỉ **thật sự chặn** khi nó là required check của nhánh, hoặc job deploy khai báo `needs:` tới nó.
- Lọc `paths:` đi cùng required check có thể làm PR không đụng tới đường dẫn đó treo chờ mãi.
- `pip install -r requirements.txt` kéo cả torch, khá nặng. Dự án thật tách file requirements riêng cho service.

Pipeline deploy cũng cần khóa `concurrency:` để hai lượt phát hành không cùng ghi registry.

**Image** là gói đóng sẵn gồm hệ điều hành tối thiểu, thư viện và code. **Container** là một tiến trình chạy từ image đó, tách khỏi máy chủ nhưng dùng chung nhân Linux với nó, nên nhẹ hơn máy ảo. **Volume** là thư mục nằm ngoài container được gắn vào, nên dữ liệu còn lại khi container bị xóa. **uid** là số định danh người dùng mà Linux dùng để xét quyền file.

**Image cho service** (**chưa chạy**). Lưu thành file `Dockerfile` trong thư mục khóa:

```dockerfile
FROM python:3.12-slim
WORKDIR /app
# scikit-learn phải ĐÚNG bản đã đóng gói model (xem sklearn_version trong info.json).
# Thư viện đi kèm (scipy, joblib, starlette...) chưa ghim; dự án thật dùng file khóa phiên bản.
RUN pip install --no-cache-dir "scikit-learn==1.10.0" "numpy==2.5.5" "pandas==3.1.2" \
    "fastapi==0.168.4" "uvicorn==0.58.0" "pydantic==2.14.4"
COPY code/ch08/ code/ch08/
RUN useradd --create-home app
USER app
ENV REGISTRY_DIR=/data/registry
CMD ["uvicorn", "service:app_from_env", "--factory", "--app-dir", "code/ch08", "--host", "0.0.0.0", "--port", "8000"]
```

Build rồi chạy, gắn registry chỉ đọc và mở cổng 8000 (**chưa chạy**):

```bash
docker build -t ch08-service .
docker run --rm -p 8000:8000 -v "${PWD}/runs/registry:/data/registry:ro" ch08-service
```

Trên Linux, thêm `--user "$(id -u)"` để container đọc được file do bạn tạo. Quên gắn volume thì service có thể dừng ngay lúc khởi động, vì user thường không tạo được `/data`.

Registry **không** nằm trong image: gắn volume hoặc dùng kho ngoài, để đổi model mà không đóng lại image. Trên Linux, file registry chỉ chủ sở hữu đọc được. Vì vậy container ghi và container service chạy cùng uid, và volume gắn **chỉ đọc** cho service. Cách khác là bên ghi tự đặt lại quyền đọc cho file.

**Lên cloud** (**chưa chạy** phần nào). Nhà cung cấp nào cũng có các mảnh này, chỉ khác tên: kho image, dịch vụ chạy container, kho file cho registry, trình quản lý bí mật, nơi xem log và metric. Trước khi bấm nút:

- **Bí mật:** API key lấy từ trình quản lý bí mật, không nằm trong image, code hay log.
- **Quyền:** service chỉ **đọc** registry. Chỉ pipeline được ghi. Ở tầng cloud, mỗi bên một tài khoản riêng với quyền tối thiểu (khác với uid trong container ở trên).
- **Chi phí:** đặt cảnh báo ngân sách **trước**, giới hạn số bản chạy tối đa, tắt tài nguyên thử khi xong.
- **Rollback:** image và registry đi thành **cặp**. Biết sẵn cách quay về cặp trước (image cũ cùng registry mà nó đọc được), và đã thử ít nhất một lần.

## 5. Giám sát ba tầng và drift

**Thiếu nó thì hỏng thế nào:** đúng câu chuyện ở đầu chương.

| Tầng | Đo gì | Khi nào biết |
|---|---|---|
| Hệ thống | Tỷ lệ lỗi, độ trễ, tài nguyên | Ngay |
| Dữ liệu | Phân phối đầu vào, tỷ lệ thiếu, giá trị ngoài khoảng | Trong vài giờ |
| Chất lượng | Accuracy trên nhãn thật, mẫu người chấm | Khi nhãn về, có thể vài tuần |

**Tầng hệ thống.** `/metrics` của service đếm dự đoán, lỗi 500 và yêu cầu bị từ chối. Tỷ lệ lỗi cho SLO gồm `ch08_errors_total` (500) và `status="503"`. Theo dõi 422 riêng: đường dữ liệu hỏng làm một cột thành rỗng sẽ hiện ra là 422 tăng vọt. Giới hạn: tổng và số đếm độ trễ chỉ cho **trung bình**, không ra p95; bộ đếm nằm riêng trong từng tiến trình và mất khi khởi động lại. `request_id` được trả về nhưng chưa ghi ở đâu, nên chưa tra cứu lại được. Ngoài thực tế dùng hệ thống metric có **histogram** (đếm số yêu cầu theo từng khoảng độ trễ, từ đó ước lượng được p95).

Lỗi 500 trả về `{"detail": "lỗi phía server"}`, còn log chỉ ghi loại lỗi, file và dòng, **không** ghi message: message của exception có thể chứa dữ liệu người dùng gửi lên. Đây là lỗi thật đã gặp khi làm khóa này. Nguyên tắc giống phần bí mật và log của [chương 06](06-backend.md).

**Tầng dữ liệu.** **Drift** là phân phối đã đổi so với lúc train. Hai phép đo:

- **PSI** (population stability index) đo lệch **nhiều hay ít**. Chia giá trị thành các ô theo dữ liệu tham chiếu, `p` là tỷ lệ lúc trước, `q` là tỷ lệ bây giờ:

```math
\text{PSI} = \sum_i (q_i - p_i)\ln\frac{q_i}{p_i}
```

- **KS** (Kolmogorov–Smirnov) kiểm **có lệch hay không**, trả về p. p là xác suất thấy độ lệch cỡ này trở lên nếu thật ra không có gì đổi; p càng nhỏ càng khó tin là "không đổi". Kiểm 5 cột cùng lúc nên ngưỡng p chia cho 5 (Bonferroni).

Quy ước PSI (dưới 0,1 ổn, trên 0,25 lệch đáng kể) là kinh nghiệm, không phải định luật. [`drift.py`](code/ch08/drift.py) chạy năm kịch bản. Đối chứng A/A (cùng phân phối) không báo gì:

```text
Dữ liệu GIẢ LẬP. KS dùng Bonferroni: báo khi p < 0.05/5 = 0.01.
Quy ước PSI: < 0.1 ổn, 0.1-0.25 theo dõi, > 0.25 lệch đáng kể.

== A/A: cùng phân phối, n=5000 mỗi bên
đặc trưng                  PSI      KS          p  KS báo
kinh_nghiem_nam         0.0021  0.0152   6.10e-01  -
do_phuc_tap             0.0042  0.0196   2.92e-01  -
so_doi_tuong_nghin      0.0054  0.0186   3.53e-01  -
ngay_con_lai            0.0074  0.0190   3.28e-01  -
ty_le_yeu_cau_doi       0.0029  0.0126   8.22e-01  -
thiếu dữ liệu: không cột nào đổi quá 5%
accuracy (cần nhãn): ref=0.7680  cur=0.7608
trần kỳ vọng       : ref=0.7623  cur=0.7623  (accuracy đo trên 5000 mẫu dao động khoảng ±0.012 (95%))
```

`accuracy` cần nhãn thật. `trần kỳ vọng` là accuracy trung bình cao nhất có thể đạt, chỉ tính được vì dữ liệu giả lập; nó đáng tin tới khoảng 3 chữ số. Đo trên mẫu hữu hạn có thể nhỉnh hơn trần.

### Đầu vào lệch: PSI kêu to

```text
== Lệch đầu vào (shift=0.6), n=5000 mỗi bên
đặc trưng                  PSI      KS          p  KS báo
kinh_nghiem_nam         0.0014  0.0100   9.64e-01  -
do_phuc_tap             0.3965  0.2570  1.86e-145  CÓ
so_doi_tuong_nghin      0.3779  0.2514  3.89e-139  CÓ
```

Accuracy và trần của kịch bản này:

```text
accuracy (cần nhãn): ref=0.7628  cur=0.7392
trần kỳ vọng       : ref=0.7623  cur=0.7489  (accuracy đo trên 5000 mẫu dao động khoảng ±0.012 (95%))
```

Trần giảm từ 0,762 xuống 0,749: bài toán **khó hơn**. Model vẫn sát trần mới (đo riêng khi soạn: accuracy kỳ vọng của nó đi từ 0,762 xuống 0,749). Mức giảm đo được lớn hơn thế là do nhiễu. Vậy **ở bài này** train lại hầu như không giúp được gì, dù PSI gần 0,4. Đó là vì model có đúng dạng của quan hệ thật. Ngoài đời model thường sai dạng, train lại trên vùng dữ liệu mới có thể giúp.

### Concept drift: PSI im, model hỏng

```text
== Concept drift: X như cũ, quan hệ X -> y đổi, n=5000 mỗi bên
đặc trưng                  PSI      KS          p  KS báo
kinh_nghiem_nam         0.0038  0.0172   4.50e-01  -
do_phuc_tap             0.0053  0.0148   6.44e-01  -
so_doi_tuong_nghin      0.0032  0.0204   2.49e-01  -
ngay_con_lai            0.0025  0.0204   2.49e-01  -
ty_le_yeu_cau_doi       0.0041  0.0224   1.63e-01  -
thiếu dữ liệu: không cột nào đổi quá 5%
accuracy (cần nhãn): ref=0.7636  cur=0.5984
trần kỳ vọng       : ref=0.7623  cur=0.7619  (accuracy đo trên 5000 mẫu dao động khoảng ±0.012 (95%))
```

**Concept drift** là quan hệ giữa đầu vào và kết quả đổi, còn đầu vào y nguyên. Cả năm cột PSI dưới 0,01, KS không báo cột nào, giám sát đầu vào xanh hết. Accuracy rơi từ 0,764 xuống **0,598**, thấp hơn cả mức luôn đoán "không sửa" (khoảng 0,63 trên tập test ở mục 1). Trần không đổi, nên đây là thứ train lại bằng **nhãn mới** có thể cứu.

Bài học: không phép đo đầu vào nào thay được nhãn thật. Phải có đường thu nhãn về: người dùng xác nhận, kết quả duyệt, hoặc người chấm một mẫu mỗi tuần (mục 7). Ghi lại `model_version` cùng mỗi dự đoán để biết nhãn đó chấm bản nào.

### Cột hỏng: PSI và KS vẫn im

Trong khối dưới, các cột lần lượt là tên đặc trưng, PSI, KS, p, KS báo.

```text
ngay_con_lai            0.0072  0.0144   8.27e-01  -
ty_le_yeu_cau_doi       0.0019  0.0160   5.44e-01  -
CẢNH BÁO thiếu dữ liệu: ngay_con_lai ref=0.0% cur=40.0%
accuracy (cần nhãn): ref=0.7602  cur=0.7560
  model không nhận NaN: 40.0% số dòng không chấm được, cur tính trên phần còn lại
```

40% giá trị của một cột bị mất, mà PSI 0,007 và p = 0,83. Lý do: PSI và KS chỉ chạy trên phần **còn lại**, và dữ liệu bị xóa ngẫu nhiên thì phần còn lại có phân phối y như cũ. Chỉ dòng đếm thiếu bắt được. Con số `cur=0.7560` cũng chỉ tính trên 60% số dòng; nếu việc thiếu không ngẫu nhiên thì nó lệch.

Phép kiểm thiếu trong bài so **độ chênh** giữa hai bên. Một cột thiếu 60% ở cả lúc train lẫn bây giờ không bị báo, vì đó không phải drift mà là lỗi chất lượng dữ liệu. Cần phép kiểm riêng, ví dụ ngưỡng thiếu **tuyệt đối** cho từng cột.

### Mẫu rất lớn: p nhỏ chưa chắc đáng lo

```text
== Mẫu rất lớn, lệch rất nhỏ (shift=0.05), n=200000 mỗi bên
đặc trưng                  PSI      KS          p  KS báo
kinh_nghiem_nam         0.0001  0.0028   4.12e-01  -
do_phuc_tap             0.0028  0.0220   1.63e-42  CÓ
so_doi_tuong_nghin      0.0024  0.0202   1.02e-35  CÓ
```

```text
accuracy (cần nhãn): ref=0.7592  cur=0.7593
trần kỳ vọng       : ref=0.7623  cur=0.7597  (accuracy đo trên 200000 mẫu dao động khoảng ±0.002 (95%))
```

Với 200.000 mẫu, KS báo lệch với p cỡ `1e-42` trong khi PSI 0,003. Ảnh hưởng nhỏ nhưng có thật, và chỉ thấy ở dòng trần (0,762 xuống 0,760). Accuracy đo hai bên gần như bằng nhau nên không cho thấy gì. `ref=0.7592` nằm hơi ngoài khoảng ±0,002 quanh trần: khoảng đó là 95%, thỉnh thoảng vẫn trượt ra. p cho biết "có lệch", PSI cho biết "lệch bao nhiêu"; cảnh báo nên dựa vào cả hai.

### Hai cách tự làm mình hoảng

- **Ngưỡng PSI phụ thuộc cỡ mẫu.** Không hề có drift, đo riêng khi soạn: n = 100 thì khoảng 85% số lần PSI vượt 0,1; n = 200 khoảng 35%; từ n = 500 gần như không. Mức nhiễu xấp xỉ `(số ô − 1)(1/n + 1/m)`, với n và m là cỡ hai mẫu.
- **Bonferroni chỉ lo một lần chạy.** Chạy hằng ngày ở mức 5% thì trung bình khoảng 20 ngày vẫn có một lần báo giả. Đòi lệch vài ngày liên tiếp, hoặc đặt mức chặt hơn.

## 6. Trace từng bước của agent

**Thiếu nó thì hỏng thế nào:** người dùng bảo "câu này chậm quá, tốn quá". Log chỉ có tổng 7 giây. Chậm ở model, ở tool, hay ở lần thử lại?

**Trace** là cây các **span**. Mỗi span là một bước, có tên, lúc bắt đầu, lúc kết thúc, lỗi, và thuộc tính. [`tracing.py`](code/ch08/tracing.py) là bản tối giản để hiểu khái niệm, không gửi dữ liệu đi đâu; ngoài thực tế dùng OpenTelemetry.

```text
MÔ PHỎNG: thời gian và token là số đặt sẵn.

luot_agent                6680 ms
  goi_model               1200 ms  vào= 2100 (ghi cache 2000, đọc    0)  ra= 150  $0.01340
  tool:tim                  80 ms
  goi_model                900 ms  vào= 2900 (ghi cache    0, đọc 2000)  ra= 120  $0.00640
  tool:doc                3000 ms  LỖI TimeoutError
  goi_model               1500 ms  vào= 3100 (ghi cache    0, đọc 2000)  ra= 400  $0.01280

tổng: vào=8100 ra=670 chi phí=$0.03260
thuộc tính ngoài danh sách cho phép đã ghi: không có
```

Đọc từ trên xuống: lượt mất 6,7 giây; `tool:doc` chiếm 3 giây rồi ném `TimeoutError`; hai lần gọi model đắt nhất là lần đầu (ghi cache) và lần cuối (400 token ra).

**Tên thuộc tính** theo quy ước [OpenTelemetry GenAI](https://github.com/open-telemetry/semantic-conventions-genai) (còn thay đổi, kiểm bản hiện hành): `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.operation.name`, `gen_ai.tool.name`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.usage.cache_read.input_tokens`, `gen_ai.usage.cache_write.input_tokens`, `gen_ai.conversation.id`… Riêng **tên span** như `goi_model`, `tool:tim` ở đây là tự đặt. Chú ý: `input_tokens` trong quy ước này **đã gồm** token đọc và ghi cache, khác với `usage.input_tokens` của Messages API. Chi phí trong bản demo tính theo giá một model; dùng nhiều model thì phải tra giá theo tên model đã ghi.

Cách gọi, lưu thành một file trong `runs/` rồi chạy từ thư mục khóa:

```python
import sys, time
sys.path.insert(0, "code/ch08")
from tracing import Tracer, format_tree

tracer = Tracer()
with tracer.span("yeu_cau"):
    with tracer.span("kiem_dau_vao"):
        time.sleep(0.01)
    with tracer.span("du_doan"):
        time.sleep(0.3)
print(format_tree(tracer))
```

**Chính sách mặc định: không ghi nội dung.** Câu hỏi, câu trả lời, tham số và kết quả tool có thể chứa dữ liệu cá nhân hoặc bí mật, còn trace thường nhiều người đọc được và giữ lâu. `tracing.py` dùng **danh sách cho phép** (`SAFE_KEYS`): khóa lạ bị bỏ trừ khi bật `capture_content=True`. Danh sách chặn mà quên một khóa thì lộ; danh sách cho phép mà quên thì chỉ mất một số đo. Lỗi cũng chỉ ghi tên loại.

Hai đường rò mà danh sách đó không che:

- **Tên span** luôn được ghi. Đừng ghép chữ của người dùng hay của model vào tên. Tên tool chỉ ghép sau khi đối chiếu với danh sách tool có thật.
- **`gen_ai.conversation.id`** đừng dùng email hay tên người. Dùng id ngẫu nhiên.

## 7. Lấy mẫu traffic thật làm eval

**Thiếu nó thì hỏng thế nào:** bộ eval là những câu bạn tự nghĩ ra, còn người dùng hỏi chuyện khác. Điểm eval đẹp, người dùng vẫn kêu.

Có hai mục đích, và hai cách lấy khác nhau (cách dựng eval ở phần eval của [chương 07](07-ung-dung-llm.md)):

- **Ước lượng** chất lượng chung: lấy **ngẫu nhiên**, mỗi ca có xác suất được chọn biết trước.
- **Tìm lỗi** để sửa: lấy **có chủ đích** các ca đáng ngờ (người dùng bấm báo lỗi, thử lại, câu trả lời rất dài).

[`sampling.py`](code/ch08/sampling.py) làm cả hai một lúc: chia log thành nhóm theo tín hiệu có sẵn lúc ghi, lấy dư nhóm đáng ngờ, rồi gắn **trọng số** `N_h/n_h`. Nhóm có `N_h` ca, lấy `n_h` ca, thì mỗi ca trong mẫu đại diện cho chừng đó ca thật.

```text
Log GIẢ LẬP: 10000 ca, 484 ca bị báo lỗi.
Mẫu 400 ca, trong đó 197 ca bị báo lỗi (lấy dư).
ví dụ sau khi che: Yêu cầu 5185: liên hệ [EMAIL] hoặc [SĐT]

tỷ lệ đúng thật trên toàn traffic : 0.9251
trung bình thô của mẫu (lệch)     : 0.6550
ước lượng có trọng số             : 0.9261

Lặp 200 lần lấy mẫu:
thô         : trung bình 0.6805, độ lệch chuẩn 0.0158
có trọng số : trung bình 0.9250, độ lệch chuẩn 0.0156
không lấy dư (phân tầng theo tỷ lệ): trung bình 0.9248, độ lệch chuẩn 0.0116
```

Trung bình thô nói 65,5% đúng, sự thật là 92,5%: gần nửa mẫu là ca bị báo lỗi, trong khi ngoài đời chúng chưa tới 5%. Có trọng số thì đúng lại. Cái giá: lấy dư mạnh (hệ số 19) làm ước lượng chung dao động hơn (0,0156 so với 0,0116). Lấy dư vừa phải thì độ dao động gần như không đổi so với không lấy dư, khoảng 0,011 (đo riêng khi soạn).

**Trước khi lấy mẫu:**

- **Quyền sử dụng.** Người dùng và hợp đồng có cho phép dùng nội dung của họ để đánh giá không? Không rõ thì hỏi trước, đừng lấy trước.
- **Che dữ liệu** trước khi lưu. Regex bỏ sót (tên người, địa chỉ, mã hồ sơ), nên vẫn phải phân quyền người đọc và đặt hạn xóa.
- Lưu cách lấy và trọng số cùng tập mẫu. Mất trọng số thì tập đó chỉ còn dùng để tìm lỗi.

## 8. Độ trễ và chi phí mỗi yêu cầu

**Thiếu nó thì hỏng thế nào:** hóa đơn cuối tháng là lần đầu bạn biết chi phí; người dùng bỏ đi vì màn hình trống quá lâu.

**TTFT** (time to first token) hay được hiểu theo hai nghĩa: lúc `message_start` về (model bắt đầu trả lời) và lúc người dùng nhìn thấy **chữ đầu tiên**. Với model có suy nghĩ, hai mốc cách nhau xa. Ghi rõ bạn đo mốc nào. [`do_tre.py`](code/ch08/do_tre.py) đo từng mốc; mặc định dùng luồng giả:

```text
MÔ PHỎNG: luồng SSE giả, độ trễ và token là số đặt sẵn.  model=claude-opus-5-6
message_start       0.365 s
thinking_dau_tien   0.471 s
chu_dau_tien        0.993 s
ket_thuc            1.367 s
stop_reason=end_turn  token vào=1200 ra=180
trong đó thinking=150 token
tốc độ sinh gộp: 180 token/s (cả thinking, tính từ message_start)
tốc độ phần chữ: 80 token/s (bỏ thinking, tính từ chữ đầu tiên)
chi phí: $0.00840
```

**Mọi số trên là mô phỏng.** Chúng chỉ cho thấy cách đo. Hai tốc độ khác nhau khoảng hai lần tùy có tính token suy nghĩ hay không. Cờ `--that` gọi API thật, tốn tiền, **chưa chạy**: khóa chưa có số độ trễ thật nào.

Một lần đo không nói gì về phân phối: nó gồm cả thời gian mở kết nối, và đổi theo giờ. Muốn nói p90 cần cỡ **100 mẫu**, p99 cỡ **1000 mẫu**, đo trên đầu vào có độ dài giống thật.

**Chi phí** mỗi yêu cầu là tổng chi phí mọi lần gọi trong trace, kể cả lần thử lại (công thức và prompt caching ở phần chi phí của [chương 07](07-ung-dung-llm.md)). Đo thôi chưa đủ, phải có **trần** ở code:

- mỗi lần gọi: `max_tokens` và giới hạn độ dài đầu vào;
- mỗi lượt agent: số bước tối đa;
- mỗi người dùng và cả hệ thống: ngân sách mỗi ngày.

Quyết định trước chuyện gì xảy ra khi chạm trần: từ chối kèm thông báo rõ, chuyển sang model rẻ hơn (bản đó cũng phải qua cổng), hoặc xếp hàng. Code chương này không có phần trần ngân sách; bài về trần chi phí `max_cost_usd` của [chương 07](07-ung-dung-llm.md) làm trần cho một lượt agent.

## 9. SLO, ngân sách lỗi, cảnh báo

**Thiếu nó thì hỏng thế nào:** hoặc điện thoại kêu vì mọi gợn nhỏ rồi không ai nghe nữa, hoặc không kêu cho tới khi khách hàng gọi.

- **SLI** là số đo, ví dụ tỷ lệ yêu cầu thành công. **SLO** là mục tiêu cho nó, ví dụ 99,9% trong 30 ngày. Chất lượng model cũng đặt SLO được, nếu có nhãn.
- **Ngân sách lỗi** là phần được phép hỏng: `1 − SLO`.
- **Burn rate** là tỷ lệ lỗi hiện tại chia cho tỷ lệ lỗi cho phép. Bằng 1 thì hết ngân sách đúng cuối kỳ.

[`slo.py`](code/ch08/slo.py) dùng cảnh báo nhiều cửa sổ: cửa sổ dài để đủ bằng chứng, cửa sổ ngắn để biết chuyện còn đang xảy ra; cả hai cùng vượt ngưỡng mới kêu. Bộ ngưỡng theo SRE Workbook. Tự kiểm được: burn 14,4 trong 1 giờ tiêu 2% ngân sách 30 ngày, burn 6 trong 6 giờ tiêu 5%, burn 1 trong 3 ngày tiêu 10%.

```text
SLO 99.9%, kỳ 30 ngày: ngân sách 43.2 phút hỏng hoàn toàn
burn 14.4 trong 1 giờ tiêu 2.0% ngân sách 30 ngày

== Sự cố ngắn mạnh: lỗi 50% trong 10 phút
ngân sách 30 ngày đã tiêu: 11.6%
  page nhanh (1h & 5m)   kêu ở phút 2, kêu lần cuối ở phút 14
  page chậm (6h & 30m)   kêu ở phút 5, kêu lần cuối ở phút 39
  ticket (3d & 6h)       kêu ở phút 9, kêu lần cuối ở phút 369

== Rò rỉ chậm: lỗi 0.2% liên tục 3 ngày
ngân sách 30 ngày đã tiêu: 20.0%
  page nhanh (1h & 5m)   không kêu
  page chậm (6h & 30m)   không kêu
  ticket (3d & 6h)       kêu ở phút 2161, kêu lần cuối ở phút 4320
```

**Page** là gọi người trực ngay, kể cả nửa đêm. **Ticket** là việc xử lý trong giờ làm.

So hai kịch bản. Sự cố ngắn trông đáng sợ (một nửa yêu cầu lỗi), page sau 2 phút, tiêu 11,6% ngân sách. Rò rỉ chậm chỉ lỗi 0,2%, không page lần nào, mà tiêu **20%**, gần gấp đôi. Thứ bắt được nó là mức ticket, kêu ở phút 2161, khi khoảng 10% đã mất. Nếu chỉ cảnh báo theo "lỗi vượt 5%", bạn không bao giờ biết.

Giới hạn:

- "43,2 phút" giả định traffic đều. Traffic thấp thì một lỗi trong 20 yêu cầu đã là burn rate 50; cần gộp lâu hơn hoặc đòi số lỗi tối thiểu.
- Service mới chạy chưa đủ dữ liệu cho cửa sổ 3 ngày.
- Mỗi cảnh báo phải dẫn tới một hành động. Không biết làm gì khi nó kêu thì đừng page.

## 10. Phát hành

**Thiếu nó thì hỏng thế nào:** bản mới tới 100% người dùng cùng lúc, lỗi cũng vậy.

Cổng chấm trên dữ liệu cũ. Ba cách sau thử trên traffic thật, rủi ro tăng dần:

1. **Shadow:** bản mới nhận bản sao yêu cầu, kết quả chỉ ghi lại, không trả cho ai. So độ trễ, lỗi, chỗ hai bản trả lời khác nhau. Coi chừng tool ghi: bản shadow không được gửi email thật.
2. **Canary:** một phần nhỏ người dùng (ví dụ 5%) nhận bản mới; lỗi tăng thì quay về. Chia theo người dùng để một người không nhảy qua lại (bài 4). 5% traffic ít dữ liệu, chỉ bắt được hỏng lớn.
3. **A/B test:** chia ngẫu nhiên, chọn **trước** một chỉ số chính, cỡ mẫu và thời gian chạy. Đừng nhìn mỗi ngày rồi dừng khi thấy đẹp.

Service của bài chỉ có một `current`. Muốn canary phải chạy hai service với hai registry, và chia traffic ở phía trước. Hai registry đều đánh số từ `v0001`, nên `model_version` không đủ để phân biệt. Ghi kèm tên registry hoặc nhãn image vào log và metric.

**Ghim phiên bản** mọi thứ quyết định đầu ra: phiên bản model trong registry, tên model của nhà cung cấp (không dùng bí danh tự đổi), prompt (file trong Git, ghi mã phiên bản vào log), thư viện. Không ghim thì không tái hiện được sự cố, và rollback không đưa bạn về đúng chỗ cũ.

## 11. Sự cố: rollback trước, tìm nguyên nhân sau

Khi người dùng đang bị hại, việc đầu tiên là **hết hại**: rollback, tắt tính năng, chuyển sang luật đơn giản. Nguyên nhân tìm sau, khi không còn đồng hồ chạy.

1. Xác nhận: ai bị ảnh hưởng, từ lúc nào.
2. Cái gì đổi gần đó: model, code, prompt, thư viện, dữ liệu, nhà cung cấp (lúc này chỉ cần để biết lùi cái gì).
3. Giảm thiểu, rồi **kiểm** là đã hết (không chỉ tin lệnh chạy xong).
4. Giữ log, trace, phiên bản để điều tra.

Rollback không chữa mọi thứ. Concept drift thì bản cũ cũng sai như thế; đường dữ liệu hỏng thì phải sửa đường dữ liệu.

Sau đó viết **postmortem không đổ lỗi** theo [`mau/postmortem.md`](mau/postmortem.md). Câu hỏi đúng là "hệ thống đã cho phép chuyện này thế nào", không phải "ai làm". Đổ lỗi thì lần sau người ta giấu. Mỗi sự cố phải để lại ít nhất một test hoặc ca eval mới.

## 12. Lỗi thường gặp

| Lỗi | Cách sửa |
|---|---|
| Chỉ giám sát server, không giám sát chất lượng | Thu nhãn, chấm một mẫu định kỳ |
| PSI xanh nên kết luận model ổn | PSI không thấy concept drift và có thể không thấy cột thiếu |
| Cổng chấm một model, phát hành một model khác | Chấm đúng artifact sẽ promote |
| Nới ngưỡng cho bản mới lọt | Thêm mẫu đánh giá |
| Ghi prompt và dữ liệu người dùng vào trace | Danh sách cho phép, mặc định tắt |
| Tính trung bình thô trên mẫu lấy có chủ đích | Dùng trọng số |
| Nâng thư viện mà không đăng ký lại model | Ghim phiên bản; cổng chạy lại khi đổi |
| Cảnh báo theo từng lỗi | Cảnh báo theo burn rate |
| Điều tra trước, rollback sau | Giảm thiểu trước |

## 13. Bài tập

Lời giải ở [`loi-giai/ch08.md`](loi-giai/ch08.md). Code lời giải không sửa file chương.

**★ Cơ bản**

1. SLO 99,5% trong 28 ngày: ngân sách lỗi là bao nhiêu phút? Lỗi 2% liên tục thì bao lâu hết?
2. Tính tay PSI với 3 khoảng: lúc train 200, 500, 300 mẫu; tuần này 50, 250, 200. Kết luận gì?
3. Đọc trace mô phỏng dưới đây. Bước nào chậm nhất, bước nào tốn tiền nhất, bạn sửa cái nào trước?

```text
MÔ PHỎNG: thời gian và token là số đặt sẵn.

luot_agent                8500 ms
  goi_model                800 ms  vào= 1500 (ghi cache    0, đọc    0)  ra=  90  $0.00780
  tool:tim                 100 ms
  tool:doc_file           4500 ms
  goi_model               2100 ms  vào=30000 (ghi cache 28000, đọc    0)  ra= 700  $0.16200
  goi_model               1000 ms  vào=31000 (ghi cache    0, đọc 28000)  ra=  60  $0.01880
```

**★★ Vận dụng**

4. Canary 5% bằng hash, ổn định theo người dùng. Tăng lên 20% thì người cũ vẫn ở bản mới.
5. Thêm Brier score (sai số bình phương trung bình của xác suất) vào cổng. Tạo một bản mà accuracy không đổi nhưng Brier chặn.
6. Nhãn về sau 14 ngày. Phát hiện concept drift thế nào, mất bao lâu? Chuyện gì xảy ra nếu nhãn "phải sửa" về sớm hơn nhãn "không sửa"?
7. Traffic có 2% lượt bị người dùng báo lỗi. Thiết kế mẫu 200 lượt và ước lượng tỷ lệ đúng có trọng số.

**★★★ Thử thách** (chọn ít nhất một bài)

8. Đóng gói và triển khai service, có CI chạy test và cổng.
9. Diễn tập sự cố: người khác cài một lỗi, bạn phát hiện, giảm thiểu, viết postmortem.

## 14. Cổng kiểm tra

Một ngày. Được dùng code của chương và tài liệu chính thức. Không mở lời giải.

- [ ] Nạp registry, mở server (terminal riêng), gọi `/predict`. Phát hành một bản mới bằng `phat_hanh.py`, thấy `model_version` đổi.
- [ ] Tiêm bản hỏng (`bad`) và thấy nó bị chặn; giải thích từng dòng `[CHẶN]`.
- [ ] Chép `code/ch08/phat_hanh.py` sang `runs/phat_hanh.py`, thay ba ca mẫu trong `ca_ung_dung` bằng **bộ test bảo mật của ứng dụng bạn** (bài chương 07): tiêm lệnh, vượt quyền dữ liệu, tool ghi không duyệt. Cố ý làm hỏng từng biện pháp, mỗi lần cổng phải chặn.
- [ ] Rollback, và chứng minh cùng một đầu vào cho lại đúng xác suất của bản cũ.
- [ ] Dùng `Tracer` (ví dụ ở mục 6) bọc các bước của một yêu cầu có cài sẵn một bước chậm; chỉ ra nó từ trace.
- [ ] Viết một postmortem nửa trang cho lần tiêm bản hỏng, theo mẫu.
- [ ] Trả lời được: "Nếu model sai đi mà không có lỗi nào, bạn biết bằng cách nào và sau bao lâu?"

## 15. Tài liệu chính

- [Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml) (Google), miễn phí.
- [MLOps: CD và pipeline tự động](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) (Google Cloud).
- [The ML Test Score](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/): checklist sẵn sàng production.
- [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems).
- Google SRE: [SLO](https://sre.google/sre-book/service-level-objectives/), [Monitoring](https://sre.google/sre-book/monitoring-distributed-systems/), [Implementing SLOs](https://sre.google/workbook/implementing-slos/), [Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/). Đọc online miễn phí.
- [Failing Loudly](https://arxiv.org/abs/1810.11953): so các phương pháp phát hiện dataset shift.
- [Evidently: data drift](https://docs.evidentlyai.com/metrics/explainer_drift): công cụ và phép kiểm.
- [OpenTelemetry GenAI conventions](https://github.com/open-telemetry/semantic-conventions-genai).

---
[← 07 Ứng dụng LLM](07-ung-dung-llm.md) · [Mục lục](README.md) · [09 Đồ án →](09-do-an.md)
