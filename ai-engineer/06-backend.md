# 06 – Backend cho AI

**Thời lượng:** 3 tuần · **Code:** [`code/ch06`](code/ch06)

Một script gọi model chạy tốt trên máy bạn. Đưa cho mười người dùng thì câu hỏi đổi hẳn: ai được gọi, ai được xem kết quả của ai, mạng đứt giữa chừng thì sao, việc chạy năm phút thì trả lời thế nào. Chương này trả lời từng câu bằng một dịch vụ nhỏ. "Model" ở đây là hàm sinh token **giả** ([`token_gia.py`](code/ch06/token_gia.py)), nên mọi số đo về nó là **mô phỏng**. Chương 07 thay bằng model thật.

**Sau chương này bạn có thể:**
- thiết kế vài endpoint với mã trạng thái đúng và kiểm đầu vào;
- chặn người này đọc dữ liệu của người kia;
- giao việc chạy lâu cho worker mà không mất việc và không ghi đè nhau;
- thử lại lỗi mạng mà không làm sự cố tệ thêm;
- trả kết quả dần bằng streaming và đo tải một server.

## 1. Vì sao AI engineer cần backend

Trong 12 tin tuyển dụng AI Engineer được khảo sát khi soạn giáo trình (25/12/2026), 6 tin nêu rõ kỹ năng backend hoặc API, và 8 tin nếu tính cả tích hợp hệ thống. Đọc con số này thận trọng: mẫu nhỏ, chọn theo tìm kiếm, nghiêng về senior, không đại diện cho thị trường.

**Từ đầu, một ví dụ.** Trình duyệt hoặc chương trình khác (*client*) gửi một **yêu cầu HTTP** tới chương trình của bạn (*server*):

```http
POST /jobs HTTP/1.1                 (phương thức và đường dẫn)
Authorization: Bearer <token>       (header: thông tin kèm theo)
Content-Type: application/json

{"prompt": "tóm tắt văn bản"}       (thân, sau một dòng trống)

HTTP/1.1 202 Accepted               (mã trạng thái của phản hồi)
Location: /jobs/<id>

{"id": "<id>", "status": "queued"}
```

Thiếu header `Content-Type`, dịch vụ này không đọc thân là JSON và trả 422. Mỗi cặp phương thức và đường dẫn gọi là một **endpoint**. Ta viết server bằng **FastAPI** (khai báo endpoint bằng hàm Python) và chạy nó bằng **uvicorn** (chương trình nhận kết nối mạng rồi gọi vào app). Chạy thử từ thư mục khóa. Bash:

```bash
export JOBS_DB=runs/jobs.db API_TOKENS=token-thu:an
mkdir -p runs
uvicorn api:app_from_env --factory --app-dir code/ch06
```

PowerShell:

```powershell
$env:JOBS_DB="runs/jobs.db"; $env:API_TOKENS="token-thu:an"
New-Item -ItemType Directory -Force runs
uvicorn api:app_from_env --factory --app-dir code/ch06
```

Mở `http://127.0.0.1:8000/docs`, bấm **Authorize**, nhập `token-thu` để gọi từng endpoint. Job gửi lên sẽ đứng ở `queued` cho tới khi bạn bật worker ở mục 6.

## 2. Hợp đồng API và mã trạng thái

**Hợp đồng** là lời hứa: gửi gì thì nhận gì. Client viết code dựa vào nó, nhất là vào mã trạng thái.

| Endpoint | Việc | Thành công | Lỗi |
|---|---|---|---|
| `POST /jobs` | Nhận một việc chạy lâu | 202, header `Location` (địa chỉ để hỏi kết quả) | 401, 409, 413, 422 |
| `GET /jobs/{id}` | Hỏi trạng thái, kết quả | 200 | 401, 404 |
| `GET /stream` | Nhận token dần | 200 | 401, 422 |
| `GET /healthz` | Server còn sống không | 200 | |

| Mã | Nghĩa | Client nên làm |
|---|---|---|
| 200 / 201 / 202 | Xong / đã tạo / đã nhận, sẽ làm sau | Đi tiếp |
| 400 / 422 | Yêu cầu sai cú pháp / sai nội dung | Sửa, đừng gửi lại y nguyên |
| 401 / 403 | Chưa biết bạn là ai / biết, nhưng không cho | Đăng nhập lại / dừng |
| 404 / 409 | Không có / xung đột với trạng thái hiện tại | Kiểm tra lại |
| 413 / 429 | Quá lớn / gọi quá nhiều | Thu nhỏ / chờ theo `Retry-After` |
| 500 / 502 / 503 / 504 | Lỗi phía server hoặc dịch vụ phía sau | Có thể thử lại, có chừng mực |

FastAPI trả 422 cho cả JSON hỏng cú pháp; nhiều API khác dùng 400 cho trường hợp đó.

**Hỏng kiểu gì:** trả `200 {"error": "..."}` thì client, công cụ giám sát và lớp retry đều tưởng là thành công. Trả 500 cho đầu vào sai thì client thử lại mãi một yêu cầu không bao giờ đúng.

## 3. Kiểm đầu vào ở biên

**Biên** là chỗ dữ liệu từ ngoài đi vào. Kiểm một lần ở đó, code bên trong không phải nghi ngờ nữa. Trong [`api.py`](code/ch06/api.py):

```python
class JobIn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    prompt: str = Field(min_length=1, max_length=2000)
    max_tokens: int = Field(default=50, ge=1, le=200)
```

Thư viện **Pydantic** đọc khai báo này và FastAPI tự trả 422 khi dữ liệu không khớp. Mặc định phản hồi 422 chép lại cả dữ liệu bạn gửi, và vài đầu vào dị dạng (nửa ký tự Unicode như `\ud800`) còn làm việc chép đó sập thành 500. `api.py` thay bằng phản hồi chỉ nói sai ở đâu và sai gì.

- `extra="forbid"`: gõ nhầm `max_token` thì báo lỗi. Không có nó, trường lạ bị bỏ qua âm thầm và client tưởng giới hạn của mình có hiệu lực.
- `strict=True`: `"5"` không tự biến thành `5`.
- `le=200`: thiếu trần, một yêu cầu `max_tokens=10**9` đốt hết ngân sách của bạn.

**Giới hạn kích thước thân** phải làm sớm hơn. `max_length` chỉ kiểm **sau khi** cả thân đã nằm trong bộ nhớ, nên một thân 2 GB vẫn làm server chết. Lớp `Bien` là một *middleware* (code bọc quanh mọi yêu cầu): nó đếm byte khi đọc và trả 413 ngay khi vượt 16 KiB.

## 4. Xác thực khác phân quyền

- **Xác thực** (authentication): bạn là ai. Ở đây là header `Authorization: Bearer <token>`. Server tra token ra tên người dùng. Chữ "token" ở đây là chuỗi bí mật để đăng nhập, khác với token của model (một mẩu chữ) ở mục 7.
- **Phân quyền** (authorization): người đó được làm gì với **đúng tài nguyên này**.

An và Bình đều có token hợp lệ. Nếu `GET /jobs/{id}` chỉ kiểm token, Bình có id job của An là đọc được. Lỗi này tên là *Broken Object Level Authorization*, đứng số 1 trong OWASP API Security Top 10 bản 2023. Test chỉ với một người dùng sẽ không bao giờ thấy nó.

```python
row = c.execute("SELECT * FROM jobs WHERE id = ? AND owner = ?", (job_id, owner)).fetchone()
```

Ba chi tiết:

- **404, không phải 403**, cho job của người khác. 403 xác nhận rằng id đó tồn tại.
- **So token bằng `secrets.compare_digest`.** Phép `==` dừng ở ký tự khác đầu tiên, nên thời gian trả lời có thể lộ dần token.
- **Id là UUID ngẫu nhiên**, không phải 1, 2, 3. Đây là lớp phụ, **không** thay cho kiểm quyền.

Sinh token thật bằng `secrets.token_urlsafe(32)`. `token-thu` chỉ dùng trên máy bạn: `compare_digest` không cứu được token dễ đoán. Token cố định trong biến môi trường đủ để học. Hệ thống thật chỉ lưu **bản băm** của token trong database (lộ database thì không lộ token), cho token hết hạn và thu hồi được, và chỉ nhận qua HTTPS.

## 5. Timeout, retry, jitter, idempotency

**Timeout.** Gọi một dịch vụ mà không đặt timeout thì một kết nối treo giữ luôn một luồng của bạn. Đủ nhiều kết nối treo, server đứng. Mọi lời gọi ra ngoài phải có timeout.

Nhưng timeout của thư viện HTTP thường tính cho **từng lần chờ dữ liệu**, không phải cả lời gọi. `httpx2` là thư viện gọi HTTP, có trong `requirements.txt`. Gọi `httpx2.get(url + "/stream?n=30", timeout=0.5)` (kèm header `Authorization`) vào dịch vụ của chương: các mẩu cách nhau 0,05 giây nên không lần chờ nào quá hạn, lời gọi kéo dài 1,8 giây và vẫn trả 200. Một server nhỏ giọt có thể giữ bạn mãi. Vì vậy cần thêm **hạn chót tổng** (*deadline*) do bạn tự đặt: `asyncio.timeout(...)` với code async, hoặc so đồng hồ sau mỗi mẩu khi đọc stream.

**Retry** (thử lại) cứu được lỗi thoáng qua, nhưng thử lại dở sẽ biến sự cố nhỏ thành lớn. [`retry.py`](code/ch06/retry.py) giữ năm luật:

1. **Có trần số lần.** Không có trần là vòng lặp vô hạn khi dịch vụ sập.
2. **Chỉ thử lại lỗi có thể tự khỏi:** lỗi mạng, timeout, 408, 429, 5xx. Lỗi 400 gửi lại vẫn là 400.
3. **Exponential backoff:** trần chờ gấp đôi mỗi lần (0,5 → 1 → 2 giây), để dịch vụ có thời gian hồi.
4. **Full jitter:** chờ một số **ngẫu nhiên** từ 0 đến `min(cap, base · 2^k)`, với `k` là 0, 1, 2… Không có nó, một nghìn client cùng lỗi sẽ cùng gọi lại đúng một lúc và đánh sập dịch vụ lần nữa.
5. **Tôn trọng `Retry-After`:** server bảo chờ bao lâu thì không gọi sớm hơn. Jitter được cộng **thêm** vào con số đó, vì mọi client cùng nhận "2" mà chờ đúng 2 giây thì lại về cùng lúc. Nếu server đòi hơn 60 giây, hàm bỏ cuộc và trả lỗi lên trên.

Chạy `python code/ch06/retry.py` (đồng hồ không ngủ thật, chỉ ghi lại số giây):

```text
503 hai lần rồi thành công gọi 3 lần, chờ [0.422, 0.758] -> ok
503 mãi                    gọi 4 lần, chờ [0.422, 0.758, 0.841] -> HTTP 503
429 kèm Retry-After: 2     gọi 2 lần, chờ [2.422] -> ok
400                        gọi 1 lần, chờ [] -> HTTP 400
```

**Nhưng thử lại có thể làm việc hai lần.** Bạn gửi `POST /jobs`, server tạo job xong, mạng đứt trước khi phản hồi về. Bạn không biết nó đã làm chưa. Gửi lại thì có hai job, hai lần trả tiền cho model.

**Idempotent** nghĩa là làm nhiều lần cũng như một lần. `GET` vốn vậy. `POST` thì cần giúp: client tự sinh một mã cho mỗi **ý định** và gửi trong header `Idempotency-Key`, giữ nguyên khi thử lại.

- Cùng khóa, cùng nội dung: server trả job cũ.
- Cùng khóa, khác nội dung: 409. Đó là lỗi của client, trả job cũ sẽ giấu nó.

Lỗi hay gặp nhất nằm ở phía client: sinh khóa **bên trong** hàm được thử lại, nên mỗi lần thử là một khóa mới và khóa trở nên vô dụng. Viết đúng (chạy trong `code/ch06`, với `url` và `token` của bạn):

```python
import uuid
import httpx2
from retry import retry_call

khoa = str(uuid.uuid4())  # MỘT lần cho một ý định, nằm NGOÀI hàm thử lại

def gui():
    r = httpx2.post(url + "/jobs", json={"prompt": "tóm tắt"}, timeout=10,
                    headers={"Authorization": f"Bearer {token}", "Idempotency-Key": khoa})
    r.raise_for_status()
    return r.json()["id"]

job_id = retry_call(gui)
```

Trong [`store.py`](code/ch06/store.py), ràng buộc `UNIQUE (owner, idem_key)` quyết định ai thắng. Cách "SELECT xem có chưa rồi INSERT" hỏng khi hai yêu cầu đến cùng lúc: cả hai đều thấy chưa có. Khóa tính riêng theo người dùng, để Bình không lấy được job của An bằng cách đoán khóa. Khóa ở bản này không hết hạn: job đã `failed` mà gửi lại cùng khóa vẫn nhận về đúng job `failed` đó. Muốn làm lại là một ý định mới, dùng khóa mới. Header `Idempotency-Key` là thói quen phổ biến, bản chuẩn hóa của IETF còn là **nháp**.

## 6. Việc chạy lâu: hàng đợi, lease, trạng thái

Tóm tắt một tài liệu dài mất vài phút. Giữ kết nối HTTP mở suốt thời gian đó rất mong manh: proxy (máy trung gian đứng giữa client và server) cắt, điện thoại đổi mạng, server khởi động lại. Cách làm: **ghi việc vào hàng đợi, trả 202 ngay**, một tiến trình khác (*worker*) làm dần, client hỏi lại bằng `GET` (sau 1 giây, rồi giãn dần tới vài giây một lần).

FastAPI có `BackgroundTasks` để chạy thêm việc sau khi trả lời. Nó chạy **trong tiến trình server**: khởi động lại là việc mất, không ai biết. Hợp cho việc phụ, mất cũng được. Ở đây hàng đợi là một bảng SQLite, sống sót qua khởi động lại và nhiều tiến trình cùng thấy.

Kho job là class `JobStore` trong [`store.py`](code/ch06/store.py); đối tượng của nó gọi là `store`. Các thao tác: `submit` ghi một job mới, `claim` cho worker xin một job, `finish` ghi kết quả, `fail` báo lỗi, `extend` xin thêm thời gian. `attempt` đếm số lần job đã được nhận. **Lease** là thời hạn một worker được giữ job (nói kỹ ở vấn đề 2).

```mermaid
stateDiagram-v2
    [*] --> queued: submit
    queued --> running: claim (attempt + 1)
    running --> done: finish
    running --> queued: lỗi tạm thời, chờ backoff
    running --> failed: lỗi vĩnh viễn hoặc hết lượt
    running --> running: hết lease, worker khác claim
```

**Vấn đề 1: hai worker nhận cùng một việc.** Nếu "SELECT job đang chờ" rồi mới "UPDATE thành đang làm", cả hai có thể chọn cùng một dòng ở giữa hai câu. Ta gộp làm **một câu lệnh**, SQLite chỉ cho một người ghi tại một thời điểm:

```sql
UPDATE jobs SET status = 'running', worker = ?, attempt = attempt + 1, lease_until = ?
WHERE id = (SELECT id FROM jobs WHERE status IN ('queued', 'running')
              AND CASE status WHEN 'queued' THEN run_after ELSE lease_until END <= ?
            ORDER BY created_at, id LIMIT 1)
RETURNING *
```

Cột `run_after` là giờ sớm nhất một job đang chờ được nhận; phần backoff bên dưới dùng tới nó.

**Vấn đề 2: worker chết giữa chừng.** Job kẹt ở `running` mãi. Vì vậy worker không "lấy hẳn" job mà chỉ **thuê** nó một thời hạn, gọi là **lease**. Hết hạn mà chưa xong, worker khác nhận lại.

**Vấn đề 3: worker chậm tỉnh lại.** w1 treo quá hạn, w2 nhận lại và làm xong, rồi w1 tỉnh và ghi đè kết quả cũ. Chặn bằng `attempt`: `finish`, `fail` và `extend` chỉ ghi khi job còn `running` **và** `worker` **và** `attempt` đều khớp. Tên worker chưa đủ, vì chính w1 có thể nhận lại job của mình ở lượt sau.

`python code/ch06/store.py`, với đồng hồ giả để không phải chờ thật (hai dòng cuối của đầu ra được bàn ở mục 8):

```text
gửi hai lần cùng khóa     : cùng một job = True
w1 nhận job               : attempt=1
sau 10 giây, w2 xin việc  : None
sau 35 giây, w2 xin việc  : attempt=2
w1 tỉnh lại và finish     : False
w2 finish                 : True
kết quả được lưu          : kết quả mới
binh đọc job của an       : None
```

**Worker gồm ba mảnh**, đều trong [`worker.py`](code/ch06/worker.py). *Handler* là hàm của bạn: nhận một job, làm việc, trả kết quả. `run_once` làm một vòng: `claim` một job, gọi handler, rồi `finish` hoặc `fail`. `chay_mai` gọi `run_once` lặp lại, hết việc thì ngủ một giây. Handler hỏng thì worker in loại lỗi, file và dòng, không in message.

### Chạy thật: API và worker

Giữ server ở mục 1 đang chạy. Mở terminal thứ hai, cũng trong thư mục khóa:

```bash
python code/ch06/worker.py --db runs/jobs.db
```

Gửi một job ở `/docs` rồi gọi `GET /jobs/{id}` vài lần: `queued` → `running` → `done`. Handler ở đây là **mô phỏng**: mỗi mẩu 0,2 giây, nên 50 mẩu mất khoảng 10 giây. Sau đó gửi job nữa và **đóng hẳn terminal của worker** khi nó đang làm. Bật worker lại: job vẫn `running` cho tới khi lease (30 giây) hết, rồi được làm lại với `attempt` bằng 2. `Ctrl+C` dừng worker gọn gàng; job đang dở cũng chờ hết lease như vậy.

Nếu bạn đã tạo `runs/jobs.db` bằng một bản code cũ hơn, hãy xóa file đó: `CREATE TABLE IF NOT EXISTS` không thêm cột mới vào bảng có sẵn.

### Việc dài hơn lease

Đây là chỗ dễ hỏng nhất. Handler chạy 40 giây, lease 30 giây, có hai worker: w2 nhận lại ở giây 30, w1 xong ở giây 40 nhưng không được ghi, rồi w1 lại nhận ở giây 60… Hết lượt thì job thành `failed`, dù việc đã làm xong nhiều lần và lần nào cũng tốn tiền. Chạy một worker thì không thấy lỗi này, thêm worker thứ hai mới thấy.

- **Việc gồm nhiều bước:** gọi `store.extend(job, lease_s)` sau mỗi bước (gọi là *heartbeat*). Nhận `False` thì dừng ngay, vì lượt này không còn là của bạn. Mỗi bước phải ngắn hơn lease.
- **Việc là một lời gọi dài không chen vào được:** đặt lease dài hơn hạn chót tổng của handler.

`run_once` chỉ đưa `job` cho handler, nên `store` đi vào qua một hàm bao ngoài. Phần lõi của `xu_ly_gia` trong `worker.py`:

```python
def xu_ly_gia(store: JobStore, lease_s: float, giay_moi_mau: float):
    def handler(job: Job) -> str:
        mau = []
        for i in range(job.payload.get("max_tokens", 50)):
            time.sleep(giay_moi_mau)  # một bước của công việc
            if not store.extend(job, lease_s):
                raise MatLuot  # job đã thuộc về người khác: dừng
            mau.append(TU[i % len(TU)])  # TU: danh sách từ giả
        return " ".join(mau)

    return handler
```

Lease càng dài thì càng lâu mới phát hiện worker chết. Heartbeat cho bạn cả hai: lease ngắn, việc dài.

### Thử lại job cũng cần backoff

Trả job lỗi về hàng đợi ngay thì mọi lượt cháy hết trong tích tắc, và một phút sự cố của model biến cả hàng đợi thành `failed`. Vì vậy `fail` đặt `run_after`, và `claim` bỏ qua job chưa tới giờ. `run_once` **hẹn** job quay lại sau một khoảng ngẫu nhiên từ 0 đến 10, 20, 40… giây (trần 600); trong lúc đó worker vẫn làm job khác.

Được thử mấy lượt thì đủ? `max_tries` là số lượt tối đa của một job. `python code/ch06/worker.py --mo-phong` cho 20 job gặp sự cố 60 giây (**mô phỏng**, đồng hồ giả):

```text
max_tries=3: số job done trên 20, qua 3 seed = [0, 0, 0]
max_tries=5: số job done trên 20, qua 3 seed = [19, 18, 18]
max_tries=8: số job done trên 20, qua 3 seed = [20, 20, 20]
```

Nên mặc định là 8: bảy lần chờ, trần cộng lại 1.230 giây, trung bình khoảng 10 phút. Đó là số trung bình, nên sự cố dài gần bằng mức đó đã bắt đầu làm mất job; chọn số này theo sự cố bạn muốn sống sót. Bản này chưa có nút chạy lại job `failed`: client gửi job mới với khóa mới.

**Lỗi nào đáng thử lại?** Luật 2 ở mục 5 vẫn áp dụng. `run_once` đánh `failed` ngay với HTTP 4xx (trừ 408, 429) và `ValueError`, `TypeError`, `KeyError`: chạy lại sẽ hỏng y như cũ. Kết quả không trả được thành JSON (`set`, `NaN`) cũng vậy. Lỗi lạ thì được coi là tạm thời, vì thử thừa rẻ hơn mất việc. Riêng `JSONDecodeError` được thử lại: model có thể trả đúng ở lần sau.

Mọi lỗi sinh ra khi **đọc đầu ra của model** (thiếu trường, sai kiểu, `ValidationError` của Pydantic vốn là `ValueError`) có thể khỏi ở lần sau, nhưng `run_once` không phân biệt được chúng với lỗi trong code của bạn. Handler phải tự đổi loại lỗi:

```python
try:
    tom_tat = json.loads(text)["tom_tat"]
except (KeyError, TypeError, ValueError) as e:
    raise RuntimeError("không đọc được đầu ra của model") from e  # run_once sẽ thử lại
```

**Đừng retry hai tầng.** `retry_call` 4 lần nằm trong handler được chạy 8 lượt là 32 lời gọi cho một job (bài 6). Trong worker, hãy chọn một tầng. Nếu vẫn dùng `retry_call`, nhớ rằng nó có thể ngủ tới 60 giây theo `Retry-After`, dài hơn lease 30 giây.

### Giao việc ít nhất một lần

Worker có thể làm xong việc rồi chết **trước** khi kịp `finish`. Hệ thống không phân biệt được với chết trước khi làm, nên sẽ giao lại. Đây là **at-least-once**: không mất việc, nhưng có thể làm trùng. Hệ quả: handler của bạn phải idempotent. `python code/ch06/worker.py`:

```text
w1 chết giữa chừng   : status=running
w2 xin việc ngay     : False
w2 xin việc sau lease: True
cuối cùng            : status=done attempt=2
tác dụng phụ kiểu nối thêm : 2 lần
tác dụng phụ theo khóa     : 1 lần
```

"Gửi email" hay "cộng tiền" kiểu nối thêm sẽ xảy ra hai lần. Ghi theo `job.id` (ghi đè, hoặc gửi `job.id` làm Idempotency-Key cho dịch vụ kia) thì chỉ một lần.

Job làm **chết** worker (ví dụ hết bộ nhớ) không bao giờ gọi được `fail`. `run_once` chặn bằng cách đánh `failed` khi `attempt` vượt `max_tries`. Gọi thẳng `claim` mà không kiểm điều này thì job đó quay vòng mãi.

## 7. Streaming SSE

Model sinh từng token. Đợi đủ rồi mới trả thì người dùng nhìn màn hình trống. **Streaming** gửi từng mẩu ngay khi có. **Server-Sent Events (SSE)** là định dạng văn bản đơn giản cho việc này: phản hồi để mở, mỗi sự kiện kết thúc bằng một dòng trống. Một sự kiện trông như `data: {"text": "mẩu "}` kèm một dòng trống. Dòng `id:` và `event:` là tùy chọn.

Bốn điều dễ sai:

- **Mã hóa mẩu bằng JSON.** Một ký tự xuống dòng trong token sẽ phá khung.
- **Có sự kiện kết thúc.** Không có `done`, client không phân biệt được "xong" với "đứt giữa chừng".
- **Lỗi giữa luồng không đổi được mã trạng thái**, vì 200 đã gửi đi. Gửi `event: error`, và client phải xử lý nó.
- **Proxy có thể gom phản hồi lại**, làm streaming biến mất mà code vẫn "đúng". Kiểm trên đúng đường đi thật.

`/stream` chỉ nhận số lượng `n`. Đừng đưa prompt vào query: access log ghi cả URL. API thật dùng `POST` với prompt trong thân. API `EventSource` có sẵn của trình duyệt chỉ gửi được `GET` và không đặt được header `Authorization`, nên client thường đọc luồng bằng `fetch`.

**Khi đường truyền đứt** (những thứ bản này chưa làm):

- Server gửi `id:` cho mỗi mẩu nhưng chưa hỗ trợ nối lại bằng header `Last-Event-ID`.
- `EventSource` tự kết nối lại khi luồng đóng. Dùng nó với dịch vụ kiểu này, model có thể sinh lại từ đầu và bạn trả tiền lần nữa.
- Khi phải chờ lâu giữa hai mẩu, cần gửi dòng `: ping` định kỳ để proxy không cắt.

Đừng đưa token đăng nhập vào query để lách giới hạn header của `EventSource`. FastAPI bản dùng khi soạn có sẵn `fastapi.sse.EventSourceResponse`; chương viết tay để bạn thấy định dạng.

`TestClient` của FastAPI gom đủ phản hồi rồi mới trả, nên test bằng nó qua cả khi streaming đã hỏng. [`test_stream.py`](code/ch06/test_stream.py) bật uvicorn thật và kiểm mẩu đầu đến sớm hơn hẳn mẩu cuối.

## 8. Lưu trữ: transaction, index, khi nào rời SQLite

**Transaction** là một nhóm thao tác ghi mà hoặc xảy ra trọn vẹn, hoặc không gì cả. Ví dụ tạo đơn rồi trừ tiền, với ràng buộc số dư không âm:

```python
c = sqlite3.connect(path, isolation_level=None)
c.execute("BEGIN IMMEDIATE")
try:
    c.execute("INSERT INTO don VALUES ('an', ?)", (gia,))
    c.execute("UPDATE vi SET du = du - ? WHERE ten = 'an'", (gia,))  # CHECK (du >= 0)
    c.execute("COMMIT")
except sqlite3.IntegrityError:
    c.execute("ROLLBACK")  # không đủ tiền: đơn vừa thêm cũng biến mất
except BaseException:
    c.execute("ROLLBACK")  # lỗi khác: nếu bỏ sót, transaction còn mở và giữ quyền ghi
    raise
```

Không có transaction, đơn hàng ở lại mà tiền không bị trừ. Trong `store.py`, mỗi thao tác ghi gói trong một câu lệnh, tự nó đã là một transaction.

Hai bẫy của SQLite trong Python:

- Mặc định, module `sqlite3` **tự mở** transaction trước câu ghi. Quên `commit()` rồi đóng kết nối là thay đổi mất, không báo gì. `store.py` tránh bằng `isolation_level=None`: mỗi câu tự commit, trừ khi bạn viết `BEGIN`.
- `BEGIN` thường chỉ xin quyền ghi ở câu ghi đầu tiên. Nếu bạn đọc, người khác ghi chen vào, rồi bạn mới ghi, SQLite báo `database is locked` **ngay lập tức**, `busy_timeout` không cứu được. Đọc rồi ghi thì dùng `BEGIN IMMEDIATE` để giữ quyền ghi từ đầu.

**Mức cô lập** nói transaction này thấy gì từ transaction khác. SQLite xếp các lượt ghi thành hàng. PostgreSQL cho ghi song song và mặc định là *Read Committed*, nên kiểu "đọc rồi ghi" cần khóa dòng bằng `SELECT ... FOR UPDATE`.

Hai thiết lập cần cho nhiều người cùng dùng: **WAL** (người đọc không chặn người ghi) và **busy_timeout** (đang có người ghi thì chờ). WAL sinh thêm file `-wal` và `-shm` bên cạnh database. Sao lưu bằng cách chép riêng file `.db` khi đang chạy có thể thiếu dữ liệu; hãy dùng backup API (`Connection.backup`).

**Index** là mục lục giúp tìm dòng mà không đọc cả bảng. Đừng đoán, hãy hỏi database bằng `EXPLAIN QUERY PLAN`. Hai dòng cuối của `store.py`:

```text
kế hoạch claim: SEARCH jobs USING INDEX sqlite_autoindex_jobs_1 (id=?) | SCALAR SUBQUERY 1 | SCAN jobs USING INDEX jobs_open
kế hoạch get  : SEARCH jobs USING INDEX sqlite_autoindex_jobs_1 (id=?)
```

`SEARCH` là nhảy thẳng tới dòng cần. `SCAN ... USING INDEX jobs_open` là đi dọc index theo thứ tự cũ nhất trước và dừng ở dòng hợp lệ đầu tiên. `jobs_open` là **partial index**, chỉ chứa job `queued` và `running`, nên `claim` không phải lội qua hàng triệu job đã xong.

**Khi nào rời SQLite** (thường sang PostgreSQL): server và worker nằm trên **nhiều máy** (đừng đặt file SQLite trên ổ mạng); ghi đồng thời nhiều đến mức `busy_timeout` hay hết hạn; cần bản dự phòng và phân quyền ở tầng database. Một máy, lưu lượng vừa phải thì SQLite là lựa chọn tốt, ít thứ để hỏng.

## 9. def và async def, đo tải, đọc p95

Server `async` có một **event loop**: một luồng duy nhất, luân phiên giữa các yêu cầu mỗi khi một yêu cầu gặp `await` (đang chờ, nhường lượt).

FastAPI chạy hàm `def` trên một luồng trong threadpool (mặc định khoảng 40 luồng), nên code chặn như SQLite không sao. Hàm `async def` chạy ngay trên event loop, nên chỉ đúng khi mọi chỗ chờ đều là `await`.

`async def` mà gọi `time.sleep` hay một thư viện đồng bộ là giữ luôn event loop: **mọi** yêu cầu khác đứng chờ, kể cả `/healthz`. [`loadtest.py`](code/ch06/loadtest.py) chứng minh bằng server thật. Một lần chạy trên máy soạn chương (số của bạn sẽ khác):

```text
60 yêu cầu, 20 cùng lúc, mỗi yêu cầu chặn 100 ms
/chan-def    tổng  0.59 s
  yêu cầu    n=60  p50=  124.1 ms  p95=  263.9 ms
  /healthz   n=31  p50=    2.5 ms  p95=  180.0 ms
/chan-async  tổng  6.44 s
  yêu cầu    n=60  p50= 2087.2 ms  p95= 2143.7 ms
  /healthz   n=320 p50= 3253.0 ms  p95= 5994.3 ms
/stream      20 mẩu giả mỗi lượt, 10 lượt cùng lúc
  mẩu đầu    n=20  p50=  198.5 ms  p95=  232.6 ms
  toàn bộ    n=20  p50= 1305.5 ms  p95= 1357.0 ms
```

- Cùng 100 ms **chờ**: bản `def` chờ song song, bản `async def` xếp hàng một, tổng xấp xỉ 60 × 100 ms. Việc nặng CPU thì khác: các luồng Python tranh nhau GIL (khóa chỉ cho một luồng chạy Python tại một lúc), nên `def` không làm nó nhanh hơn. Đưa việc đó sang worker ở tiến trình khác.
- `/healthz` không làm gì cả mà p95 còn chậm hơn chính yêu cầu bị chặn: phần lớn lượt thăm dò chỉ được trả lời khi đợt tải gần xong. Còn 2 giây của mỗi yêu cầu là 20 × 100 ms xếp hàng. Trên hệ thống thật, bộ giám sát sẽ tưởng server chết và khởi động lại nó.
- Streaming (**mô phỏng**): người dùng thấy chữ đầu tiên sớm hơn nhiều so với lúc xong. Đo cả hai.

Threadpool cũng có đáy. Khi cả 40 luồng bị treo, `/healthz` (là `async def`) vẫn trả ngay, còn mọi endpoint cần đăng nhập đứng chờ, vì hàm xác thực cũng là `def`. Giám sát báo khỏe trong khi dịch vụ đã đứng. Đó là lý do thật của timeout và hạn chót ở mục 5.

**Đọc phân vị.** p50 là trung vị. p95 là mức mà 95% yêu cầu nhanh hơn hoặc bằng. Trung bình che mất nhóm chậm. p95 của 60 mẫu chỉ dựa vào khoảng 3 mẫu chậm nhất, nên dao động mạnh giữa các lần chạy. Các dòng chỉ vài chục mẫu (như n=20 ở phần streaming) còn yếu hơn, p95 chỉ dựa vào 1–2 mẫu: đọc để minh họa, đừng so sánh. Muốn nói tới p99 cần khoảng 1000 mẫu trở lên.

**Hai bẫy khi đo.** Nếu bộ đo đợi câu trước trả lời mới gửi câu sau, lúc server đứng nó cũng ngừng gửi và bỏ sót chính đoạn xấu nhất. Vì vậy `loadtest.py` gửi `/healthz` theo lịch cố định. Đo trên cùng một máy cũng khiến bộ đo tranh CPU với server.

## 10. Bí mật và log

**Bí mật** (token, API key) lấy từ biến môi trường hoặc trình quản lý bí mật, không viết trong code. Đã commit lên Git thì coi như lộ: xóa file không đủ vì lịch sử còn giữ, phải **thu hồi và cấp mới**.

**Log** để trả lời "chuyện gì đã xảy ra với yêu cầu này". Mỗi yêu cầu có một `request_id`, trả về trong header `X-Request-ID` để người dùng báo lỗi kèm theo nó, kể cả khi lỗi là 500.

- **Ghi:** id, phương thức, **mẫu** đường dẫn (`/jobs/{job_id}`), mã, thời gian. Khi có exception thì thêm loại lỗi, file và dòng.
- **Không ghi:** token, thân, prompt, kết quả, message của exception. Log thường được giữ lâu và nhiều người đọc được. Vì vậy middleware tự bắt exception rồi tự trả 500: để mặc thì phản hồi 500 thiếu header, còn traceback của server chép nguyên message, có thể chứa prompt. Với lỗi của job, `GET /jobs/{id}` và database cũng chỉ có tên loại lỗi.
- **Đổi lại:** gỡ lỗi khó hơn. Cần message đầy đủ thì gửi vào nơi được kiểm soát quyền.

Access log mặc định của uvicorn vẫn ghi URL đầy đủ, gồm cả query. Đó là thêm một lý do để dữ liệu nhạy cảm không nằm trong URL.

## 11. Lỗi thường gặp

| Lỗi | Cách sửa |
|---|---|
| Chỉ kiểm token, không kiểm chủ sở hữu | Lọc theo `owner` ngay trong truy vấn, test bằng hai người dùng |
| `async def` gọi code chặn | Dùng `def`, hoặc thư viện async |
| Retry mọi lỗi, không jitter | Chỉ lỗi thoáng qua, có trần, full jitter |
| Retry ở cả ba lớp | Chọn một lớp chịu trách nhiệm thử lại (bài 6) |
| SELECT rồi UPDATE để nhận việc | Một câu `UPDATE ... RETURNING` |
| Handler dài hơn lease | Gọi `extend` giữa các bước, hoặc lease dài hơn hạn chót |
| Thử lại job ngay, ít lượt | Backoff, đủ lượt để sống qua sự cố |
| Sinh Idempotency-Key bên trong hàm thử lại | Sinh một lần, ở ngoài |
| Tin timeout của thư viện HTTP là hạn chót tổng | Tự đặt deadline |

## 12. Bài tập

Lời giải ở [loi-giai/ch06.md](loi-giai/ch06.md). Code lời giải không sửa file chương.

**★ Cơ bản**

1. Chọn mã trạng thái và giải thích cho 8 tình huống: (a) thiếu token; (b) token đúng nhưng người dùng thường gọi endpoint quản trị; (c) xem job của người khác; (d) `max_tokens` là `-1`; (e) thân 5 MB; (f) cùng Idempotency-Key, nội dung khác; (g) gọi lần thứ 101 trong một phút khi hạn mức là 100; (h) database đang bảo trì.
2. Thêm phân trang bằng **cursor** cho danh sách job của một người, mới nhất trước. Job mới đến giữa hai trang không được làm lặp hay sót.
3. `retry_call` với `tries=4`, `base=0.5`, `cap=8` chờ tối đa tổng cộng bao lâu, khi server không gửi `Retry-After`? Tính tay rồi kiểm bằng code.

**★★ Vận dụng**

4. Giới hạn tốc độ theo người dùng bằng **token bucket**, test bằng đồng hồ giả. Trả 429 kèm `Retry-After`.
5. Cho phép hủy job một cách an toàn. Worker đang làm phải dừng được và không ghi đè trạng thái đã hủy.
6. Ba lớp gọi nhau, mỗi lớp thử tối đa 3 lần, dịch vụ đáy luôn lỗi. Đáy bị gọi bao nhiêu lần? Mô phỏng rồi sửa.
7. Client ngắt kết nối giữa luồng thì server phải ngừng sinh token. Chứng minh bằng test qua server thật. Gợi ý: đưa một generator biết đếm vào `create_app(..., sinh=...)`, chạy uvicorn trên một luồng phụ, kiểm khối `finally`.

**★★★ Thử thách** (chọn ít nhất một bài)

8. Chuyển kho job sang PostgreSQL. Test tranh chấp phải vẫn qua.
9. Chạy nhiều tiến trình worker, giết ngẫu nhiên giữa chừng, và chứng minh không mất việc.

## 13. Cổng kiểm tra

Nửa ngày, được đọc tài liệu chính thức, không chép code chương. Dựng một dịch vụ nhận việc chạy lâu.

- [ ] Gửi việc trả 202, hỏi trạng thái được, đầu vào sai bị từ chối ở biên.
- [ ] Người này không xem được việc của người kia, có test với hai người dùng.
- [ ] Gửi lại cùng Idempotency-Key không tạo việc thứ hai, kể cả khi nhiều luồng gửi cùng lúc.
- [ ] Giết worker giữa chừng, việc vẫn hoàn thành; lượt cũ không ghi đè được.
- [ ] Test tranh chấp dùng nhiều kết nối trên cùng một database, và chạy `pytest` 5 lần liên tiếp đều qua.
- [ ] Handler dài gấp ba lần lease, hai worker cùng chạy: việc vẫn `done`, chỉ một lượt.
- [ ] Dịch vụ phía sau hỏng một phút: không job nào thành `failed`.
- [ ] Trả lời được: "Handler của bạn chạy hai lần thì chuyện gì xảy ra?"

## 14. Tài liệu chính

Đều miễn phí, mở kiểm ngày 25/12/2026.

- FastAPI: [bước đầu](https://fastapi.tiangolo.com/tutorial/first-steps/), [`def` và `async def`](https://fastapi.tiangolo.com/async/), [bảo mật](https://fastapi.tiangolo.com/tutorial/security/), [SSE](https://fastapi.tiangolo.com/tutorial/server-sent-events/).
- [MDN: mã trạng thái HTTP](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Status).
- [Nháp IETF về header Idempotency-Key](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/) (chưa phải chuẩn).
- [AWS: Exponential Backoff and Jitter](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/).
- [Google SRE: Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/): retry và deadline làm sự cố lan ra thế nào.
- [Google SRE: Monitoring Distributed Systems](https://sre.google/sre-book/monitoring-distributed-systems/): đo gì, vì sao cần phân vị.
- SQLite: [transaction](https://www.sqlite.org/lang_transaction.html), [WAL](https://www.sqlite.org/wal.html), [backup](https://www.sqlite.org/backup.html).
- [PostgreSQL: SELECT](https://www.postgresql.org/docs/current/sql-select.html), xem `SKIP LOCKED` (bản `current` đổi theo phiên bản mới).
- [OWASP: Broken Object Level Authorization](https://api-security.owasp.org/editions/2023/en/0xa1-broken-object-level-authorization/) (bản 2023).

---
[← 05 Transformer và LLM](05-transformer-llm.md) · [Mục lục](README.md) · [07 Ứng dụng LLM →](07-ung-dung-llm.md)
