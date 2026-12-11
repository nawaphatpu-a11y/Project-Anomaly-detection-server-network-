# ระบบตรวจจับความผิดปกติของเซิร์ฟเวอร์/เครือข่าย (Anomaly Detection Prototype)

## 1) Install

```bash
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

## 2) Run pipeline offline

```bash
python generate_data.py          # -> data/raw/metrics.csv
python etl.py                    # -> data/processed/metrics_clean.csv
python train_model.py            # -> predictions.csv, models/isolation_forest.joblib, scale_params.json, replay_sample.csv
python evaluate.py               # -> evaluation_report.csv, recall_by_anomaly_type.csv, cause_diagnosis_report.csv, evaluation_scatter.png
```

`generate_data.py` ใช้ `--seed` และ `--start` ผลจึงซ้ำได้ทุกครั้งที่รัน

`train_model.py` แบ่ง train/test ตามเวลาแยกทีละ server 
แล้วเทรน Isolation Forest ตัวสุดท้ายจากข้อมูล**ทั้งหมด**แยกอีกรอบสำหรับ deploy จริง benchmark เทียบ 4 วิธี
Isolation Forest, LOF, Z-score, IQR ทุกวิธีใช้ชุดฟีเจอร์เดียวกัน (ยกเว้น LOF ที่ใช้ trend แบบ normalize)

### Role baseline และ role_z

แต่ละ role มีค่าปกติต่างกัน `etl.py` คำนวณ `*_role_z` ห่างจากค่ามัธยฐานของ role ตัวเองกี่ MAD โดย fit จาก train เท่านั้น
และเก็บ baseline ไว้ในไฟล์โมเดล (`role_baselines`)

**`role_z` ใช้วินิจฉัยสาเหตุเท่านั้น ไม่ใช่ input ของโมเดล** เพราะวัดผลแล้วว่าทำให้โมเดลใช้กับข้อมูลจากแหล่งอื่นไม่ได้
(ผลเฉลี่ย 5 seed ใน `data/processed/robustness_sweep.csv`):

| Isolation Forest | F1 บน test split | F1 บนชุดอิสระ | precision บนชุดอิสระ |
|---|---|---|---|
| ไม่มี role_z| 0.860 | 0.719 (0.418–0.865) | 0.670 |
| มี role_z | 0.905 | 0.096 (0.086–0.108) | 0.051 |

role_z ให้ F1 ในข้อมูลชุดเดียวกันดีขึ้นเล็กน้อย แต่ baseline ของ role ใน generator ต่างจากข้อมูลแหล่งอื่นนิดเดียว
ค่านี้ก็พุ่งทุกแถวและโมเดล flag เกือบทั้งหมด

## 3) Run test

```bash
pytest tests/ -v
```

มี GitHub Actions (`.github/workflows/tests.yml`) รันเทสต์ชุดนี้อัตโนมัติทุกครั้งที่ push

## 7) เหตุผลของการออกแบบ (Design decisions)

- **แบ่ง train/test ตามเวลา แยกทีละ server:** anomaly ถูกแทรกเป็นช่วงต่อเนื่อง 6–20 แถว การสุ่มแบ่งแถวจะทำให้แถวของเหตุการณ์เดียวกัน
  ไปอยู่ทั้ง train และ test (data leakage) ผลวัดจึงดีเกินจริง
- **fit ตัวปรับสเกลและ baseline จาก train เท่านั้น** (min-max, mean/std, median/MAD) ไม่ใช้ข้อมูล test ช่วยตั้งเกณฑ์ตัวเอง
- **Data Error กับ True Anomaly แยกกัน:** ค่าที่เป็นไปไม่ได้ (CPU > 100, ค่าติดลบ) เป็นความผิดพลาดของระบบเก็บข้อมูล ETL แทนด้วย NaN แล้วเติมด้วย
  forward-fill ต่อ server ส่วน True Anomaly (`is_anomaly = 1`) ห้ามลบ เพราะเป็นสิ่งที่ใช้ประเมินผล
- **ไม่ normalize `hour` และ `day_of_week`:** เคยทดสอบ normalize แล้ว F1 ของ LOF ลดจาก 0.605 เหลือ 0.304 เพราะ `hour` ที่มี scale ใหญ่ช่วยจัดกลุ่มเพื่อนบ้านตามช่วงเวลา
- **ฟีเจอร์ trend (`response_time_dev_from_roll`, หน้าต่าง 12 จุด):** anomaly แบบ RESPONSE_DEGRADATION ค่อยๆ ไต่ขึ้น ฟีเจอร์ที่ดูค่าทีละจุดมองไม่เห็นช่วงต้นของเหตุการณ์
  recall ของประเภทนี้จึงต่ำกว่า CPU_SPIKE/NETWORK_SURGE ในทุกโมเดล
- **`contamination = 0.03`** ตั้งตามสัดส่วน anomaly ที่ฝังไว้ ในระบบจริงไม่ทราบค่านี้ จึงเป็นสมมติฐานที่ต้องปรับตามสภาพแวดล้อม
- **median/MAD สำหรับ role baseline** ทนต่อ anomaly ที่ปนอยู่ในข้อมูล (~3%) ได้ดีกว่า mean/std
- **ไม่ใช้ `role_z` เป็น input ของโมเดล** ดูหัวข้อ role_z ด้านบน
- **ให้คะแนนแบบ batch:** dashboard ให้คะแนนทุก reading ของแต่ละรอบในการเรียกโมเดลครั้งเดียว (เดิมเรียกทีละแถว ช้ากว่าราว 19 เท่าเมื่อวัด 20 แถว)
- **รายการ dropdown ต้องคงที่:** Streamlit ถือว่า dropdown ที่ตัวเลือกหรือข้อความของตัวเลือกเปลี่ยนเป็น widget ตัวใหม่ แล้วรีเซ็ตค่าที่เลือก
  จึงไม่ใส่สถานะสดในข้อความของตัวเลือก และเก็บค่าที่เลือกไว้ใน session แยกต่างหาก
- **ผลลัพธ์ทั้งหมดอิงข้อมูลจำลอง:** label มาจาก generator ที่เราเขียนเอง ผลจึงบอกว่าโมเดลจับรูปแบบที่ตั้งใจฝังได้ไหม ไม่ได้พิสูจน์ประสิทธิภาพบนระบบจริง
