# METRIX — Local dataset and starter baseline audit (3.19 Know When to Stop)

**โครงการ:** METRIX — Reliability-Aware Microstructure Analysis (dFRYX LAB)
วันที่ตรวจในเครื่อง: 16 ธันวาคม 2026 (เวลาไทย)
ขอบเขต: ตรวจไฟล์ใน repo `METRIX` (`G:\michack3-work`) เท่านั้น ไม่ดาวน์โหลดข้อมูลเพิ่ม ไม่ฝึกโมเดล และไม่ปรับพารามิเตอร์ใด ๆ เพื่อใช้กับ outer test

หลักฐานแบบเครื่องอ่านได้: [`audit-evidence.json`](audit-evidence.json)
สคริปต์ตรวจซ้ำ: [`../scripts/audit_local.py`](../scripts/audit_local.py)

## วิธีรันซ้ำ

```powershell
cd <repo-root>
python scripts/audit_local.py
```

สคริปต์จะ exit เป็น 0 เมื่อ checksum ผ่านครบ, ไฟล์ประมวลผลครบ, และตัวเลข baseline ใน `results\public` กับ `results\public_otsu` ตรงกับ `docs\baseline-results.md`

## ผลตรวจไฟล์ดิบ

| รายการ | ผล |
|---|---|
| รายการ checksum ใน `data\raw\checksums.json` | 98 |
| SHA-256 ตรงกับที่บันทึกไว้ | 98 / 98 |
| ไฟล์ไม่ตรงหรือหายไป | 0 |
| องค์ประกอบของ 98 รายการ | ภาพ 48 PNG, mask 48 PNG, `Classes.txt` 1, `Metadata_All_Samples.xlsx` 1 |
| ไฟล์ทั้งหมดใน `data\raw` | 99 (รวม `checksums.json` เอง) |

## ผลตรวจข้อมูลประมวลผล

| รายการ | ผล |
|---|---|
| จำนวน ROI | 12 |
| จำนวน specimen | 3: AsCast, Q980_0h_WC, Q980_9h_AC |
| ROI ต่อ specimen | 4, 4, 4 |
| วิวต่อ ROI | 4: `bse_low`, `bse_high`, `se_low`, `se_high` |
| ภาพประมวลผล `.npy` | 48 ไฟล์ รูปร่าง 1024 x 1024 |
| label `.npy` | 12 ไฟล์ รูปร่าง 1024 x 1024 dtype bool ค่า 0 หรือ 1 |
| dwell ของ `bse_low` และ `se_low` | 0.3 หรือ 0.5 ไมโครวินาที ตามแต่ละ acquisition |
| dwell ของ `bse_high` และ `se_high` | 10 ไมโครวินาที |
| ไฟล์ประมวลผลที่ขาด | 0 |

## ผลตรวจ baseline เทียบเอกสารทางการ

ตัวเลขทั้งหมดอ่านจาก `results\public\summary.json` (fitted) และ `results\public_otsu\summary.json` (Otsu) ที่รันด้วย upgrade fraction 0.5, tolerance 5 pp, random seed 17 และ `--abstain` ตรงกับ `docs\baseline-results.md`

| นโยบาย | MAE fitted (pp) | Coverage fitted | MAE Otsu (pp) | Coverage Otsu | Cost proxy |
|---|---:|---:|---:|---:|---:|
| Training mean | 14.26 | 1.00 | 14.26 | 1.00 | 419,430.4 |
| Always low | 20.06 | 1.00 | 15.67 | 1.00 | 419,430.4 |
| Always high | 20.97 | 1.00 | 14.41 | 1.00 | 10,905,190.4 |
| Random upgrade seed 17 | 19.48 | 1.00 | 14.43 | 1.00 | 5,662,310.4 |
| Quality gate | 22.35 | 1.00 | 15.09 | 1.00 | 5,662,310.4 |
| Quality gate + abstain | 50.90 | 0.0833 | 35.33 | 0.3333 | 5,662,310.4 |

หมายเหตุ: สำหรับแถว abstain ค่า MAE คือ conditional MAE ของ ROI ที่ถูก accept ตามเอกสาร `docs/baseline-results.md` ไม่ใช่ MAE ของทุก ROI ส่วน cost proxy คือ dwell คูณจำนวนพิกเซลของ distinct view ที่ขอ ไม่ใช่เวลาจริงหรือ electron dose

## Diagnostic เพิ่มเติมและข้อจำกัดที่ต้องรายงาน

`results\diagnostics\summary.json` มาจาก `scripts\diagnose_views.py` ซึ่งเป็น evaluator-only diagnostic หลังรัน baseline ใช้ held-out predictions และ held-out labels ของทั้ง 12 ROI

| วิธี | วิว | MAE (pp) | Bias (pp) | Mean IoU | ภายใน 5 pp |
|---|---|---:|---:|---:|---:|
| Fitted | bse_low | 20.06 | +7.62 | 0.446 | 3 / 12 |
| Fitted | bse_high | 20.97 | +9.27 | 0.497 | 2 / 12 |
| Fitted | se_low | 28.61 | +26.13 | 0.352 | 1 / 12 |
| Fitted | se_high | 20.41 | +15.14 | 0.422 | 1 / 12 |
| Otsu | bse_low | 15.67 | +6.61 | 0.480 | 3 / 12 |
| Otsu | bse_high | 14.41 | +5.41 | 0.566 | 4 / 12 |
| Otsu | se_low | 22.88 | +22.26 | 0.361 | 1 / 12 |
| Otsu | se_high | 30.78 | +30.58 | 0.417 | 1 / 12 |

Oracle เลือกวิวที่ดีที่สุดต่อ ROI: fitted เฉลี่ย 9.78 pp และ Otsu เฉลี่ย 9.72 pp โดยได้ภายใน 5 pp 6 / 12 ROI ทั้งสองวิธี

ข้อจำกัดสำคัญ: diagnostic นี้เปิดดู held-out outcomes แล้ว จึงเป็น exploratory ไม่ใช่ outer test ที่ยังไม่เคยเห็น ต้องไม่ใช้ตัวเลขนี้เลือกฟีเจอร์หรือ threshold ของ policy และในรายงานส่งมอบต้องระบุตรง ๆ ว่า outer outcomes ถูกตรวจใน diagnostic มาก่อน การเลือกวิธีสุดท้ายต้องล็อกจาก training folds เท่านั้นก่อนรันประเมิน outer รอบสุดท้าย
