# Cover Quotes – widget quote cho Galaxy Z Fold

Widget Android (Jetpack Glance) hiện quote trên màn hình chính hoặc **màn hình ngoài** của Z Fold.

## Tính năng
- **Quote**: thêm / sửa / xoá, thêm nhiều quote một lần (mỗi dòng một quote, tác giả sau ` - ` hoặc `|`), chạm một quote để hiện ngay lên widget.
- **Giao diện**: 13 font hệ thống, cỡ chữ quote và tác giả, tự co chữ cho vừa khung, đậm, nghiêng, căn lề, dấu ngoặc kép, bật/tắt tác giả, 5 kiểu nền, độ đậm nền, bo góc, khoảng đệm. Có khung xem trước.
- **Lịch đổi**: tắt, 15 / 30 phút, 1 / 2 / 3 / 6 / 12 giờ, 1 ngày; ngẫu nhiên hoặc lần lượt; nút đổi ngay.
- Chạm vào widget để đổi quote.

## Build & cài
Mở thư mục này bằng Android Studio rồi bấm Run, hoặc:
```
./gradlew assembleDebug
adb install app/build/outputs/apk/debug/app-debug.apk
```

## Đặt widget lên màn hình ngoài
1. Gập máy, giữ ngón tay trên một chỗ trống của màn hình ngoài › **Widgets** › **Cover Quotes**.
2. Nếu đang bật *Settings › Home screen › Cover screen mirroring*, widget đặt ở màn hình trong sẽ tự xuất hiện ở ngoài.
3. Nếu thấy quote không tự đổi: *Settings › Apps › Cover Quotes › Battery › Unrestricted*.

## Cấu trúc
- `data/` – model, quote mặc định, `QuoteRepo` (DataStore)
- `widget/QuoteWidget.kt` – giao diện widget (Glance) và thao tác chạm để đổi quote
- `widget/Scheduler.kt` – WorkManager tự đổi quote định kỳ
- `ui/` – app cài đặt (Jetpack Compose, Material 3)
