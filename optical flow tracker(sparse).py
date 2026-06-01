import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import matplotlib.patches as patches
from datetime import datetime
import os


class OpticalFlowWithBox:
    def __init__(self, save_video=True, output_path=None):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Error: Cannot open camera")
            exit()

        # پارامترهای تشخیص نقاط و ردیابی
        self.feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7)
        self.lk_params = dict(winSize=(15,15), maxLevel=2,
                              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

        # متغیرهای وضعیت
        self.bbox = None            # جعبه انتخاب شده (x,y,w,h)
        self.start_point = None     # نقطه شروع کشیدن
        self.points = None          # نقاط دنبال شونده (N,2)
        self.prev_gray = None       # فریم خاکستری قبلی
        self.tracking = False       # آیا ردیابی فعال است؟

        # ===== Video Writer =====
        self.save_video = save_video
        self.video_writer = None
        self.frame_count = 0
        
        # تنظیم نام خروجی
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"opticalflow_{timestamp}.mp4"
        self.output_path = output_path

        # GUI
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(12, 8))
        plt.subplots_adjust(bottom=0.15)

        # خواندن فریم اول برای گرفتن ابعاد
        ret, frame = self.cap.read()
        if not ret:
            print("Cannot read frame")
            self.cap.release()
            exit()
        
        self.frame_height, self.frame_width = frame.shape[:2]
        self.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.im = self.ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.ax.set_title("✏️ Draw a box around object → Click START → Record for LinkedIn", fontsize=12)
        self.ax.axis('off')

        # مستطیل برای نمایش جعبه
        self.rect_patch = patches.Rectangle((0,0), 0, 0, linewidth=2, edgecolor='red', facecolor='none')
        self.ax.add_patch(self.rect_patch)

        # دکمه Start/Stop
        ax_btn = plt.axes([0.35, 0.03, 0.15, 0.08])
        self.btn = Button(ax_btn, '▶ Start')
        self.btn.on_clicked(self.toggle_tracking)
        
        # دکمه ضبط ویدیو
        ax_record = plt.axes([0.55, 0.03, 0.15, 0.08])
        self.btn_record = Button(ax_record, '🔴 Record')
        self.btn_record.on_clicked(self.toggle_recording)
        
        # وضعیت ضبط
        self.is_recording = False
        self.recording_status_text = self.ax.text(10, 30, "", fontsize=14, 
                                                   color='red', weight='bold',
                                                   bbox=dict(facecolor='black', alpha=0.7))

        # رویدادهای ماوس
        self.fig.canvas.mpl_connect('button_press_event', self.on_press)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.fig.canvas.mpl_connect('button_release_event', self.on_release)

        # تایمر برای به‌روزرسانی فریم (30 FPS)
        self.interval = 33  # میلی‌ثانیه (حدود 30 FPS)
        self.timer = self.fig.canvas.new_timer(interval=self.interval)
        self.timer.add_callback(self.update_frame)
        self.timer.start()
        
        print("=" * 50)
        print("🎯 Optical Flow Tracker with Video Recording")
        print("=" * 50)
        print("📌 Instructions:")
        print("   1. Drag mouse to draw a box around object")
        print("   2. Click 'Start' to begin tracking")
        print("   3. Click '🔴 Record' to start/stop video recording")
        print(f"📹 Video will be saved to: {self.output_path}")
        print("=" * 50)

    def init_video_writer(self):
        """راه‌اندازی VideoWriter"""
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.video_writer = cv2.VideoWriter(
            self.output_path,
            fourcc,
            30,  # 30 FPS برای خروجی
            (self.frame_width, self.frame_height)
        )
        print(f"✅ Video recording started: {self.output_path}")

    def write_frame(self, frame):
        """ذخیره فریم با bounding box"""
        if not self.is_recording or self.video_writer is None:
            return
        
        # رسم bounding box روی فریم برای ذخیره
        frame_copy = frame.copy()
        
        if self.bbox is not None:
            x, y, w, h = [int(v) for v in self.bbox]
            cv2.rectangle(frame_copy, (x, y), (x + w, y + h), (0, 255, 255), 2)
            
            # اضافه کردن متن وضعیت
            status = "TRACKING" if self.tracking else "SELECTING"
            cv2.putText(frame_copy, f"Optical Flow - {status}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # اضافه کردن تعداد نقاط
            if self.points is not None:
                cv2.putText(frame_copy, f"Points: {len(self.points)}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # اضافه کردن timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(frame_copy, timestamp, (10, frame.shape[0] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        self.video_writer.write(frame_copy)
        self.frame_count += 1

    def toggle_recording(self, event):
        """شروع/توقف ضبط ویدیو"""
        if not self.is_recording:
            self.is_recording = True
            self.init_video_writer()
            self.btn_record.label.set_text('⏹ Stop')
            self.btn_record.color = 'red'
            print("🔴 Recording started...")
        else:
            self.is_recording = False
            if self.video_writer:
                self.video_writer.release()
                self.video_writer = None
            self.btn_record.label.set_text('🔴 Record')
            self.btn_record.color = 'lightgray'
            print(f"⏹ Recording stopped. Saved: {self.output_path}")

    def on_press(self, event):
        if event.inaxes != self.ax or event.button != 1 or self.tracking:
            return
        self.start_point = (int(event.xdata), int(event.ydata))
        self.bbox = None

    def on_motion(self, event):
        if self.start_point is None or self.tracking or event.inaxes != self.ax:
            return
        x1, y1 = self.start_point
        x2, y2 = event.xdata, event.ydata
        if x2 is None or y2 is None:
            return
        x = min(x1, x2)
        y = min(y1, y2)
        w = abs(x2 - x1)
        h = abs(y2 - y1)
        self.bbox = (x, y, w, h)
        self.rect_patch.set_xy((x, y))
        self.rect_patch.set_width(w)
        self.rect_patch.set_height(h)
        self.fig.canvas.draw_idle()

    def on_release(self, event):
        if event.button == 1 and self.bbox is not None:
            self.start_point = None

    def toggle_tracking(self, event):
        if not self.tracking:
            if self.bbox is None:
                print("⚠️ First draw a box!")
                return
            self.detect_points_in_bbox()
            if self.points is not None and len(self.points) > 0:
                self.tracking = True
                self.btn.label.set_text('⏹ Stop')
                print(f"✅ Tracking started with {len(self.points)} points")
            else:
                print("❌ No points found inside the box")
        else:
            self.tracking = False
            self.points = None
            self.btn.label.set_text('▶ Start')
            print("⏹ Tracking stopped")

    def detect_points_in_bbox(self):
        """تشخیص نقاط کلیدی فقط داخل bbox جاری"""
        if self.bbox is None:
            return
        x, y, w, h = [int(v) for v in self.bbox]
        mask = np.zeros_like(self.prev_gray, dtype=np.uint8)
        mask[y:y+h, x:x+w] = 255
        pts = cv2.goodFeaturesToTrack(self.prev_gray, mask=mask, **self.feature_params)
        if pts is not None:
            self.points = pts.reshape(-1, 2)
        else:
            self.points = None

    def update_frame(self):
        """تابع تایمر: هر بار یک فریم جدید می‌خواند و ردیابی یا نمایش را انجام می‌دهد"""
        ret, frame = self.cap.read()
        if not ret:
            return
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.tracking and self.points is not None and len(self.points) > 0:
            # ردیابی نقاط با Optical Flow
            pts_to_track = self.points.reshape(-1, 1, 2).astype(np.float32)
            new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, pts_to_track, None, **self.lk_params)
            good_new = new_pts[status == 1].reshape(-1, 2)
            
            if len(good_new) > 0:
                self.points = good_new
                # به‌روز کردن جعبه دور نقاط
                x_min = int(max(0, min(self.points[:, 0])))
                y_min = int(max(0, min(self.points[:, 1])))
                x_max = int(min(self.frame_width, max(self.points[:, 0])))
                y_max = int(min(self.frame_height, max(self.points[:, 1])))
                self.bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
                self.rect_patch.set_xy((x_min, y_min))
                self.rect_patch.set_width(x_max - x_min)
                self.rect_patch.set_height(y_max - y_min)
            else:
                print("❌ All points lost, stopping tracking")
                self.tracking = False
                self.points = None
                self.btn.label.set_text('▶ Start')
            
            self.prev_gray = gray.copy()

        # نمایش فریم
        display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # رسم نقاط سبز
        if self.tracking and self.points is not None:
            for (x, y) in self.points:
                cv2.circle(display, (int(x), int(y)), 3, (0, 255, 0), -1)
        
        # به‌روزرسانی متن وضعیت ضبط
        if self.is_recording:
            self.recording_status_text.set_text(f"🔴 RECORDING ({self.frame_count} frames)")
            self.recording_status_text.set_color('red')
        else:
            self.recording_status_text.set_text("⚪ Not recording")
            self.recording_status_text.set_color('gray')
        
        self.im.set_data(display)
        self.fig.canvas.draw_idle()
        
        # ذخیره فریم برای ویدیو (قبل از رسم نقاط matplotlib)
        if self.is_recording:
            self.write_frame(frame)

    def run(self):
        plt.show(block=True)
        # پاکسازی نهایی
        if self.video_writer:
            self.video_writer.release()
            print(f"✅ Final video saved: {self.output_path}")
        self.cap.release()
        plt.close()


if __name__ == "__main__":
    # 🔥 فعال کردن ضبط ویدیو با نام خودکار
    app = OpticalFlowWithBox(
        save_video=True,
        output_path=f"opticalflow_demo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    )
    app.run()