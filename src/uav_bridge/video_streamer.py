"""
视频推流模块

使用 GStreamer 将 Gazebo 相机图像推流到地面站 (RTSP)。
"""
import subprocess
import platform
from typing import Optional


class VideoStreamer:
    """
    GStreamer RTSP 视频推流器。

    Phase 1: 由于仿真在本地运行，可直接通过 ROS2 topic 获取图像。
    此模块为 Phase 5 (实机) 预留，用于机载相机 → 地面站的 RTSP 推流。

    用法:
        streamer = VideoStreamer()
        streamer.start_rtsp_server(port=8554)
    """

    def __init__(self, width: int = 1920, height: int = 1080, fps: int = 30):
        self.width = width
        self.height = height
        self.fps = fps
        self.process: Optional[subprocess.Popen] = None

    def build_pipeline(self, port: int = 8554, bitrate_kbps: int = 4000) -> str:
        """
        构建 GStreamer pipeline。

        Jetson 硬件编码:
          nvarguscamerasrc → nvv4l2h264enc → rtph264pay → udpsink

        CPU 软编码 (仿真):
          videotestsrc → x264enc → rtph264pay → udpsink
        """
        if platform.machine() in ('aarch64', 'armv7l'):
            # Jetson: NVENC 硬件编码
            pipeline = (
                f"nvarguscamerasrc ! "
                f"video/x-raw(memory:NVMM),width={self.width},height={self.height},framerate={self.fps}/1 ! "
                f"nvv4l2h264enc bitrate={bitrate_kbps*1000} ! "
                f"h264parse ! rtph264pay config-interval=1 pt=96 ! "
                f"udpsink host=127.0.0.1 port={port}"
            )
        else:
            # 仿真: 从 ROS2 topic 读取 (通过 appsink)
            # 此处为简化版，实际使用时通过 ros_gz_bridge + appsink 获取
            pipeline = (
                f"videotestsrc pattern=ball ! "
                f"video/x-raw,width={self.width},height={self.height},framerate={self.fps}/1 ! "
                f"x264enc bitrate={bitrate_kbps} speed-preset=ultrafast tune=zerolatency ! "
                f"h264parse ! rtph264pay config-interval=1 pt=96 ! "
                f"udpsink host=127.0.0.1 port={port}"
            )

        return pipeline

    def start_rtsp_server(self, port: int = 8554) -> bool:
        """启动 RTSP 推流"""
        pipeline = self.build_pipeline(port)
        try:
            self.process = subprocess.Popen(
                ["gst-launch-1.0", "-e"] + pipeline.split(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"RTSP streaming started on port {port}")
            return True
        except FileNotFoundError:
            print("GStreamer not found. Install: sudo apt install gstreamer1.0-tools")
            return False
        except Exception as e:
            print(f"Failed to start RTSP: {e}")
            return False

    def stop(self):
        """停止推流"""
        if self.process:
            self.process.terminate()
            self.process = None
            print("RTSP streaming stopped")
