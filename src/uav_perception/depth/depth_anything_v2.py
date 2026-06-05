"""
Depth Anything V2 单目深度估计

使用 Depth Anything V2-Small (ViT-S) 从单张 RGB 图像估计深度图。
输出伪点云供势场法避障使用。
"""
import numpy as np
from typing import Optional, Tuple


class DepthEstimator:
    """
    Depth Anything V2 单目深度估计器。

    使用 PyTorch 加载 DAv2-Small 权重，从 RGB 图像生成深度图。

    用法:
        estimator = DepthEstimator()
        depth_map = estimator.infer(rgb_image)        # (H, W) uint16
        point_cloud = estimator.depth_to_pointcloud(depth_map, fx, fy, cx, cy)
    """

    def __init__(self, model_path: str = "depth_anything_v2_vits.pth",
                 device: Optional[str] = None):
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.model_path = model_path
        self.loaded = False

    def load(self):
        """加载 DAv2 模型"""
        if self.loaded:
            return
        try:
            import torch

            # 根据 backbone 选择
            if "vits" in self.model_path:
                repo = "depth-anything/Depth-Anything-V2-Small"
            elif "vitb" in self.model_path:
                repo = "depth-anything/Depth-Anything-V2-Base"
            elif "vitl" in self.model_path:
                repo = "depth-anything/Depth-Anything-V2-Large"
            else:
                repo = "depth-anything/Depth-Anything-V2-Small"

            self.model = torch.hub.load(repo, "DepthAnything_V2", pretrained=True)
            self.model.to(self.device)
            self.model.eval()
            self.loaded = True
            print(f"Depth Anything V2 loaded: {self.model_path} on {self.device}")

        except Exception as e:
            print(f"Error loading Depth Anything V2: {e}")
            print("Falling back to simple depth estimation")
            self.loaded = True  # 阻止重复尝试

    def infer(self, rgb_image: np.ndarray) -> np.ndarray:
        """
        从 RGB 图像推理深度图。

        Args:
            rgb_image: (H, W, 3) uint8 BGR 或 RGB

        Returns:
            depth_map: (H, W) float32, 相对深度值 (0=近, 1=远)
        """
        self.load()

        if self.model is not None:
            try:
                import torch
                import cv2

                # 转 RGB
                if rgb_image.shape[-1] == 3 and rgb_image.dtype == np.uint8:
                    img = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB) if rgb_image.size > 0 else rgb_image
                else:
                    img = rgb_image

                # 推理
                with torch.no_grad():
                    depth = self.model.infer_image(img)

                return depth.astype(np.float32)

            except Exception as e:
                print(f"DAv2 inference failed: {e}")

        # Fallback: 简单梯度模拟 (无模型时用于测试)
        gray = np.mean(rgb_image, axis=2) if rgb_image.ndim == 3 else rgb_image
        gy, gx = np.gradient(gray.astype(np.float32))
        depth = np.sqrt(gx**2 + gy**2)
        depth = depth / (depth.max() + 1e-6)
        return depth.astype(np.float32)

    def depth_to_pointcloud(self, depth_map: np.ndarray,
                            fx: float, fy: float,
                            cx: float, cy: float,
                            max_depth: float = 50.0) -> np.ndarray:
        """
        深度图 → 伪点云 (相机坐标系)

        Args:
            depth_map: (H, W) 相对深度
            fx, fy, cx, cy: 相机内参
            max_depth: 深度截断 (米)

        Returns:
            points: (N, 3) 点云 [x, y, z]  (z=深度方向)
        """
        h, w = depth_map.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))

        # 相对深度 → 绝对深度 (假定 max_depth 对应 depth_map.max())
        depth_abs = depth_map * max_depth / (depth_map.max() + 1e-6)

        z = depth_abs
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy

        points = np.stack([x, y, z], axis=-1).reshape(-1, 3)

        # 过滤: 深度为 0 的点 + 超出范围的点
        mask = (z > 0.1) & (z < max_depth)
        return points[mask.reshape(-1)]

    def get_obstacle_distances(self, depth_map: np.ndarray,
                               roi: Optional[Tuple] = None,
                               num_zones: int = 5) -> dict:
        """
        从深度图提取障碍物距离信息 (供势场法使用)。

        将图像分为 num_zones 个扇形区域, 返回每个区域的最小深度。

        Args:
            depth_map: (H, W) 深度图
            roi: (x1, y1, x2, y2) 感兴趣区域
            num_zones: 水平分区数

        Returns:
            {"zones": [min_depth_zone0, ...], "min_depth": float}
        """
        h, w = depth_map.shape

        if roi:
            x1, y1, x2, y2 = roi
            depth_map = depth_map[y1:y2, x1:x2]
            h, w = depth_map.shape

        zone_width = w // num_zones
        zone_depths = []

        for i in range(num_zones):
            zone = depth_map[:, i * zone_width:(i + 1) * zone_width]
            zone_depths.append(float(zone.min()))

        return {
            "zones": zone_depths,
            "min_depth": float(depth_map.min()),
            "mean_depth": float(depth_map.mean()),
        }
