import numpy as np
from scipy.spatial import cKDTree

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point

# ==========================================
# CONFIGURATION CLASS
# ==========================================
class PipelineConfig:
    """
    Holds parameters for the point cloud processing pipeline.
    You can add, change or remove any of the parameters here.
    """
    def __init__(self):
        # Topic settings
        self.topic = '/oakd/points' # Topic containing the pointcloud
        
        # Voxel Downsampling
        self.voxel_size = 0.02
        
        # Passthrough/Box Filter (Min/Max XYZ)
        self.box_min = np.array([-1.0, -0.6, 0.2]) 
        self.box_max = np.array([ 1.0,  0.6, 2.0]) 

        # Plane RANSAC
        self.floor_dist = 0.02
        self.target_normal = np.array([0, 1, 0]) # Assuming Y-up for floor
        self.normal_thresh = 0.85
        
        # Cylinder RANSAC
        self.cyl_radius = 0.055
        self.max_cylinders = 3  

# ==========================================
# VISUALIZER CLASS
# ==========================================
class CylinderVisualizer:
    """
    Handles the creation and publishing of RViz MarkerArrays to represent 
    detected cylinders.
    """
    def __init__(self, publisher):
        self.pub_markers = publisher

    def create_cylinder_marker(self, center, radius, rgb, marker_id, frame_id):
        m = Marker()
        m.header.frame_id = frame_id
        m.id = marker_id
        m.type = Marker.CYLINDER
        m.action = Marker.ADD
        
        m.pose.position.x = float(center[0])
        m.pose.position.y = float(0.0) # Snap to floor level for visualization
        m.pose.position.z = float(center[2])
        
        # Rotate cylinder to stand upright
        m.pose.orientation.x = 0.7071
        m.pose.orientation.y = 0.0
        m.pose.orientation.z = 0.0
        m.pose.orientation.w = 0.7071
        
        m.scale.x = float(radius * 2.0)
        m.scale.y = float(radius * 2.0)
        m.scale.z = 0.4 
        
        m.color.r = float(rgb[0])
        m.color.g = float(rgb[1])
        m.color.b = float(rgb[2])
        m.color.a = 0.8
        return m

    def publish_viz(self, cylinders, frame_id):
        ma = MarkerArray()
        # Clear previous markers
        clear_marker = Marker()
        clear_marker.action = Marker.DELETEALL
        ma.markers.append(clear_marker)

        for i, (model, rgb, name) in enumerate(cylinders):
            center, _, radius = model
            marker = self.create_cylinder_marker(center, radius, rgb, 2000 + i, frame_id)
            ma.markers.append(marker)
        
        self.pub_markers.publish(ma)

# ==========================================
# PIPELINE LOGIC 
# ==========================================
class CylinderPipeline:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
    
    def rgb_to_hsv(self, r, g, b):
        """
        Converts a single RGB point to HSV color space.
        
        :param r: Red component (0.0 - 1.0)
        :param g: Green component (0.0 - 1.0)
        :param b: Blue component (0.0 - 1.0)
        :return: Tuple (h, s, v) where H is [0, 360], S and V are [0, 1]
        """
        mx = max(r, g, b)
        mn = min(r, g, b)
        df = mx - mn
        
        # Calculate Hue
        if mx == mn:
            h = 0
        elif mx == r:
            h = (60 * ((g - b) / df) + 360) % 360
        elif mx == g:
            h = (60 * ((b - r) / df) + 120) % 360
        elif mx == b:
            h = (60 * ((r - g) / df) + 240) % 360
            
        # Calculate Saturation
        s = 0 if mx == 0 else (df / mx)
        
        # Calculate Value
        v = mx
        
        return h, s, v

    def get_neighbors(self, pts, queries, k=15):
        """
        Calculates k-nearest neighbors using a KDTree.
        
        :param pts: The source point cloud (Nx3).
        :param queries: The points for which we want neighbors (Mx3).
        :param k: Number of neighbors to find.
        :return: Indices of neighbors in the 'pts' array.
        """
        if len(pts) < k: return None
        tree = cKDTree(pts)
        _, idxs = tree.query(queries, k=k)
        return idxs

    def box_filter(self, pts, colors):
        """
        Removes points outside the specified XYZ bounding box.

        :param pts: Input XYZ array (Nx3).
        :param colors: Input RGB array (Nx3).
        :return: Tuple of (filtered_pts, filtered_colors).
        """
        mask = np.all((pts >= self.cfg.box_min) & (pts <= self.cfg.box_max), axis=1)

        filtered_pts = pts[mask]
        filtered_colors = colors[mask]

        return filtered_pts, filtered_colors

    def downsample(self, pts, colors):
        """
        Reduces point cloud density using a voxel grid approach.
        
        Implementation Hint: Convert points to integer coordinates by dividing 
        by voxel_size, then use np.unique to find one point per voxel.
        """
        voxel_coords = np.floor(pts / self.cfg.voxel_size).astype(np.int32)
        _, unique_idx = np.unique(voxel_coords, axis=0, return_index=True)
        return pts[unique_idx], colors[unique_idx]

    def estimate_normals(self, pts, k=15):
        """
        Estimates a surface normal for every point.
        
        Implementation Hint: 
        1. For each point, find k-neighbors.
        2. Compute the Singular Value Decomposition (SVD), using np.linalg.svd, of the centered neighbors.
        3. The normal is the eigenvector corresponding to the smallest eigenvalue.
        """
        idxs = self.get_neighbors(pts, pts, k=k)
        normals = np.zeros_like(pts)
        for i, neighbors in enumerate(idxs):
            neighborhood = pts[neighbors]
            centered = neighborhood - neighborhood.mean(axis=0)
            _, _, Vt = np.linalg.svd(centered)
            normals[i] = Vt[-1]  
        return normals

    def find_plane_ransac(self, pts, iters=100):
        """
        Fits a plane model (ax + by + cz + d = 0) to the cloud using RANSAC.
        
        Implementation Hint: 
        1. Sample 3 random points to define a plane.
        2. Calculate the normal and check if it aligns with self.cfg.target_normal.
        3. Count how many points are within self.cfg.floor_dist of the plane.
        4. Return the model with the most inliers.
        """
        best_inliers = None
        best_model = None
        n = len(pts)
        for _ in range(iters):
            idx = np.random.choice(n, 3, replace=False)
            p0, p1, p2 = pts[idx]
            normal = np.cross(p1 - p0, p2 - p0)
            norm_len = np.linalg.norm(normal)
            if norm_len < 1e-6:
                continue
            normal /= norm_len
            # Check normal aligns with floor direction (Y-up)
            if abs(np.dot(normal, self.cfg.target_normal)) < self.cfg.normal_thresh:
                continue
            d = -np.dot(normal, p0)
            dists = np.abs(pts @ normal + d)
            inliers = np.where(dists < self.cfg.floor_dist)[0]
            if best_inliers is None or len(inliers) > len(best_inliers):
                best_inliers = inliers
                best_model = (normal, d)

        return best_model, best_inliers
    
    def euclidean_cluster(self, pts, tol=0.1, min_size=50):
        tree = cKDTree(pts)
        visited = np.zeros(len(pts), dtype=bool)
        clusters = []
        for i in range(len(pts)):
            if visited[i]:
                continue
            queue = [i]
            cluster = []
            while queue:
                idx = queue.pop()
                if visited[idx]:
                    continue
                visited[idx] = True
                cluster.append(idx)
                neighbors = tree.query_ball_point(pts[idx], tol)
                queue.extend(neighbors)
            if len(cluster) >= min_size:
                clusters.append(np.array(cluster))
        return clusters

    def find_single_cylinder(self, pts, normals, iters=300):
        """
        Fits a cylinder model to the remaining points using RANSAC.

        Implementation Hint:
        1. Sample 2 points and their normals.
        2. The cylinder axis is roughly the cross product of the two normals.
        3. Check axis alignment with the vertical.
        4. Project points and find distance to the axis; compare to self.cfg.cyl_radius.
        """
        best_inliers = None
        best_model = None
        n = len(pts)
        vertical = np.array([0.0, 1.0, 0.0])
        for _ in range(iters):
            idx = np.random.choice(n, 2, replace=False)
            n1, n2 = normals[idx[0]], normals[idx[1]]
            axis = np.cross(n1, n2)
            axis_len = np.linalg.norm(axis)
            if axis_len < 1e-6:
                continue
            axis /= axis_len
            if abs(np.dot(axis, vertical)) < 0.7:
                continue
            p0 = pts[idx[0]]
            vecs = pts - p0
            proj = (vecs @ axis)[:, None] * axis
            perp = vecs - proj
            dists = np.linalg.norm(perp, axis=1)
            inliers = np.where(np.abs(dists - self.cfg.cyl_radius) < 0.008)[0]

            # Filter 1: minimum inlier count
            if len(inliers) < 30:
                continue

            # Filter 2: inliers must span a reasonable height
            height_span = pts[inliers][:, 1].max() - pts[inliers][:, 1].min()
            if height_span < 0.05:
                continue

            # Filter 3: inliers must wrap around the axis (angular spread)
            angles = np.arctan2(perp[inliers, 2], perp[inliers, 0])
            angle_spread = np.max(angles) - np.min(angles)
            if angle_spread < np.pi / 2:
                continue

            if best_inliers is None or len(inliers) > len(best_inliers):
                best_inliers = inliers
                center = pts[inliers].mean(axis=0)
                best_model = (center, axis, self.cfg.cyl_radius)

        return best_model, best_inliers
    
    def classify_color(self, avg_rgb):
        r, g, b = avg_rgb
        h, s, v = self.rgb_to_hsv(r, g, b)
        if s < 0.2:  # Achromatic — unlikely for these cylinders
            return "unknown", (0.5, 0.5, 0.5)
        if (h < 15 or h > 345):
            return "red", (1.0, 0.0, 0.0)
        elif 30 < h < 150:
            return "green", (0.0, 1.0, 0.0)
        elif 200 < h < 260:
            return "blue", (0.0, 0.0, 1.0)
        elif 300 < h < 345 and s < 0.6:  # Bonus: pink
            return "pink", (1.0, 0.5, 0.7)
        return "unknown", (0.5, 0.5, 0.5)

# ==========================================
# ROS NODE
# ==========================================
class CylinderProcessorNode(Node):
    def __init__(self):
        super().__init__('cylinder_processor_node')
        self.cfg = PipelineConfig()
        self.pipeline = CylinderPipeline(self.cfg)
        
        # Publishers for debugging the pipeline stages in RViz
        self.pub_stage0 = self.create_publisher(PointCloud2, 'pipeline/stage0_box', 10)
        self.pub_stage3 = self.create_publisher(PointCloud2, 'pipeline/stage3_candidates', 10)
        
        # Marker publisher for the final detection results
        marker_pub = self.create_publisher(MarkerArray, 'viz/detections', 10)
        self.visualizer = CylinderVisualizer(marker_pub)
        
        self.sub = self.create_subscription(PointCloud2, self.cfg.topic, self.listener_callback, 10)
        
    def numpy_to_pc2_rgb(self, pts, colors, frame_id):
        """
        Converts Nx3 XYZ coordinates and Nx3 RGB color arrays into a ROS 2 PointCloud2 message.
        
        This utility handles the conversion of floating-point spatial data and the packing
        of three 8-bit color channels (R, G, B) into a single 32-bit float field, which is 
        the standard format for RGB point clouds in ROS and RViz.

        :param pts: A numpy array of shape (N, 3) containing [x, y, z] coordinates.
        :param colors: A numpy array of shape (N, 3) containing [r, g, b] values (0.0 to 1.0).
        :param frame_id: The TF frame string (e.g., 'camera_link') for the message header.
        :return: A sensor_msgs/PointCloud2 message ready for publishing.
        """
        msg = PointCloud2()
        msg.header.frame_id, msg.height, msg.width = frame_id, 1, len(pts)
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian, msg.point_step, msg.is_dense = False, 16, True
        msg.row_step = 16 * len(pts)
        c = (np.clip(colors, 0, 1) * 255).astype(np.uint32)
        rgb_packed = (255 << 24) | (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]
        data = np.hstack([pts.astype(np.float32), rgb_packed.view(np.float32).reshape(-1, 1)])
        msg.data = data.tobytes()
        return msg
    
    def listener_callback(self, msg):
        """
        Main ROS Callback. Orchestrates the flow from PointCloud2 to Cylinder detection.
        """
        frame_id = msg.header.frame_id
        stride = msg.point_step // 4 
        raw_data = np.frombuffer(msg.data, dtype=np.float32).reshape(-1, stride)
        
        # 1. Extraction: Get XYZ points and Filter NaNs
        pts = raw_data[:, :3]
        finite_mask = np.all(np.isfinite(pts), axis=1)
        pts = pts[finite_mask]
        
        # 2. Color Extraction: Decode packed float32 RGB values
        rgb_uint32 = raw_data[finite_mask, 4].view(np.uint32)
        raw_colors = np.vstack([
            ((rgb_uint32 >> 16) & 0xFF) / 255.0, # Red
            ((rgb_uint32 >> 8) & 0xFF) / 255.0,  # Green
            (rgb_uint32 & 0xFF) / 255.0          # Blue
        ]).T

        # TODO: Implement the call sequence:
        pts_box, colors_box = self.pipeline.box_filter(pts, raw_colors)
        pts_v, colors_v = self.pipeline.downsample(pts_box, colors_box)
        # ...
        
        # Final detections format: list of ((center, axis, radius), rgb_color, name)
        plane_model, plane_inliers = self.pipeline.find_plane_ransac(pts_v)

        # Guard against None
        if plane_inliers is not None:
            mask = np.ones(len(pts_v), dtype=bool)
            mask[plane_inliers] = False
            pts_no_floor = pts_v[mask]
            colors_no_floor = colors_v[mask]
        else:
            pts_no_floor = pts_v
            colors_no_floor = colors_v

        detected_cylinders = []

        clusters = self.pipeline.euclidean_cluster(pts_no_floor)
        for cluster_idx in clusters:
            cluster_pts = pts_no_floor[cluster_idx]
            cluster_colors = colors_no_floor[cluster_idx]

            if len(cluster_pts) < 15:  # not enough pts for normal estimation
                continue
            
            normals = self.pipeline.estimate_normals(cluster_pts)
            cyl_model, cyl_inliers = self.pipeline.find_single_cylinder(cluster_pts, normals)

            if cyl_model is None or cyl_inliers is None or len(cyl_inliers) < 20:
                continue
            
            # Classify color using only the inlier points
            avg_color = cluster_colors[cyl_inliers].mean(axis=0)
            color_name, color_rgb = self.pipeline.classify_color(avg_color)

            r, g, b = avg_color
            h, s, v = self.pipeline.rgb_to_hsv(r, g, b)
            #print(f"Cylinder avg RGB: {avg_color}, HSV: h={h:.1f} s={s:.2f} v={v:.2f}")

            detected_cylinders.append((cyl_model, color_rgb, color_name))

            if len(detected_cylinders) >= self.cfg.max_cylinders:
                break


        
        self.pub_stage0.publish(self.numpy_to_pc2_rgb(pts_box, colors_box, frame_id))
        self.pub_stage3.publish(self.numpy_to_pc2_rgb(pts_no_floor, colors_no_floor, frame_id))
        
        self.visualizer.publish_viz(detected_cylinders, frame_id)

def main():
    rclpy.init()
    node = CylinderProcessorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()