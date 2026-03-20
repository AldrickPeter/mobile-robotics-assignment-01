# Semantic Cylinder Detection — RAS 598: Mobile Robotics

A ROS 2 perception pipeline that processes RGB-D point clouds from an OAK-D Lite camera to detect, localize, and semantically label cylindrical landmarks by color.

---

## Overview

This node subscribes to a live or recorded `/oakd/points` topic, runs a multi-stage processing pipeline on each frame, and publishes:
- Filtered point clouds at two pipeline stages (for RViz debugging)
- A `MarkerArray` of detected cylinders with color-coded visualization

**Detected colors:** Red, Green, Blue, and Pink (bonus)

---

## Pipeline

```
Raw PointCloud2
      │
      ▼
 Box Filter          → Discard points outside workspace bounds
      │
      ▼
 Voxel Downsample    → Reduce density (2cm voxel grid)
      │
      ▼
 Plane RANSAC        → Remove floor/ceiling (Y-up normal constraint)
      │
      ▼
 Euclidean Cluster   → Group remaining points into objects
      │
      ▼
 Normal Estimation   → SVD-based per-point surface normals
      │
      ▼
 Cylinder RANSAC     → Fit cylinder model per cluster
      │
      ▼
 Color Classification → RGB → HSV → semantic label
      │
      ▼
 MarkerArray publish → RViz visualization
```

---

## Dependencies

- ROS 2 Jazzy
- Python 3
- `numpy`
- `scipy` (only `cKDTree` for neighbor search)
- `sensor_msgs`, `visualization_msgs`, `geometry_msgs`

---

## Setup

```bash
# Clone into your ROS 2 workspace
cd ~/ros2_ws/src
git clone <your-repo-url>

# Build
cd ~/ros2_ws
colcon build
source install/setup.bash
```

---

## Usage

### 1. Set simulation environment
```bash
set-ros-env sim
```
> Close all terminals and reopen after this step.

### 2. Play a rosbag
```bash
ros2 bag play <your_bag_file>.mcap --loop --rate 0.5
```

### 3. Run the node
```bash
ros2 run <your_package_name> cylinder_processor
```

### 4. Visualize in RViz2
```bash
rviz2
```
Set **Fixed Frame** to `oakd_rgb_camera_optical_frame` and add these topics:

| Topic | Type |
|---|---|
| `pipeline/stage0_box` | `PointCloud2` |
| `pipeline/stage3_candidates` | `PointCloud2` |
| `viz/detections` | `MarkerArray` |

---

## Configuration

All tunable parameters are in `PipelineConfig`:

| Parameter | Default | Description |
|---|---|---|
| `voxel_size` | `0.02` | Voxel grid size in meters |
| `box_min` | `[-1.0, -0.6, 0.2]` | Workspace bounding box minimum |
| `box_max` | `[1.0, 0.6, 2.0]` | Workspace bounding box maximum |
| `floor_dist` | `0.02` | RANSAC inlier threshold for plane |
| `normal_thresh` | `0.85` | Minimum dot product for floor normal alignment |
| `cyl_radius` | `0.055` | Expected cylinder radius in meters |
| `max_cylinders` | `3` | Maximum cylinders to detect per frame |

---

## Rosbags

| File | Description | Size |
|---|---|---|
| `rgbd_bag_0` | Single green cylinder | 106 MB |
| `rgbd_bag_1` | Robot moving around multiple cylinders | 334 MB |
| `rgbd_bag_2` | Three cylinders (includes pink bonus) | 145 MB |

---

## Implementation Notes

- All geometric logic (RANSAC, distance calculations, SVD) is implemented in pure NumPy — no Open3D, PCL, or scikit-learn.
- Cylinder RANSAC validates detections using three filters: minimum inlier count, vertical height span, and angular wrap-around.
- Color classification uses a manual RGB → HSV conversion and hue thresholding.

---

## License

For academic use — RAS 598: Mobile Robotics, Arizona State University.
