import numpy as np
from math import atan2, sqrt, cos, sin

def extract_landmarks(self, scan):
        """Cluster Lidar points and use a circularity check to filter out walls."""
        landmarks = []
        ranges = np.array(scan.ranges)
        
        # 1. Filter valid points
        valid_indices = np.where((ranges > scan.range_min) & (ranges < scan.range_max))[0]
        if len(valid_indices) < 3: return []

        # 2. Convert to Cartesian
        points = []
        for i in valid_indices:
            angle = scan.angle_min + i * scan.angle_increment
            points.append([ranges[i] * cos(angle), ranges[i] * sin(angle)])

        # 3. Euclidean Clustering
        clusters = []
        if points:
            current_cluster = [points[0]]
            for i in range(1, len(points)):
                # Using 0.1m threshold to keep clusters tight
                dist = sqrt((points[i][0]-points[i-1][0])**2 + (points[i][1]-points[i-1][1])**2)
                if dist < 0.1:
                    current_cluster.append(points[i])
                else:
                    clusters.append(current_cluster)
                    current_cluster = [points[i]]
            clusters.append(current_cluster)

        # 4. Filter by Size and Circularity
        for cluster in clusters:
            # Narrowed range: walls usually have many more points than a small pole
            if 5 < len(cluster) < 15:
                cluster_np = np.array(cluster)
                centroid = np.mean(cluster_np, axis=0)
                
                # --- CIRCULARITY CHECK ---
                # Calculate distance of each point in the cluster from its own centroid
                dists_from_centroid = np.linalg.norm(cluster_np - centroid, axis=1)
                # Calculate variance of those distances
                variance = np.var(dists_from_centroid)
                
                # Threshold: Variance > 0.002 usually indicates a flat line (wall)
                # Variance < 0.002 indicates points are equidistant from center (arc/circle)
                if variance < 0.002:
                    cx, cy = centroid
                    landmarks.append([sqrt(cx**2 + cy**2), atan2(cy, cx)])
                else:
                    # Optional: Log that a wall was ignored
                    # self.get_logger().info(f"Rejected cluster with variance: {variance:.5f}")
                    pass
                    
        return landmarks