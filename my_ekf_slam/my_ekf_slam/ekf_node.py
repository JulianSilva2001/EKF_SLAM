import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster
import numpy as np
from math import atan2, sqrt, cos, sin

class EKFSLAMNode(Node):
    def __init__(self):
        super().__init__('ekf_node')
        
        # State: [x, y, theta]
        self.mu = np.zeros((3, 1)) 
        self.Sigma = np.diag([0.01, 0.01, 0.01])
        
        # Noise Matrices
        self.Q = np.diag([0.02, 0.02, 0.01]) # Process noise
        self.R = np.diag([0.1, 0.1])         # Measurement noise
        
        # Data Association Threshold
        self.alpha = 0.1 
        
        self.last_time = self.get_clock().now()
        
        # Publishers & Subscribers
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/landmark_markers', 10)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.get_logger().info("EKF SLAM Node Started - Use Fixed Frame: 'map' in RViz")

    def odom_callback(self, msg):
        """ --- PREDICTION STEP --- """
        current_time = self.get_clock().now()
        dt = (current_time - self.last_time).nanoseconds / 1e9
        self.last_time = current_time

        v = msg.twist.twist.linear.x
        w = msg.twist.twist.angular.z

        # 1. Update Mu
        theta = self.mu[2, 0]
        self.mu[0, 0] += v * dt * cos(theta)
        self.mu[1, 0] += v * dt * sin(theta)
        self.mu[2, 0] += w * dt

        # 2. Jacobian Gt
        n = self.mu.shape[0]
        Gt = np.eye(n)
        Gt[0, 2] = -v * dt * sin(theta)
        Gt[1, 2] =  v * dt * cos(theta)

        # 3. Process Noise Qt
        Qt = np.zeros((n, n))
        Qt[0:3, 0:3] = self.Q

        # 4. Update Sigma
        self.Sigma = Gt @ self.Sigma @ Gt.T + Qt

        # 5. Broadcast Map -> Odom Transform
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'map'
        t.child_frame_id = 'odom'
        t.transform.translation.x = self.mu[0, 0]
        t.transform.translation.y = self.mu[1, 0]
        t.transform.translation.z = 0.0
        # Simple heading to quaternion
        t.transform.rotation.z = sin(self.mu[2, 0] / 2.0)
        t.transform.rotation.w = cos(self.mu[2, 0] / 2.0)
        self.tf_broadcaster.sendTransform(t)

    def scan_callback(self, msg):
        """ --- CORRECTION STEP --- """
        observed_landmarks = self.extract_landmarks(msg)

        for z_obs in observed_landmarks:
            best_j = -1
            n_landmarks = (self.mu.shape[0] - 3) // 2

            # 1. Data Association
            for j in range(n_landmarks):
                mx, my = self.mu[3 + 2*j, 0], self.mu[4 + 2*j, 0]
                dx = mx - self.mu[0, 0]
                dy = my - self.mu[1, 0]
                q = dx**2 + dy**2
                sqrt_q = sqrt(q)
                
                z_exp = np.array([[sqrt_q], 
                                  [atan2(dy, dx) - self.mu[2, 0]]])
                z_exp[1, 0] = atan2(sin(z_exp[1, 0]), cos(z_exp[1, 0])) # Normalize

                # Measurement Jacobian H
                H = np.zeros((2, self.mu.shape[0]))
                H[:, 0:3] = [[-dx/sqrt_q, -dy/sqrt_q, 0],
                             [dy/q, -dx/q, -1]]
                H[:, 3+2*j:5+2*j] = [[dx/sqrt_q, dy/sqrt_q],
                                     [-dy/q, dx/q]]

                S = H @ self.Sigma @ H.T + self.R
                innovation = np.array([[z_obs[0] - z_exp[0, 0]], 
                                       [z_obs[1] - z_exp[1, 0]]])
                innovation[1, 0] = atan2(sin(innovation[1, 0]), cos(innovation[1, 0]))

                # Mahalanobis Distance
                try:
                    d_m = innovation.T @ np.linalg.inv(S) @ innovation
                    if d_m < self.alpha:
                        best_j = j
                        # --- KALMAN UPDATE ---
                        K = self.Sigma @ H.T @ np.linalg.inv(S)
                        self.mu = self.mu + K @ innovation
                        self.Sigma = (np.eye(len(self.mu)) - K @ H) @ self.Sigma
                        break
                except np.linalg.LinAlgError:
                    continue

            # 2. State Augmentation (New Landmark)
            if best_j == -1:
                self.get_logger().info("New Landmark Discovered!")
                mx = self.mu[0, 0] + z_obs[0] * cos(z_obs[1] + self.mu[2, 0])
                my = self.mu[1, 0] + z_obs[0] * sin(z_obs[1] + self.mu[2, 0])
                self.mu = np.vstack((self.mu, [[mx], [my]]))
                
                size = self.Sigma.shape[0]
                new_Sigma = np.zeros((size + 2, size + 2))
                new_Sigma[0:size, 0:size] = self.Sigma
                new_Sigma[size:, size:] = np.eye(2) * 0.5 
                self.Sigma = new_Sigma
        
        self.publish_markers()

    def extract_landmarks(self, scan):
        """Cluster Lidar points to find center of poles"""
        landmarks = []
        ranges = np.array(scan.ranges)
        # Filter valid points
        valid_indices = np.where((ranges > scan.range_min) & (ranges < scan.range_max))[0]
        
        if len(valid_indices) < 3: return []

        # Convert to Cartesian for clustering
        points = []
        for i in valid_indices:
            angle = scan.angle_min + i * scan.angle_increment
            points.append([ranges[i] * cos(angle), ranges[i] * sin(angle)])

        # Clustering
        clusters = []
        if points:
            current_cluster = [points[0]]
            for i in range(1, len(points)):
                dist = sqrt((points[i][0]-points[i-1][0])**2 + (points[i][1]-points[i-1][1])**2)
                if dist < 0.2:
                    current_cluster.append(points[i])
                else:
                    clusters.append(current_cluster)
                    current_cluster = [points[i]]
            clusters.append(current_cluster)

        # Centroids to Polar
        for cluster in clusters:
            if 3 < len(cluster) < 20:
                cx, cy = np.mean(cluster, axis=0)
                landmarks.append([sqrt(cx**2 + cy**2), atan2(cy, cx)])
        return landmarks

    def publish_markers(self):
        """Visualize mapped landmarks in RViz"""
        marker_array = MarkerArray()
        n_landmarks = (self.mu.shape[0] - 3) // 2
        for i in range(n_landmarks):
            m = Marker()
            m.header.frame_id = "map"
            m.id = i
            m.type = Marker.SPHERE
            m.pose.position.x = float(self.mu[3 + 2*i, 0])
            m.pose.position.y = float(self.mu[4 + 2*i, 0])
            m.pose.position.z = 0.1
            m.scale.x = m.scale.y = m.scale.z = 0.2
            m.color.a = 1.0
            m.color.r = 1.0 # Red spheres
            marker_array.markers.append(m)
        self.marker_pub.publish(marker_array)

def main(args=None):
    rclpy.init(args=args)
    node = EKFSLAMNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()