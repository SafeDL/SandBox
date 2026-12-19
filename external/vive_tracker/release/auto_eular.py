import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation as R
from vive_tracker import ViveTrackerModule

class Point:
    """
    表示三维空间中的一个点，包含位置和方向信息。
    """
    def __init__(self, position=None, orientation=None):
        """
        初始化Point对象。
        :param position: 点的位置，3D向量 [x, y, z]，可以为None
        :param orientation: 点的方向，欧拉角 [roll,yaw,pitch]（弧度），可以为None
        """
        if position is not None:
            self.position = np.array(position)
        else:
            self.position = None
        if orientation is not None:
            self.orientation = np.array(orientation)
        else:
            self.orientation = None

class CoordinateTransformer:
    """
    用于计算和应用坐标变换的类。
    """
    def __init__(self, orientations_A=None, orientations_B=None, positions_A=None, positions_B=None):
        """
        初始化CoordinateTransformer对象。
        T_pos: 位置变换矩阵
        R_euler: 方向变换矩阵
        """
        self.T_pos = None
        self.R_euler = None

        # 存储输入数据
        self.__orientations_A = orientations_A
        self.__orientations_B = orientations_B
        self.__positions_A = positions_A
        self.__positions_B = positions_B

        # 如果初始化时提供了数据，则直接计算变换矩阵
        if orientations_A is not None and orientations_B is not None:
            self.calculate_orientation_transformation(orientations_A, orientations_B)
        if positions_A is not None and positions_B is not None:
            self.calculate_position_transformation(positions_A, positions_B)

    @staticmethod
    def euler_to_matrix(euler):
        """
        将欧拉角 (yxz) 转换为旋转矩阵。
        """
        return R.from_euler('yxz', [euler[2], euler[0], euler[1]]).as_matrix()

    @staticmethod
    def matrix_to_euler(matrix):
        """
        将旋转矩阵转换为欧拉角 (yxz)。
        返回: [yaw, pitch, roll] 顺序的欧拉角（弧度）。
        """
        euler = R.from_matrix(matrix).as_euler('yxz')
        return [euler[0], euler[2], euler[1]]

    @staticmethod
    def construct_transformation_matrix(rotation_matrix, translation):
        """
        根据旋转矩阵和平移向量构建变换矩阵。
        """
        T = np.eye(4)
        T[:3, :3] = rotation_matrix
        T[:3, 3] = translation
        return T

    def calculate_position_transformation(self, positions_A=None, positions_B=None):
        """
        计算两组点之间的位置变换矩阵。
        返回T_pos与R_pos
        """
        if positions_A is not None and positions_B is not None:
            self.__positions_A = positions_A
            self.__positions_B = positions_B
        elif self.__positions_A is None or self.__positions_B is None:
            print("请先提供位置数据！")
            return

        # 使用存储的数据进行计算
        centroid_A = np.mean(self.__positions_A, axis=0)
        centroid_B = np.mean(self.__positions_B, axis=0)

        H = np.dot((self.__positions_A - centroid_A).T, (self.__positions_B - centroid_B))
        U, S, Vt = np.linalg.svd(H)
        R_pos = np.dot(Vt.T, U.T)
        if np.linalg.det(R_pos) < 0:
            Vt[-1, :] *= -1
            R_pos = np.dot(Vt.T, U.T)
        translation = centroid_B.T - np.dot(R_pos, centroid_A.T)
        self.T_pos = self.construct_transformation_matrix(R_pos, translation)
        return R_pos, translation

    def calculate_orientation_transformation(self, orientations_A=None, orientations_B=None):
        """
        计算两组方向之间的方向变换矩阵。
        """
        if orientations_A is not None and orientations_B is not None:
            self.__orientations_A = orientations_A
            self.__orientations_B = orientations_B
        elif self.__orientations_A is None or self.__orientations_B is None:
            print("请先提供方向数据！")
            return

        # 使用存储的数据进行计算
        R_A = [self.euler_to_matrix(orientation) for orientation in self.__orientations_A]
        R_B = [self.euler_to_matrix(orientation) for orientation in self.__orientations_B]

        R_diff = [np.dot(R_B[i], R_A[i].T) for i in range(len(R_A))]
        R_mean = np.mean(R_diff, axis=0)
        U, _, Vt = np.linalg.svd(R_mean)
        self.R_euler = np.dot(U, Vt)

    def apply_position_transformation(self, position):
        """
        应用位置变换到给定点。
        """
        position_homogeneous = np.append(position, 1)
        transformed_position_homogeneous = np.dot(self.T_pos, position_homogeneous)
        return transformed_position_homogeneous[:3]

    def apply_orientation_transformation(self, orientation):
        """
        应用方向变换到给定方向。
        """
        R_point = self.euler_to_matrix(orientation)
        R_transformed = np.dot(self.R_euler, R_point)
        transformed_orientation = self.matrix_to_euler(R_transformed)
        return transformed_orientation

    def transform_point(self, point):
        """
        对给定点应用完整的变换（位置和方向）。
        """
        transformed_position = self.apply_position_transformation(point.position)
        transformed_orientation = self.apply_orientation_transformation(point.orientation)
        return Point(transformed_position, transformed_orientation)

    def calculate_position_error(self, actual, predicted):
        """
        计算位置的均方根误差（RMSE）
        """
        return np.sqrt(np.mean(np.sum((np.array(actual) - np.array(predicted))**2, axis=1)))

    def calculate_orientation_error(self, actual, predicted):
        """
        计算方向的平均角度误差（度）
        输入和输出都是以弧度为单位
        """
        actual = np.array(actual)
        predicted = np.array(predicted)

        # 计算每个轴的角度差
        diff = np.abs(actual - predicted)

        # 处理角度差大于π的情况
        diff = np.where(diff > np.pi, 2 * np.pi - diff, diff)

        # 计算平均角度误差（度）
        mean_error_deg = np.rad2deg(np.mean(diff))

        return mean_error_deg

    def calculate_and_print_errors(self, positions_B=None, orientations_B=None, transformed_positions=None, transformed_orientations=None):
        """
        计算并打印位置和方向的误差
        """
        if positions_B is not None and transformed_positions is not None:
            position_error = self.calculate_position_error(positions_B, transformed_positions)
            print(f"位置均方根误差 (RMSE): {position_error:.4f} 米")
            # 打印每个点的位置误差
            for i in range(len(positions_B)):
                pos_error = np.linalg.norm(np.array(positions_B[i]) - np.array(transformed_positions[i]))
                print(f"点 {i} 的位置误差: {pos_error:.4f} 米")

        if orientations_B is not None and transformed_orientations is not None:
            orientation_error = self.calculate_orientation_error(orientations_B, transformed_orientations)
            print(f"方向平均角度误差: {orientation_error:.4f} 度")
            # 打印每个点的方向误差
            for i in range(len(orientations_B)):
                ori_error = self.calculate_orientation_error([orientations_B[i]], [transformed_orientations[i]])
                print(f"点 {i} 的方向误差: {ori_error:.4f} 度")

    def get_transformation_matrix(self):
        """
        返回变换矩阵
        以 T_pos,R_euler的顺序返回两个变换矩阵
        """
        return self.T_pos, self.R_euler


class TrackerCalibrationUI:
    """
    交互式UI类，用于引导用户采集tracker数据并计算变换矩阵
    """
    def __init__(self, tracker_name="tracker_1", log_file="tracker_calibration_log.txt"):
        self.tracker_name = tracker_name
        self.log_file = log_file
        
        # 初始化 ViveTrackerModule
        self.vtm = ViveTrackerModule()
        self.vtm.print_discovered_objects()
        
        # 获取指定名称的追踪器对象
        self.tracker = self.vtm.devices.get(self.tracker_name)
        
        if self.tracker is None:
            print(f"Error: Tracker '{self.tracker_name}' not found!")
            sys.exit(1)
        
        # 定义采集点位和角度
        self.positions = 4  # 四个不同的点位
        self.angles = [0, 45, 90, 135, -135, -90, -45]  # 度数
        
        # 存储采集的数据
        self.collected_data = []  # 存储所有采集的数据
        self.positions_A = []  # 存储位置数据(坐标系A)
        self.orientations_A = []  # 存储方向数据(坐标系A,弧度)
        self.positions_B = []  # 存储位置数据(坐标系B)
        self.orientations_B = []  # 存储方向数据(坐标系B,弧度)

    def clear_screen(self):
        """清屏函数"""
        print("\n" * 50)

    def wait_for_enter(self, message="按Enter键继续..."):
        """等待用户按下Enter键"""
        input(message)

    def collect_data_at_angle(self, position_idx, angle):
        """
        在指定位置和角度采集tracker数据
        """
        print(f"\n{'='*60}")
        print(f"位置 {position_idx + 1}/{self.positions}, 角度: {angle}°")
        print(f"{'='*60}")
        print(f"请将tracker旋转到 {angle}° 位置")
        print("调整完成后按Enter键记录数据...")
        
        self.wait_for_enter()
        
        # 获取tracker读数 (单位是degree)
        cam_coord = self.tracker.get_pose_euler()
        
        # 提取位置和方向
        position = [cam_coord[0], cam_coord[1], cam_coord[2]]  # x, y, z
        orientation_deg = [cam_coord[3], cam_coord[4], cam_coord[5]]  # roll, yaw, pitch (度)
        orientation_rad = np.deg2rad(orientation_deg)  # 转换为弧度
        
        # 存储数据
        data_entry = {
            'position_idx': position_idx,
            'angle': angle,
            'position': position,
            'orientation_deg': orientation_deg,
            'orientation_rad': orientation_rad
        }
        self.collected_data.append(data_entry)
        
        print(f"✓ 数据已记录:")
        print(f"  位置: x={position[0]:.4f}, y={position[1]:.4f}, z={position[2]:.4f}")
        print(f"  方向(度): roll={orientation_deg[0]:.4f}, yaw={orientation_deg[1]:.4f}, pitch={orientation_deg[2]:.4f}")
        
        time.sleep(0.5)

    def collect_all_data(self):
        """
        采集所有位置和角度的数据
        """
        print("\n" + "="*60)
        print("开始数据采集流程")
        print("="*60)
        print(f"将在 {self.positions} 个不同位置采集数据")
        print(f"每个位置需要按照以下角度顺序摆放: {self.angles}")
        print("="*60)
        
        self.wait_for_enter("\n准备好后按Enter键开始...")
        
        for pos_idx in range(self.positions):
            self.clear_screen()
            print(f"\n{'#'*60}")
            print(f"# 位置 {pos_idx + 1}/{self.positions}")
            print(f"{'#'*60}")
            
            for angle in self.angles:
                self.collect_data_at_angle(pos_idx, angle)
            
            if pos_idx < self.positions - 1:
                print(f"\n位置 {pos_idx + 1} 的所有角度数据采集完成!")
                print(f"请将tracker移动到下一个位置(位置 {pos_idx + 2})")
                self.wait_for_enter()
        
        print("\n" + "="*60)
        print("所有数据采集完成!")
        print(f"共采集了 {len(self.collected_data)} 组数据")
        print("="*60)

    def save_collected_data(self):
        """
        保存采集的数据到日志文件
        """
        with open(self.log_file, "w", encoding='utf-8') as f:
            f.write("Tracker校准数据采集记录\n")
            f.write("="*80 + "\n\n")
            
            for idx, data in enumerate(self.collected_data, 1):
                f.write(f"[{idx}] 位置{data['position_idx'] + 1}, 角度{data['angle']}°\n")
                f.write(f"  位置: x={data['position'][0]:.6f}, y={data['position'][1]:.6f}, z={data['position'][2]:.6f}\n")
                f.write(f"  方向(度): roll={data['orientation_deg'][0]:.6f}, yaw={data['orientation_deg'][1]:.6f}, pitch={data['orientation_deg'][2]:.6f}\n")
                f.write(f"  方向(弧度): roll={data['orientation_rad'][0]:.6f}, yaw={data['orientation_rad'][1]:.6f}, pitch={data['orientation_rad'][2]:.6f}\n")
                f.write("\n")
        
        print(f"数据已保存到 {self.log_file}")

    def prepare_transformation_data(self):
        """
        准备坐标变换所需的数据
        这里需要定义坐标系A和坐标系B的对应关系
        """
        print("\n准备计算变换矩阵...")
        
        # 坐标系A: tracker实际测量的数据
        # 坐标系B: 理论目标数据(根据设定的角度和位置)
        
        for data in self.collected_data:
            # 坐标系A: tracker测量值
            self.positions_A.append(data['position'])
            self.orientations_A.append(data['orientation_rad'])
            
            # 坐标系B: 理论目标值
            # 这里假设目标位置与实际位置相同(如果有不同的目标位置,请修改这里)
            self.positions_B.append(data['position'])
            
            # 目标方向根据设定角度计算(假设只改变yaw角)
            target_orientation_deg = [0, data['angle'], 0]  # [roll, yaw, pitch]
            target_orientation_rad = np.deg2rad(target_orientation_deg)
            self.orientations_B.append(target_orientation_rad)

    def calculate_transformation(self):
        """
        计算变换矩阵并显示结果
        """
        print("\n" + "="*60)
        print("开始计算变换矩阵")
        print("="*60)
        
        confirm = input("\n确认开始计算? (输入 'yes' 确认): ")
        if confirm.lower() != 'yes':
            print("取消计算")
            return
        
        # 准备数据
        self.prepare_transformation_data()
        
        # 创建CoordinateTransformer对象
        transformer = CoordinateTransformer(
            orientations_A=self.orientations_A,
            orientations_B=self.orientations_B,
            positions_A=self.positions_A,
            positions_B=self.positions_B
        )
        
        # 计算变换
        transformer.calculate_position_transformation()
        transformer.calculate_orientation_transformation()
        
        # 获取变换矩阵
        T_pos, R_euler = transformer.get_transformation_matrix()
        
        # 打印结果
        print("\n" + "="*60)
        print("计算结果")
        print("="*60)
        
        print("\n位置变换矩阵 (T_pos):")
        print(T_pos)
        
        print("\n方向变换矩阵 (R_euler):")
        print(R_euler)
        
        # 应用变换并计算误差
        print("\n" + "="*60)
        print("误差分析")
        print("="*60)
        
        transformed_positions = [transformer.apply_position_transformation(pos) for pos in self.positions_A]
        transformed_orientations = [transformer.apply_orientation_transformation(ori) for ori in self.orientations_A]
        
        transformer.calculate_and_print_errors(
            self.positions_B,
            self.orientations_B,
            transformed_positions,
            transformed_orientations
        )
        
        # 保存变换矩阵到文件
        self.save_transformation_matrices(T_pos, R_euler)
        
        return transformer

    def save_transformation_matrices(self, T_pos, R_euler):
        """
        保存变换矩阵到文件
        """
        matrix_file = self.log_file.replace('.txt', '_matrices.txt')
        with open(matrix_file, 'w', encoding='utf-8') as f:
            f.write("变换矩阵计算结果\n")
            f.write("="*80 + "\n\n")
            
            f.write("位置变换矩阵 (T_pos):\n")
            f.write(str(T_pos) + "\n\n")
            
            f.write("方向变换矩阵 (R_euler):\n")
            f.write(str(R_euler) + "\n\n")
        
        print(f"\n变换矩阵已保存到 {matrix_file}")

    def run(self):
        """
        运行完整的校准流程
        """
        try:
            # 步骤1: 采集数据
            self.collect_all_data()
            
            # 步骤2: 保存原始数据
            self.save_collected_data()
            
            # 步骤3: 计算变换矩阵
            self.calculate_transformation()
            
            print("\n" + "="*60)
            print("校准流程完成!")
            print("="*60)
            
        except KeyboardInterrupt:
            print("\n\n程序被用户中断")
        except Exception as e:
            print(f"\n发生错误: {e}")
            import traceback
            traceback.print_exc()


def main():
    """
    主函数
    """
    print("="*60)
    print("Vive Tracker 坐标变换校准程序")
    print("="*60)
    
    # 设定tracker名称和日志文件
    tracker_name = "tracker_1"
    log_file = "tracker_calibration_log.txt"
    
    # 创建UI对象并运行
    ui = TrackerCalibrationUI(tracker_name=tracker_name, log_file=log_file)
    ui.run()


if __name__ == "__main__":
    main()