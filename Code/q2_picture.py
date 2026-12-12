import numpy as np
import math
import random
import time
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False
G = 9.8 
P_M1_0 = np.array([20000.0, 0.0, 2000.0])
V_MISSILE_MAG = 300.0
P_FY1_0 = np.array([17800.0, 0.0, 1800.0])
P_FAKE_TARGET = np.array([0.0, 0.0, 0.0])
P_TARGET_CENTER_BOTTOM = np.array([0.0, 200.0, 0.0])
R_TARGET = 7.0
H_TARGET = 10.0
R_SMOKE = 10.0
V_SINK = 3.0
T_SMOKE_EFFECTIVE = 20.0

v_m1_dir = (P_FAKE_TARGET - P_M1_0) / np.linalg.norm(P_FAKE_TARGET - P_M1_0)
V_M1 = v_m1_dir * V_MISSILE_MAG

def get_target_sample_points(center_bottom, radius, height):
    cx, cy, cz = center_bottom
    points = [
        np.array([cx + radius, cy, cz]), np.array([cx - radius, cy, cz]),
        np.array([cx, cy + radius, cz]), np.array([cx, cy - radius, cz]),
        np.array([cx + radius, cy, cz + height]), np.array([cx - radius, cy, cz + height]),
        np.array([cx, cy + radius, cz + height]), np.array([cx, cy - radius, cz + height])
    ]
    return points

TARGET_SAMPLE_POINTS = get_target_sample_points(P_TARGET_CENTER_BOTTOM, R_TARGET, H_TARGET)

def is_line_segment_intersecting_sphere(p_start, p_end, sphere_center, sphere_radius):
    vec_line = p_end - p_start
    vec_to_center = sphere_center - p_start
    line_len_sq = np.dot(vec_line, vec_line)
    if line_len_sq == 0:
        return np.linalg.norm(vec_to_center) <= sphere_radius
    proj_ratio = np.dot(vec_to_center, vec_line) / line_len_sq
    if proj_ratio < 0:
        closest_point = p_start
    elif proj_ratio > 1:
        closest_point = p_end
    else:
        closest_point = p_start + proj_ratio * vec_line
    return np.linalg.norm(closest_point - sphere_center) <= sphere_radius

#  适应度函数 
def calculate_fitness(params):
    v_fy1_mag, theta_deg, t_drop, dt_detonation = params
    
    theta_rad = math.radians(theta_deg)
    v_fy1 = np.array([v_fy1_mag * math.cos(theta_rad), v_fy1_mag * math.sin(theta_rad), 0.0])
    
    p_drop = P_FY1_0 + v_fy1 * t_drop
    t_detonation = t_drop + dt_detonation
    p_detonation = p_drop + v_fy1 * dt_detonation + 0.5 * np.array([0.0, 0.0, -G]) * (dt_detonation**2)
    
    t_sim_start = t_detonation
    t_sim_end = t_detonation + T_SMOKE_EFFECTIVE
    dt_sim = 0.1 
    total_effective_time = 0.0
    
    for t in np.arange(t_sim_start, t_sim_end, dt_sim):
        p_m1_t = P_M1_0 + V_M1 * t
        p_cloud_t = p_detonation + np.array([0.0, 0.0, -V_SINK]) * (t - t_detonation)
        
        is_fully_occluded = all(
            is_line_segment_intersecting_sphere(p_m1_t, p_target, p_cloud_t, R_SMOKE)
            for p_target in TARGET_SAMPLE_POINTS
        )
        
        if is_fully_occluded:
            total_effective_time += dt_sim
            
    return total_effective_time


# 粒子群优化 (PSO) 算法实现 
class Particle:
    def __init__(self, bounds):
        self.bounds = bounds
        self.position = np.array([random.uniform(b[0], b[1]) for b in bounds])
        self.velocity = np.array([random.uniform(-(b[1]-b[0]), b[1]-b[0]) * 0.1 for b in bounds])
        self.best_position = np.copy(self.position)
        self.best_score = -1.0

    def update_velocity(self, gbest_position, w, c1, c2):
        r1 = random.random()
        r2 = random.random()
        cognitive_velocity = c1 * r1 * (self.best_position - self.position)
        social_velocity = c2 * r2 * (gbest_position - self.position)
        self.velocity = w * self.velocity + cognitive_velocity + social_velocity

    def update_position(self):
        self.position += self.velocity
        for i in range(len(self.bounds)):
            self.position[i] = np.clip(self.position[i], self.bounds[i][0], self.bounds[i][1])


def pso_optimizer(fitness_func, bounds, n_particles, max_iter, w=0.5, c1=1.5, c2=1.5, verbose_every=5):
    swarm = [Particle(bounds) for _ in range(n_particles)]
    gbest_position = None
    gbest_score = -1.0

    gbest_scores = []
    max_scores, mean_scores, min_scores = [], [], []
    gbest_positions = []

    start_time = time.time()
    for it in range(max_iter):
        scores_this_iter = []
        for particle in swarm:
            score = fitness_func(particle.position)
            scores_this_iter.append(score)

            if score > particle.best_score:
                particle.best_score = score
                particle.best_position = np.copy(particle.position)
            
            if score > gbest_score:
                gbest_score = score
                gbest_position = np.copy(particle.position)

        # 记录统计
        gbest_scores.append(gbest_score)
        gbest_positions.append(np.copy(gbest_position))
        max_scores.append(np.max(scores_this_iter))
        mean_scores.append(float(np.mean(scores_this_iter)))
        min_scores.append(np.min(scores_this_iter))

        # 速度/位置更新
        for particle in swarm:
            particle.update_velocity(gbest_position, w, c1, c2)
            particle.update_position()
        
        if (it + 1) % verbose_every == 0 or it == 0:
            print(f"迭代 {it+1:>3d}/{max_iter}, 当前最优遮蔽时长: {gbest_score:.4f} s "
                  f"(当代 max/mean/min: {max_scores[-1]:.4f}/{mean_scores[-1]:.4f}/{min_scores[-1]:.4f})")
            
    end_time = time.time()
    print(f"\n优化完成，总耗时: {end_time - start_time:.2f} 秒")

    history = {
        "gbest_scores": np.array(gbest_scores),
        "max_scores": np.array(max_scores),
        "mean_scores": np.array(mean_scores),
        "min_scores": np.array(min_scores),
        "gbest_positions": np.array(gbest_positions),
    }
    return gbest_position, gbest_score, history


# 可视化
def build_timeline(params, dt=0.1):
    v_fy1_mag, theta_deg, t_drop, dt_detonation = params
    theta_rad = math.radians(theta_deg)
    v_fy1 = np.array([v_fy1_mag * math.cos(theta_rad), v_fy1_mag * math.sin(theta_rad), 0.0])

    p_drop = P_FY1_0 + v_fy1 * t_drop
    t_detonation = t_drop + dt_detonation
    p_detonation = p_drop + v_fy1 * dt_detonation + 0.5 * np.array([0.0, 0.0, -G]) * (dt_detonation**2)

    t0 = t_detonation
    t1 = t_detonation + T_SMOKE_EFFECTIVE

    times = np.arange(t0, t1, dt)
    mask = np.zeros_like(times, dtype=bool)

    for i, t in enumerate(times):
        p_m1_t = P_M1_0 + V_M1 * t
        p_cloud_t = p_detonation + np.array([0.0, 0.0, -V_SINK]) * (t - t_detonation)
        full = all(
            is_line_segment_intersecting_sphere(p_m1_t, p_target, p_cloud_t, R_SMOKE)
            for p_target in TARGET_SAMPLE_POINTS
        )
        mask[i] = full

    segments = []
    if mask.any():
        dm = np.diff(np.concatenate([[False], mask, [False]]))
        starts = np.where(dm == 1)[0]
        ends = np.where(dm == -1)[0] - 1
        for s, e in zip(starts, ends):
            segments.append((times[s], times[e]))
    total = float(mask.sum() * dt)
    return segments, total


def plot_all_figures(history, best_params, best_time):
    gbest_scores = history["gbest_scores"]
    gpos = history["gbest_positions"]
    max_scores = history["max_scores"]
    mean_scores = history["mean_scores"]
    min_scores = history["min_scores"]

    # 图1：PSO 收敛曲线
    plt.figure(figsize=(7.2, 4))
    plt.plot(gbest_scores, lw=1.8)
    plt.xlabel("迭代次数")
    plt.ylabel("总有效遮蔽时长, s）")
    #plt.title("图1  PSO 收敛曲线")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("q2_picture_1.png", dpi=220)
    plt.close()
    print("已保存：q2_picture_1.png")

    # 图2：当前最优遮蔽时长随迭代次数变化（
    plt.figure(figsize=(7.2, 4))
    plt.plot(gbest_scores, lw=1.8)
    plt.xlabel("迭代次数")
    plt.ylabel("当前最优遮蔽时长 (s)")
   # plt.title("图2  当前最优遮蔽时长 vs 迭代次数")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("q2_picture_2.png", dpi=220)
    plt.close()
    print("已保存：q2_picture_2.png")

    # 图3：群体统计（max/mean/min）随迭代
    plt.figure(figsize=(7.6, 4.4))
    plt.plot(max_scores, label="当代最大", lw=1.5)
    plt.plot(mean_scores, label="当代平均", lw=1.5)
    plt.plot(min_scores, label="当代最小", lw=1.5)
    plt.xlabel("迭代次数")
    plt.ylabel("遮蔽时长 (s)")
    #plt.title("图3  群体统计（max/mean/min）")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("q2_picture_3.png", dpi=220)
    plt.close()
    print("已保存：q2_picture_3.png")

    # 图4：最优参数轨迹（v、θ、t_drop、dt_delay）
    labels = ["v_FY1 (m/s)", "theta (deg)", "t_drop (s)", "dt_delay (s)"]
    plt.figure(figsize=(8.4, 6.2))
    for d in range(4):
        plt.subplot(2, 2, d+1)
        plt.plot(gpos[:, d], lw=1.3)
        plt.xlabel("迭代次数")
        plt.ylabel(labels[d])
        plt.grid(True, alpha=0.3)
    plt.suptitle("图4  最优参数轨迹", y=0.98)
    plt.tight_layout()
    plt.savefig("q2_picture_4.png", dpi=220)
    plt.close()
    print("已保存：q2_picture_4.png")

    # 图5：最佳解的有效遮蔽时间轴
    segments, total = build_timeline(best_params, dt=0.1)
    plt.figure(figsize=(9, 2.2))
    ax = plt.gca()
    for (s, e) in segments:
        ax.add_patch(plt.Rectangle((s, 0), e - s, 1, color=(0.0, 0.6, 0.0), ec='none'))
        plt.text((s + e) / 2, 0.5, f"{(e - s):.2f}s", color="white",
                 ha="center", va="center", fontsize=9)
    plt.ylim(0, 1)
    if segments:
        xs = [s for s, _ in segments] + [e for _, e in segments]
        plt.xlim(min(xs) - 1, max(xs) + 1)
    plt.yticks([])
    plt.xlabel("任务时间 (s)")
    plt.title(f"图5  有效遮蔽时间轴（总时长：{total:.2f}s）")
    plt.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig("q2_picture_5.png", dpi=220)
    plt.close()
    print("已保存：q2_picture_5.png")


if __name__ == '__main__':
    bounds = [
        (70.0, 140.0),      # 无人机速度 v_fy1 (m/s)
        (0.0, 360.0),       # 飞行方向 theta (度)
        (0.1, 40.0),        # 投放延迟 t_drop (s)
        (0.1, 20.0)         # 起爆延迟 dt_delay (s)
    ]

    N_PARTICLES = 40   # 粒子数量
    MAX_ITER = 120     # 迭代次数
    W, C1, C2 = 0.5, 1.5, 1.5

    print("--- 开始执行粒子群优化算法寻找最优策略 ---")
    best_params, max_time, history = pso_optimizer(
        calculate_fitness, bounds, N_PARTICLES, MAX_ITER, w=W, c1=C1, c2=C2
    )
    
    print("\n--- 问题二：最优策略求解结果 ---")
    print(f"找到的最大有效遮蔽时长为: {max_time:.4f} s")
    print("\n最优策略参数:")
    print(f"  - 无人机飞行速度: {best_params[0]:.4f} m/s")
    print(f"  - 无人机运动方向: {best_params[1]:.4f} 度")
    print(f"  - 烟幕弹投放时间: {best_params[2]:.4f} s")
    print(f"  - 烟幕弹起爆延迟: {best_params[3]:.4f} s")
    
    v_fy1_mag_opt, theta_deg_opt, t_drop_opt, dt_detonation_opt = best_params
    theta_rad_opt = math.radians(theta_deg_opt)
    v_fy1_opt = np.array([v_fy1_mag_opt * math.cos(theta_rad_opt), v_fy1_mag_opt * math.sin(theta_rad_opt), 0.0])
    
    p_drop_opt = P_FY1_0 + v_fy1_opt * t_drop_opt
    t_detonation_opt = t_drop_opt + dt_detonation_opt
    p_detonation_opt = p_drop_opt + v_fy1_opt * dt_detonation_opt + 0.5 * np.array([0.0, 0.0, -G]) * (dt_detonation_opt**2)
    
    print("\n根据最优策略计算出的关键点坐标:")
    print(f"  - 烟幕干扰弹投放点坐标 (x, y, z): ({p_drop_opt[0]:.2f}, {p_drop_opt[1]:.2f}, {p_drop_opt[2]:.2f}) m")
    print(f"  - 烟幕干扰弹起爆点坐标 (x, y, z): ({p_detonation_opt[0]:.2f}, {p_detonation_opt[1]:.2f}, {p_detonation_opt[2]:.2f}) m")

    plot_all_figures(history, best_params, max_time)
    plt.show()
