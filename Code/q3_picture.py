import numpy as np
import math
import random
import time
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import LightSource
from mpl_toolkits.mplot3d import Axes3D 
plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False
LANDSCAPE_THETA_N = 160   # θ 方向网格数
LANDSCAPE_TDROP_N = 160   # t_drop1 方向网格数
LANDSCAPE_LEVELS  = 60    # 等高线层数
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
    points = [np.array([cx + r, cy, cz]) for r in [-radius, radius]] \
           + [np.array([cx, cy + r, cz]) for r in [-radius, radius]] \
           + [np.array([cx + r, cy, cz + height]) for r in [-radius, radius]] \
           + [np.array([cx, cy + r, cz + height]) for r in [-radius, radius]]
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

def calculate_individual_time_q3(params_8d, grenade_index):
    v_fy1_mag, theta_deg, t_drop1, dt_delay1, delta_t_drop2, dt_delay2, delta_t_drop3, dt_delay3 = params_8d
    theta_rad = math.radians(theta_deg)
    v_fy1 = np.array([v_fy1_mag * math.cos(theta_rad), v_fy1_mag * math.sin(theta_rad), 0.0])

    abs_t_drops = [t_drop1, t_drop1 + delta_t_drop2, t_drop1 + delta_t_drop3 + delta_t_drop2]
    dt_delays = [dt_delay1, dt_delay2, dt_delay3]

    t_drop = abs_t_drops[grenade_index]
    dt_delay = dt_delays[grenade_index]

    p_drop = P_FY1_0 + v_fy1 * t_drop
    t_detonation = t_drop + dt_delay
    p_detonation = p_drop + v_fy1 * dt_delay + 0.5 * np.array([0, 0, -G]) * dt_delay**2

    t0, t1 = t_detonation, t_detonation + T_SMOKE_EFFECTIVE
    dt = 0.1
    eff = 0.0
    for t in np.arange(t0, t1, dt):
        p_m1_t = P_M1_0 + V_M1 * t
        p_cloud_t = p_detonation + np.array([0, 0, -V_SINK]) * (t - t_detonation)
        fully_blocked = all(
            is_line_segment_intersecting_sphere(p_m1_t, p_tar, p_cloud_t, R_SMOKE)
            for p_tar in TARGET_SAMPLE_POINTS
        )
        if fully_blocked:
            eff += dt
    return eff

def calculate_synergy_fitness_q3(params, synergy_bonus=1.0):
    v_fy1_mag, theta_deg, t_drop1, dt_delay1, delta_t_drop2, dt_delay2, delta_t_drop3, dt_delay3 = params
    theta_rad = math.radians(theta_deg)
    v_fy1 = np.array([v_fy1_mag * math.cos(theta_rad), v_fy1_mag * math.sin(theta_rad), 0.0])

    abs_t_drops = [t_drop1, t_drop1 + delta_t_drop2, t_drop1 + delta_t_drop2 + delta_t_drop3]
    dt_delays = [dt_delay1, dt_delay2, dt_delay3]

    grenades_info = []
    for i in range(3):
        t_drop = abs_t_drops[i]
        dt_delay = dt_delays[i]
        p_drop = P_FY1_0 + v_fy1 * t_drop
        t_det = t_drop + dt_delay
        p_det = p_drop + v_fy1 * dt_delay + 0.5 * np.array([0, 0, -G]) * dt_delay**2
        grenades_info.append({'t_det': t_det, 'p_det': p_det})

    t_sim_start = min(g['t_det'] for g in grenades_info)
    t_sim_end = max(g['t_det'] + T_SMOKE_EFFECTIVE for g in grenades_info)
    dt = 0.1
    real_total = 0.0
    for t in np.arange(t_sim_start, t_sim_end, dt):
        p_m1_t = P_M1_0 + V_M1 * t
        occluded = False
        for info in grenades_info:
            if info['t_det'] <= t <= info['t_det'] + T_SMOKE_EFFECTIVE:
                p_cloud_t = info['p_det'] + np.array([0, 0, -V_SINK]) * (t - info['t_det'])
                if all(
                    is_line_segment_intersecting_sphere(p_m1_t, p_tar, p_cloud_t, R_SMOKE)
                    for p_tar in TARGET_SAMPLE_POINTS
                ):
                    occluded = True
                    break
        if occluded:
            real_total += dt

    num_contrib = sum(1 for i in range(3) if calculate_individual_time_q3(params, i) > 0.1)
    return real_total + synergy_bonus * num_contrib

def calculate_real_total_fitness_q3(params):
    return calculate_synergy_fitness_q3(params, synergy_bonus=0.0)

class Particle:
    def __init__(self, bounds, initial_position=None):
        self.bounds = bounds
        if initial_position is not None:
            self.position = initial_position.astype(float)
        else:
            self.position = np.array([random.uniform(b[0], b[1]) for b in bounds], dtype=float)
        self.velocity = np.array([random.uniform(-(b[1]-b[0]), (b[1]-b[0])) * 0.1 for b in bounds], dtype=float)
        self.best_position = self.position.copy()
        self.best_score = -1.0

    def update_velocity(self, gbest_position, w, c1, c2):
        r1, r2 = random.random(), random.random()
        cognitive = c1 * r1 * (self.best_position - self.position)
        social    = c2 * r2 * (gbest_position - self.position)
        self.velocity = w * self.velocity + cognitive + social

    def update_position(self):
        self.position += self.velocity
        for i, b in enumerate(self.bounds):
            self.position[i] = float(np.clip(self.position[i], b[0], b[1]))

def local_search_pso(fitness_func, bounds, n_particles, max_iter,
                     initial_guess=None, w_max=0.9, w_min=0.4, c1=1.5, c2=1.5):
    swarm = []
    if initial_guess is not None:
        n_seed = max(1, int(n_particles * 0.2))
        for _ in range(n_seed):
            swarm.append(Particle(bounds, initial_position=initial_guess))
    for _ in range(n_particles - len(swarm)):
        swarm.append(Particle(bounds))

    gbest_position = swarm[0].position.copy()
    gbest_score = -1.0

    hist_iter_best_shaped = []
    hist_iter_best_real = []
    hist_iter_mean_shaped = []
    hist_gbest_shaped = []
    hist_gbest_real = []

    for it in range(max_iter):
        w = w_max - (w_max - w_min) * (it / max_iter)

        scores = []
        iter_best_idx = 0
        iter_best_score = -1.0

        for i, p in enumerate(swarm):
            s = fitness_func(p.position)
            scores.append(s)
            if s > p.best_score:
                p.best_score = s
                p.best_position = p.position.copy()
            if s > iter_best_score:
                iter_best_score = s
                iter_best_idx = i
            if s > gbest_score:
                gbest_score = s
                gbest_position = p.position.copy()

        hist_iter_best_shaped.append(iter_best_score)
        hist_iter_mean_shaped.append(float(np.mean(scores)))
        iter_best_real = calculate_real_total_fitness_q3(swarm[iter_best_idx].position)
        hist_iter_best_real.append(iter_best_real)
        hist_gbest_shaped.append(gbest_score)
        hist_gbest_real.append(calculate_real_total_fitness_q3(gbest_position))

        for p in swarm:
            p.update_velocity(gbest_position, w, c1, c2)
            p.update_position()

        if (it + 1) % 10 == 0 or it == 0:
            print(f"  PSO {it+1:3d}/{max_iter} | iter-best(real)={iter_best_real:6.3f} | gbest(real)={hist_gbest_real[-1]:6.3f}")

    hist = {
        "iter": np.arange(1, max_iter+1),
        "iter_best_shaped": np.array(hist_iter_best_shaped),
        "iter_best_real":   np.array(hist_iter_best_real),
        "iter_mean_shaped": np.array(hist_iter_mean_shaped),
        "gbest_shaped":     np.array(hist_gbest_shaped),
        "gbest_real":       np.array(hist_gbest_real),
    }
    return gbest_position, gbest_score, hist

if __name__ == '__main__':
    bounds = np.array([
        (70.0, 140.0), (0.0, 360.0), (0.1, 30.0), (0.1, 20.0),
        (1.0, 15.0),   (0.1, 20.0),  (1.0, 15.0), (0.1, 20.0)
    ], dtype=float)

    N_HOPS = 10
    N_PARTICLES_LOCAL = 80
    MAX_ITER_LOCAL = 40
    rng_seed = 250907
    random.seed(rng_seed)
    np.random.seed(rng_seed)

    overall_best_params = np.array([random.uniform(b[0], b[1]) for b in bounds], dtype=float)
    overall_best_real_score = calculate_real_total_fitness_q3(overall_best_params)
    current_params = overall_best_params.copy()

    hop_global_best = []
    last_pso_hist = None

    print(f"--- 协同引导的盆地跳跃PSO：共 {N_HOPS} 次跳跃 ---")
    t0 = time.time()

    for hop in range(N_HOPS):
        print(f"\n=== 跳跃 {hop+1}/{N_HOPS} ===")
        best_params_local, best_shaped_local, pso_hist = local_search_pso(
            calculate_synergy_fitness_q3, bounds,
            n_particles=N_PARTICLES_LOCAL, max_iter=MAX_ITER_LOCAL,
            initial_guess=current_params, w_max=0.9, w_min=0.4, c1=1.5, c2=1.5
        )
        last_pso_hist = pso_hist

        real_score_local = calculate_real_total_fitness_q3(best_params_local)
        print(f"  本次局部最优：真实总时长 {real_score_local:.4f} s（整形 {best_shaped_local:.4f}）")

        if real_score_local > overall_best_real_score:
            overall_best_real_score = real_score_local
            overall_best_params = best_params_local.copy()
            print(f"  >>> 全局最优更新：{overall_best_real_score:.4f} s")

        hop_global_best.append(overall_best_real_score)

        strength = 0.4
        noise = (np.random.rand(bounds.shape[0]) * 2 - 1) * (bounds[:,1] - bounds[:,0]) * strength
        current_params = np.clip(overall_best_params + noise, bounds[:,0], bounds[:,1])

    t1 = time.time()
    print(f"\n优化完成：全局最大总有效遮蔽时长 = {overall_best_real_score:.4f} s | 总耗时 {t1 - t0:.2f} s")

    v_fy1_opt, theta_opt, t_drop1_opt, dt_delay1_opt, dt_drop2_opt, dt_delay2_opt, dt_drop3_opt, dt_delay3_opt = overall_best_params
    theta_rad_opt = math.radians(theta_opt)
    v_fy1_opt_vec = np.array([v_fy1_opt * math.cos(theta_rad_opt), v_fy1_opt * math.sin(theta_rad_opt), 0.0])

    abs_t_drops_opt = [t_drop1_opt, t_drop1_opt + dt_drop2_opt, t_drop1_opt + dt_drop2_opt + dt_drop3_opt]
    dt_delays_opt = [dt_delay1_opt, dt_delay2_opt, dt_delay3_opt]

    individual_times = [calculate_individual_time_q3(overall_best_params, i) for i in range(3)]
    rows = []
    for i in range(3):
        t_drop = abs_t_drops_opt[i]
        dt_delay = dt_delays_opt[i]
        p_drop = P_FY1_0 + v_fy1_opt_vec * t_drop
        p_detonation = p_drop + v_fy1_opt_vec * dt_delay + 0.5 * np.array([0, 0, -G]) * dt_delay**2
        rows.append({
            '无人机运动方向(°)': theta_opt,
            '无人机运动速度(m/s)': v_fy1_opt,
            '烟幕干扰弹编号': i + 1,
            '投放点x(m)': p_drop[0], '投放点y(m)': p_drop[1], '投放点z(m)': p_drop[2],
            '起爆点x(m)': p_detonation[0], '起爆点y(m)': p_detonation[1], '起爆点z(m)': p_detonation[2],
            '独立有效时长(s)': individual_times[i]
        })
    df = pd.DataFrame(rows)
    try:
        df.to_excel('result1.xlsx', index=False, float_format="%.4f")
        print("已保存：result1.xlsx")
    except Exception as e:
        print("保存 Excel 失败：", e)
        df.to_csv('result1_fallback.csv', index=False)
        print("改存 CSV：result1_fallback.csv")

    # 可视化

    # (a) 图1：PSO 收敛曲线（最后一次跳跃）
    if last_pso_hist is not None:
        hist = last_pso_hist
        hist_df = pd.DataFrame({
            "iter": hist["iter"],
            "iter_best_real": hist["iter_best_real"],
            "iter_best_shaped": hist["iter_best_shaped"],
            "iter_mean_shaped": hist["iter_mean_shaped"],
            "gbest_shaped": hist["gbest_shaped"],
            "gbest_real": hist["gbest_real"],
        })
        hist_df.to_csv("pso_history.csv", index=False)
        print("已保存：pso_history.csv")

        plt.figure(figsize=(7.5, 4.5))
        plt.plot(hist["iter"], hist["gbest_shaped"], lw=1.8, label="gbest (shaped)")
        plt.xlabel("PSO 迭代次数"); plt.ylabel("gbest（整形适应度）")
        plt.title("图1  PSO 收敛曲线（最后一次跳跃）"); plt.grid(True, alpha=.3); plt.legend()
        plt.tight_layout(); plt.savefig("fig_pso_convergence.png", dpi=220); plt.close()
        print("已保存：fig_pso_convergence.png")

        # (b) 图2：每次遮蔽时长（真实）随迭代变化
        plt.figure(figsize=(7.8, 4.5))
        plt.plot(hist["iter"], hist["iter_best_real"], lw=1.6, label="当代最佳（真实时长）")
        plt.plot(hist["iter"], hist["gbest_real"], lw=1.2, ls="--", label="gbest（真实时长）")
        plt.xlabel("PSO 迭代次数"); plt.ylabel("有效遮蔽时长 (s)")
        plt.title("图2  每次遮蔽时长随迭代次数变化"); plt.grid(True, alpha=.3); plt.legend()
        plt.tight_layout(); plt.savefig("fig_iter_time_vs_iter.png", dpi=220); plt.close()
        print("已保存：fig_iter_time_vs_iter.png")

    # (c) 图3：三维立体地形（可旋转） + (c.1) 图三补充（二维切面 + 侧视剖面）
    def draw_landscape_and_slices(best_params, bounds,
                                  n_theta=LANDSCAPE_THETA_N, n_tdrop=LANDSCAPE_TDROP_N,
                                  levels=LANDSCAPE_LEVELS):
        th_min, th_max = bounds[1]
        td_min, td_max = bounds[2]
        TH = np.linspace(th_min, th_max, n_theta)
        TD = np.linspace(td_min, td_max, n_tdrop)
        Z = np.zeros((n_tdrop, n_theta), dtype=float)
        base = best_params.copy()

        print(f"绘制高精度地形：theta×tdrop = {n_theta}×{n_tdrop}（可能稍慢）")
        for i, td in enumerate(TD):
            for j, th in enumerate(TH):
                base[1] = th
                base[2] = td
                Z[i, j] = calculate_real_total_fitness_q3(base)

        TTH, TTD = np.meshgrid(TH, TD)

        # 图3：三维立体图（交互旋转，使用 LightSource 明暗渲染）
        ls = LightSource(azdeg=315, altdeg=45)
        rgb = ls.shade(Z, cmap=cm.viridis)  # 生成带阴影的面色

        fig3 = plt.figure(figsize=(9.2, 6.2))
        ax3 = fig3.add_subplot(111, projection='3d')
        ax3.plot_surface(TTH, TTD, Z,
                         rstride=1, cstride=1,         
                         facecolors=rgb, shade=False, 
                         linewidth=0, antialiased=False)
        ax3.set_xlabel("θ / deg"); ax3.set_ylabel("t_drop1 / s"); ax3.set_zlabel("真实总时长 / s")
        ax3.set_title("图3  搜索空间三维地形（可交互旋转）")
        plt.tight_layout()
        # 允许鼠标实时改变视角
        plt.show()      

        # 图3-补充：二维切面（等高线）+ 侧视剖面 
        # 选取与最优解最接近的 θ* 与 t* 作为剖面位置
        theta_star = float(best_params[1])
        tdrop_star = float(best_params[2])
        j_star = int(np.argmin(np.abs(TH - theta_star)))
        i_star = int(np.argmin(np.abs(TD - tdrop_star)))

        # (A) 二维等高线切片
        plt.figure(figsize=(7.2, 5.6))
        cs = plt.contourf(TTH, TTD, Z, levels=levels, cmap=cm.viridis)
        cbar = plt.colorbar(cs); cbar.set_label("真实总时长 / s")
        plt.plot([TH[j_star]]*2, [TD[0], TD[-1]], 'w--', lw=1.2, label=f"θ = {TH[j_star]:.1f}°")
        plt.plot([TH[0], TH[-1]], [TD[i_star]]*2, 'w-.', lw=1.2, label=f"t_drop1 = {TD[i_star]:.2f}s")
        plt.xlabel("θ / deg"); plt.ylabel("t_drop1 / s")
        plt.title("图3-补充A  二维等高线切面（含剖面位置）"); plt.legend()
        plt.tight_layout(); plt.savefig("fig_landscape_contour.png", dpi=220); plt.close()
        print("已保存：fig_landscape_contour.png")

        # (B) 侧视剖面：沿 θ = θ* 的 Z(t_drop1)
        plt.figure(figsize=(7.2, 4.4))
        plt.plot(TD, Z[:, j_star], lw=1.8)
        plt.xlabel("t_drop1 / s"); plt.ylabel("真实总时长 / s")
        plt.title(f"图3-补充B  侧视剖面：θ = {TH[j_star]:.1f}°")
        plt.grid(True, alpha=.3)
        plt.tight_layout(); plt.savefig("fig_landscape_side_theta.png", dpi=220); plt.close()
        print("已保存：fig_landscape_side_theta.png")

        # (C) 侧视剖面：沿 t_drop1 = t* 的 Z(θ)
        plt.figure(figsize=(7.2, 4.4))
        plt.plot(TH, Z[i_star, :], lw=1.8)
        plt.xlabel("θ / deg"); plt.ylabel("真实总时长 / s")
        plt.title(f"图3-补充C  侧视剖面：t_drop1 = {TD[i_star]:.2f}s")
        plt.grid(True, alpha=.3)
        plt.tight_layout(); plt.savefig("fig_landscape_side_tdrop.png", dpi=220); plt.close()
        print("已保存：fig_landscape_side_tdrop.png")

    draw_landscape_and_slices(overall_best_params, bounds,
                              n_theta=LANDSCAPE_THETA_N, n_tdrop=LANDSCAPE_TDROP_N,
                              levels=LANDSCAPE_LEVELS)

    # (d) 图4：盆地跳跃进程
    if len(hop_global_best) > 0:
        plt.figure(figsize=(7.5, 4.2))
        plt.plot(range(1, len(hop_global_best)+1), hop_global_best, 'o-', lw=1.6)
        plt.xlabel("盆地跳跃次数"); plt.ylabel("全局最优真实时长 (s)")
        plt.title("图4  盆地跳跃进程"); plt.grid(True, alpha=.3)
        plt.tight_layout(); plt.savefig("fig_basin_hopping_progress.png", dpi=220); plt.close()
        print("已保存：fig_basin_hopping_progress.png")

    # (e) 图5：最优解下三枚弹药的独立有效时长
    plt.figure(figsize=(6.0, 4.0))
    plt.bar([1,2,3], individual_times, width=0.6)
    plt.xticks([1,2,3], ["弹1","弹2","弹3"])
    plt.ylabel("独立有效时长 (s)")
    plt.title("图5  最优解下各弹药独立有效时长")
    plt.grid(True, axis='y', alpha=.3)
    plt.tight_layout(); plt.savefig("fig_individual_times.png", dpi=220); plt.close()
    print("已保存：fig_individual_times.png")
