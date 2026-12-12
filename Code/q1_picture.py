import numpy as np
import random
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go

#  常量
G = 9.8
R_SMOKE = 10.0
V_SINK = 3.0
T_SMOKE_EFF = 20.0  
T_DROP = 1.5
DT_DET = 3.6

P_M1_0 = np.array([20000.0, 0.0, 2000.0])
S_M1 = 300.0
P_FY1_0 = np.array([17800.0, 0.0, 1800.0])
S_FY1 = 120.0
FAKE_TGT = np.array([0.0, 0.0, 0.0])

P_CYL = np.array([0.0, 200.0, 0.0])
R_CYL = 7.0
H_CYL = 10.0

def unit(v):
    n = np.linalg.norm(v)
    return v / n if n != 0.0 else v

def sample_target_points(c0, r, h):
    cx, cy, cz = c0
    return [
        np.array([cx + r, cy, cz]),
        np.array([cx - r, cy, cz]),
        np.array([cx, cy + r, cz]),
        np.array([cx, cy - r, cz]),
        np.array([cx + r, cy, cz + h]),
        np.array([cx - r, cy, cz + h]),
        np.array([cx, cy + r, cz + h]),
        np.array([cx, cy - r, cz + h]),
    ]

def seg_hit_sphere(a, b, c, rad):
    ab = b - a
    ab2 = np.dot(ab, ab)
    if ab2 == 0.0:
        return np.linalg.norm(c - a) <= rad
    t = np.dot(c - a, ab) / ab2
    if t < 0.0:
        q = a
    elif t > 1.0:
        q = b
    else:
        q = a + t * ab
    return np.linalg.norm(q - c) <= rad

# 速度与关键时空点 
V_M1 = unit(FAKE_TGT - P_M1_0) * S_M1
p_proj = np.array([FAKE_TGT[0], FAKE_TGT[1], P_FY1_0[2]])
V_FY1 = unit(p_proj - P_FY1_0) * S_FY1

t_drop = T_DROP
P_drop = P_FY1_0 + V_FY1 * t_drop
t_det = t_drop + DT_DET
P_det = P_drop + V_FY1 * DT_DET + 0.5 * np.array([0.0, 0.0, -G]) * (DT_DET ** 2)

# 遮蔽判定
pts_target = sample_target_points(P_CYL, R_CYL, H_CYL)
dt_sim = 0.01 + random.uniform(-0.0005, 0.0005)

t0 = t_det
t1 = t_det + T_SMOKE_EFF

effective_intervals = []
in_block = False
block_start = None

for t in np.arange(t0, t1 + 1e-12, dt_sim):
    Pm = P_M1_0 + V_M1 * t
    Cc = P_det + np.array([0.0, 0.0, -V_SINK]) * (t - t_det)
    # 当前时刻是否对所有采样目标点均遮蔽
    ok = True
    for q in pts_target:
        if not seg_hit_sphere(Pm, q, Cc, R_SMOKE):
            ok = False
            break
    # 状态转移
    if ok and not in_block:
        in_block = True
        block_start = t
    if (not ok) and in_block:
        effective_intervals.append((block_start, t))
        in_block = False

# 处理最后一个区间
if in_block:
    effective_intervals.append((block_start, t1))

# 总有效遮蔽时长
occlude_time = sum(end - start for start, end in effective_intervals)

print("\n--- 问题一求解结果 ---")
print(f"烟幕干扰弹对M1的有效遮蔽时长为: {occlude_time:.4f} s")
print(f"无人机FY1速度向量: {V_FY1} m/s")
print(f"烟幕弹投放时间: {t_drop:.2f} s")
print(f"烟幕弹投放点坐标: {P_drop}")
print(f"烟幕弹起爆时间: {t_det:.2f} s")
print(f"烟幕弹起爆点坐标: {P_det}")
print("-" * 25)

time_seq = np.arange(0.0, t1 + dt_sim, dt_sim)
traj_m1, traj_fy1, traj_grenade, traj_cloud = [], [], [], []
los_lines_blocked = []

for t in time_seq:
    Pf = P_FY1_0 + V_FY1 * t
    Pm = P_M1_0 + V_M1 * t
    traj_fy1.append(Pf)
    traj_m1.append(Pm)

    if t_drop <= t < t_det:
        d = t - t_drop
        Pg = P_drop + V_FY1 * d + 0.5 * np.array([0.0, 0.0, -G]) * (d ** 2)
        traj_grenade.append(Pg)
    elif t >= t_det:
        Pc = P_det + np.array([0.0, 0.0, -V_SINK]) * (t - t_det)
        traj_cloud.append(Pc)
        if t <= t1:
            for q in pts_target:
                if seg_hit_sphere(Pm, q, Pc, R_SMOKE):
                    los_lines_blocked.append([Pm, q])

traj_m1 = np.array(traj_m1)
traj_fy1 = np.array(traj_fy1)
traj_grenade = np.array(traj_grenade)
traj_cloud = np.array(traj_cloud)

# 可视化3D图形
fig = go.Figure()
fig.add_trace(go.Scatter3d(x=traj_m1[:,0], y=traj_m1[:,1], z=traj_m1[:,2],
                           mode='lines', line=dict(color='red', width=4), name='导弹M1轨迹'))
fig.add_trace(go.Scatter3d(x=traj_fy1[:,0], y=traj_fy1[:,1], z=traj_fy1[:,2],
                           mode='lines', line=dict(color='blue', width=4), name='无人机FY1轨迹'))
if len(traj_grenade) > 0:
    fig.add_trace(go.Scatter3d(x=traj_grenade[:,0], y=traj_grenade[:,1], z=traj_grenade[:,2],
                               mode='lines', line=dict(color='orange', width=3, dash='dash'), name='烟幕弹轨迹'))
if len(traj_cloud) > 0:
    fig.add_trace(go.Scatter3d(x=traj_cloud[:,0], y=traj_cloud[:,1], z=traj_cloud[:,2],
                               mode='lines', line=dict(color='grey', width=3, dash='dot'), name='烟幕中心轨迹'))

fig.add_trace(go.Scatter3d(x=[P_M1_0[0]], y=[P_M1_0[1]], z=[P_M1_0[2]],
                           mode='markers', marker=dict(color='red', size=5), name='M1初始位置'))
fig.add_trace(go.Scatter3d(x=[P_FY1_0[0]], y=[P_FY1_0[1]], z=[P_FY1_0[2]],
                           mode='markers', marker=dict(color='blue', size=5), name='FY1初始位置'))
fig.add_trace(go.Scatter3d(x=[P_drop[0]], y=[P_drop[1]], z=[P_drop[2]],
                           mode='markers', marker=dict(color='orange', size=5, symbol='diamond'), name='投放点'))
fig.add_trace(go.Scatter3d(x=[P_det[0]], y=[P_det[1]], z=[P_det[2]],
                           mode='markers', marker=dict(color='black', size=6, symbol='cross'), name='起爆点'))

if len(traj_cloud) > 0:
    idxs = [0, len(traj_cloud)//2, len(traj_cloud)-1]
    for i in idxs:
        center = traj_cloud[i]
        u, v = np.mgrid[0:2*np.pi:40j, 0:np.pi:20j]
        xs = center[0] + R_SMOKE * np.cos(u) * np.sin(v)
        ys = center[1] + R_SMOKE * np.sin(u) * np.cos(v)  # 注意：原代码 y=sin(u)*sin(v) 也可，这里仅等价写法
        zs = center[2] + R_SMOKE * np.cos(v)
        fig.add_trace(go.Surface(x=xs, y=ys, z=zs, colorscale='Greys', opacity=0.3, showscale=False, name='烟幕云团'))

# 真目标圆柱（顶/底圈 + 几条竖线）
theta = np.linspace(0, 2*np.pi, 100)
xt = P_CYL[0] + R_CYL * np.cos(theta)
yt = P_CYL[1] + R_CYL * np.sin(theta)
z0 = np.full_like(xt, P_CYL[2])
z1 = np.full_like(xt, P_CYL[2] + H_CYL)
fig.add_trace(go.Scatter3d(x=xt, y=yt, z=z0, mode='lines', line=dict(color='green', width=5), name='真目标(底)'))
fig.add_trace(go.Scatter3d(x=xt, y=yt, z=z1, mode='lines', line=dict(color='green', width=5), name='真目标(顶)'))
for i in range(0, 100, 25):
    fig.add_trace(go.Scatter3d(x=[xt[i], xt[i]], y=[yt[i], yt[i]], z=[z0[i], z1[i]],
                               mode='lines', line=dict(color='green', width=5), showlegend=False))

for i in range(0, len(los_lines_blocked), 20):
    a, b = los_lines_blocked[i]
    fig.add_trace(go.Scatter3d(x=[a[0], b[0]], y=[a[1], b[1]], z=[a[2], b[2]],
                               mode='lines', line=dict(color='rgba(255, 0, 0, 0.5)'), showlegend=False, name='被遮蔽视线'))

fig.update_layout(
    title='问题一：烟幕干扰过程三维可视化',
    scene=dict(
        xaxis=dict(title='X轴 (m)'),
        yaxis=dict(title='Y轴 (m)'),
        zaxis=dict(title='Z轴 (高度, m)'),
        aspectmode='data'
    ),
    legend=dict(x=0, y=1),
    margin=dict(l=0, r=0, b=0, t=40)
)
fig.show()

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def draw_cylinder(ax, cx, cy, r, z0, z1, color='green'):
    th = np.linspace(0, 2*np.pi, 100)
    x = cx + r * np.cos(th)
    y = cy + r * np.sin(th)
    ax.plot(x, y, np.full_like(x, z0), color=color)
    ax.plot(x, y, np.full_like(x, z1), color=color)
    for i in range(0, 100, 25):
        ax.plot([x[i], x[i]], [y[i], y[i]], [z0, z1], color=color)

fig2 = plt.figure(figsize=(18, 8))

ax1 = fig2.add_subplot(1, 2, 1, projection='3d')
ax1.plot(traj_m1[:,0], traj_m1[:,1], traj_m1[:,2], color='green', label='导弹M1的运动轨迹')
ax1.scatter(P_M1_0[0], P_M1_0[1], P_M1_0[2], color='green', marker='*', s=50, label='M1初始位置')
ax1.plot(traj_fy1[:,0], traj_fy1[:,1], traj_fy1[:,2], color='black', label='无人机FY1的运动轨迹')
ax1.scatter(P_FY1_0[0], P_FY1_0[1], P_FY1_0[2], color='black', marker='*', s=50, label='FY1初始位置')
ax1.set_title('问题一运动轨迹可视化')
ax1.set_xlabel('X轴 (m)')
ax1.set_ylabel('Y轴 (m)')
ax1.set_zlabel('Z轴 (m)')
ax1.legend()
ax1.view_init(elev=15, azim=120)

ax2 = fig2.add_subplot(1, 2, 2, projection='3d')
if len(traj_grenade) > 0:
    ax2.plot(traj_grenade[:,0], traj_grenade[:,1], traj_grenade[:,2], color='blue', linestyle='--', label='烟幕弹的轨迹')
ax2.plot(traj_m1[:,0], traj_m1[:,1], traj_m1[:,2], color='green', label='导弹M1的运动轨迹')
if len(traj_cloud) > 0:
    ax2.plot(traj_cloud[:,0], traj_cloud[:,1], traj_cloud[:,2], color='red', linestyle=':', label='烟幕中心的轨迹')
ax2.scatter(P_det[0], P_det[1], P_det[2], c='black', marker='D', s=100, label='起爆点')

draw_cylinder(ax2, P_CYL[0], P_CYL[1], R_CYL, 0, H_CYL)
ax2.text(P_CYL[0], P_CYL[1], H_CYL + 5, "真目标", color='green')

# 起爆时刻的烟幕球面示意
u, v = np.mgrid[0:2*np.pi:40j, 0:np.pi:20j]
xs = P_det[0] + R_SMOKE * np.cos(u) * np.sin(v)
ys = P_det[1] + R_SMOKE * np.sin(u) * np.cos(v)
zs = P_det[2] + R_SMOKE * np.cos(v)
ax2.plot_surface(xs, ys, zs, color='grey', alpha=0.3)

ax2.set_xlim(P_det[0] - 2000, P_det[0] + 2000)
ax2.set_ylim(-500, 500)
ax2.set_zlim(1500, 2000)
ax2.set_title('烟雾弹起爆过程图')
ax2.set_xlabel('X轴 (m)')
ax2.set_ylabel('Y轴 (m)')
ax2.set_zlabel('Z轴 (高度, m)')
ax2.legend(loc='upper left')

plt.tight_layout()
plt.show()

# 时间轴
t_sim_start = t0
t_sim_end = t1

fig3, ax3 = plt.subplots(figsize=(12, 3))
ax3.set_ylim(0, 2)
ax3.set_xlim(t_sim_start - 1, t_sim_end + 1)

for idx, (start, end) in enumerate(effective_intervals):
    ax3.barh(y=1, width=end-start, left=start, height=2.0, color='green',
             label=f'有效遮蔽: {end-start:.2f}s' if idx == 0 else None)
    ax3.text(start + (end-start)/2, 1.3, f'{end-start:.2f}s', ha='center', va='center', color='black')

ax3.axvspan(t_sim_start, t_sim_end, color='grey', alpha=0.2,
            label=f'烟幕总有效窗口: {T_SMOKE_EFF:.2f}s')
ax3.set_yticks([])
ax3.set_xlabel('任务时间 (s)')
ax3.set_title('M1有效遮蔽时间轴')
ax3.legend()
plt.grid(axis='x')
plt.show()
print(start)
print(end)