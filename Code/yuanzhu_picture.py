import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 圆柱参数
R = 7.0
H = 10.0
cx, cy, cz = 0.0, 200.0, 0.0  # 底面圆心 O1=(0,200,0)

# 网格生成（侧面 + 顶/底)
theta = np.linspace(0, 2*np.pi, 240)
z = np.linspace(0, H, 120)
Theta, Z = np.meshgrid(theta, z)
X = cx + R * np.cos(Theta)
Y = cy + R * np.sin(Theta)

r = np.linspace(0, R, 160)
Theta_f, R_f = np.meshgrid(theta, r)
Xf = cx + R_f * np.cos(Theta_f)
Yf = cy + R_f * np.sin(Theta_f)
Z_bottom = np.full_like(Xf, cz)
Z_top    = np.full_like(Xf, cz + H)

# 指定 8 个点 + 底面中心
pts = np.array([
    [0.0, cy - R, cz],   [0.0, cy + R, cz],
    [-R,  cy,    cz],    [ R,  cy,    cz],
    [0.0, cy - R, cz+H], [0.0, cy + R, cz+H],
    [-R,  cy,    cz+H],  [ R,  cy,    cz+H],
])
O1 = np.array([cx, cy, cz])  # 底面中心

# 绘图
fig = plt.figure(figsize=(8, 7), dpi=150, facecolor='white')
ax = fig.add_subplot(111, projection='3d')

try:
    ax.set_proj_type('ortho')
except Exception:
    pass
ax.view_init(elev=22, azim=-120)

# 圆柱（灰色）
ax.plot_surface(X, Y, Z + cz, color='0.6', alpha=0.35, linewidth=0, antialiased=True)
ax.plot_surface(Xf, Yf, Z_bottom, color='0.7', alpha=0.35, linewidth=0)
ax.plot_surface(Xf, Yf, Z_top,    color='0.7', alpha=0.35, linewidth=0)

# 星形点 + 底面中心
ax.scatter(pts[:,0], pts[:,1], pts[:,2], s=90, marker='*', c='crimson', edgecolors='k', linewidths=0.6, depthshade=False)
ax.scatter([O1[0]],[O1[1]],[O1[2]], s=70, marker='o', c='dimgray', edgecolors='k', linewidths=0.6)
ax.text(O1[0], O1[1], O1[2], '(0,200,0)', fontsize=9, ha='left', va='bottom')
for x, y, z0 in pts:
    ax.text(x, y, z0, f'({x:.0f},{y:.0f},{z0:.0f})', fontsize=9, ha='left', va='bottom')

# 坐标范围（让圆柱较“大”
pad_xy = 1.1 * R
pad_z  = 1.1 * H
x_min, x_max = cx - (R + pad_xy), cx + (R + pad_xy)
y_min, y_max = cy - (R + pad_xy), cy + (R + pad_xy)
z_min, z_max = cz - 0.2*H, cz + H + pad_z
ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)
ax.set_zlim(z_min, z_max)

# 等比例
try:
    ax.set_box_aspect((1, 1, 1))
except Exception:
    pas
# 竖直参考线：x=0, y=200，从 z_min 到 z_max
ax.plot([0,0], [200,200], [z_min, z_max], color='k', lw=1.2, alpha=0.9)
# 底面参考十字：z=0 平面
ax.plot([x_min, x_max], [200, 200], [0, 0], color='k', lw=1.2, alpha=0.9)  # y=200
ax.plot([0, 0], [y_min, y_max], [0, 0], color='k', lw=1.2, alpha=0.9)      # x=0
ax.set_axis_off()

plt.tight_layout()
plt.show()
