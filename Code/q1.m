clc;clear;close all;
%% 1. 常量
g_grav = 9.8;                     % 重力加速度 (m/s^2)

% 导弹 M1
P_M1_init   = [20000.0, 0.0, 2000.0];  % 初始位置 (m)
V_M1_speed  = 300.0;                    % 速标量 (m/s)

% 无人机 FY1
P_FY1_init  = [17800.0, 0.0, 1800.0];  % 初始位置 (m)
V_FY1_speed = 120.0;                    % 速标量 (m/s)

% 目标（真/假）
P_fake_tgt      = [0.0, 0.0, 0.0];          % 假目标 (m)
P_tgt_ctr_bot   = [0.0, 200.0, 0.0];        % 真目标底面圆心 (m)
R_tgt           = 7.0;                      % 真目标半径 (m)
H_tgt           = 10.0;                     % 真目标高度 (m)

% 烟幕
R_smokeCloud    = 10.0;                     % 烟幕球半径 (m)
v_sink_rate     = 3.0;                      % 烟幕下沉速度 (m/s)
T_smoke_eff     = 20.0;                     % 烟幕有效时长 (s)

% 任务时序
t_drop_lag   = 1.5;    % 开始到投放延迟 (s)
dt_detonate  = 3.6;    % 投放到起爆延迟 (s)

%% 2. 速度向量（方向由起点指向目标/投影）
% 导弹朝向假目标
dir_M1 = (P_fake_tgt - P_M1_init) / norm(P_fake_tgt - P_M1_init);
V_M1_vec = V_M1_speed * dir_M1;

% FY1 朝向与自身同高的假目标投影
proj_fake_on_FY1 = [P_fake_tgt(1), P_fake_tgt(2), P_FY1_init(3)];
dir_FY1 = (proj_fake_on_FY1 - P_FY1_init) / norm(proj_fake_on_FY1 - P_FY1_init);
V_FY1_vec = V_FY1_speed * dir_FY1;

%% 3. 投放/起爆时间与位置
t_drop     = t_drop_lag;
pos_drop   = P_FY1_init + t_drop * V_FY1_vec;   % 投放位置（忽略风/扰动）

t_detonate = t_drop + dt_detonate;
% 起爆位置：沿 FY1 前进 + 重力竖直位移
pos_detonate = pos_drop ...
             + dt_detonate * V_FY1_vec ...
             + 0.5 * [0, 0, -g_grav] * (dt_detonate^2);

%% 4. 真目标离散采样点（底 4 + 顶 4）
tgt_sample8 = tgt_cyl_sample8(P_tgt_ctr_bot, R_tgt, H_tgt);

%% 5. 时域积分（固定步长）
t_sim_beg = t_detonate;
t_sim_end = t_detonate + T_smoke_eff;
dt_step   = 0.001;

t_eff_total = 0.0;  % 累计有效遮蔽时长

for t = t_sim_beg:dt_step:t_sim_end
    % 导弹位置（匀速直线）
    pos_M1_t    = P_M1_init + t * V_M1_vec;

    % 烟幕球心（自起爆后以恒定速度下沉）
    pos_cloud_t = pos_detonate + [0, 0, -v_sink_rate] * (t - t_detonate);

    % 所有采样点均被遮挡则计入
    fully_occ = true;
    for k = 1:size(tgt_sample8, 1)
        p_tgt = tgt_sample8(k, :);
        if ~seg_sphere_intersect(pos_M1_t, p_tgt, pos_cloud_t, R_smokeCloud)
            fully_occ = false;
            break;
        end
    end

    if fully_occ
        t_eff_total = t_eff_total + dt_step;
    end
end

%% 6. 输出
fprintf('烟幕对 M1 的有效遮蔽时长：%.4f s\n', t_eff_total);

%% 7. 子函数
function P = tgt_cyl_sample8(cbot, r, h)
% 生成圆柱体 8 个代表点：底面 4 + 顶面 4
    cx = cbot(1); cy = cbot(2); cz = cbot(3);
    P = [ cx + r, cy,     cz;
          cx - r, cy,     cz;
          cx,     cy + r, cz;
          cx,     cy - r, cz;
          cx + r, cy,     cz + h;
          cx - r, cy,     cz + h;
          cx,     cy + r, cz + h;
          cx,     cy - r, cz + h ];
end

function hit = seg_sphere_intersect(p0, p1, c, r)
% 判断线段 p0->p1 是否与以 c 为球心、r 为半径的球体相交
    d  = p1 - p0;                % 线段方向
    L2 = sum(d.^2);              % |d|^2

    if L2 == 0
        hit = (norm(c - p0) <= r);  % 退化为点
        return
    end

    % 球心到线段的投影比例（落在[0,1]说明垂足在段上）
    tau = sum((c - p0).*d) / L2;

    if tau < 0
        q = p0;
    elseif tau > 1
        q = p1;
    else
        q = p0 + tau * d;
    end

    hit = (norm(q - c) <= r);
end