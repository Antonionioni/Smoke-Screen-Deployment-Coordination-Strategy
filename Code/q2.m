clc; clear; close all;

%% 1. 常量
g_grav = 9.8;                                % 重力加速度 (m/s^2)

% 导弹 M1
P_M1_init   = [20000.0, 0.0, 2000.0];        % 初始位置 (m)
V_M1_speed  = 300.0;                         % 速标量 (m/s)

% 无人机 FY1
P_FY1_init  = [17800.0, 0.0, 1800.0];        % 初始位置 (m)

% 目标（真/假）
P_fake_tgt      = [0.0, 0.0, 0.0];           % 假目标 (m)
P_tgt_ctr_bot   = [0.0, 200.0, 0.0];         % 真目标底面圆心 (m)
R_tgt           = 7.0;                       % 真目标半径 (m)
H_tgt           = 10.0;                      % 真目标高度 (m)

% 烟幕
R_smokeCloud    = 10.0;                      % 烟幕球半径 (m)
v_sink_rate     = 3.0;                       % 烟幕下沉速度 (m/s)
T_smoke_eff     = 20.0;                      % 烟幕有效时长 (s)

% 预计算：导弹飞行方向与速度向量
dir_M1   = (P_fake_tgt - P_M1_init) / norm(P_fake_tgt - P_M1_init);
V_M1_vec = V_M1_speed * dir_M1;

% 预计算：真目标 8 个采样点（底 4 + 顶 4）
tgt_sample8 = tgt_cyl_sample8(P_tgt_ctr_bot, R_tgt, H_tgt);


ctx.P_M1_init    = P_M1_init;
ctx.V_M1_vec     = V_M1_vec;
ctx.P_FY1_init   = P_FY1_init;
ctx.g_grav       = g_grav;
ctx.R_smokeCloud = R_smokeCloud;
ctx.v_sink_rate  = v_sink_rate;
ctx.T_smoke_eff  = T_smoke_eff;
ctx.tgt_sample8  = tgt_sample8;

%% 2. 粒子群优化（PSO）参数与边界

bounds = [ 70.0, 140.0;     % v_FY1 范围
           0.0, 360.0;      % theta 范围（度）
           0.1, 40.0;       % t_drop 范围，最小是0.1
           0.1, 20.0 ];     % dt_detonate 范围，最小是0.1

n_particles = 40;           % 粒子数
max_iter    = 50;           % 迭代次数
w_inertia   = 0.5;          % 惯性权重
c_cog       = 1.5;          % 个体学习因子
c_soc       = 1.5;          % 群体学习因子

% 运行 PSO
tic;
[best_params, best_score] = pso_optimize(@(x) fitness_occlusion(x, ctx), ...
                                         bounds, n_particles, max_iter, ...
                                         w_inertia, c_cog, c_soc);
elapsed_s = toc;

fprintf('\n优化完成，总耗时: %.2f 秒\n', elapsed_s);

%% 3. 输出最优结果与关键点坐标  
fprintf('\n--- 问题二：最优策略求解结果 ---\n');
fprintf('找到的最大有效遮蔽时长为: %.4f s\n', best_score);

v_FY1_dec        = best_params(1);
theta_deg_dec    = best_params(2);
t_drop_dec       = best_params(3);
dt_detonate_dec  = best_params(4);

fprintf('\n最优策略参数:\n');
fprintf('  - 无人机飞行速度: %.4f m/s\n', v_FY1_dec);
fprintf('  - 无人机运动方向: %.4f 度\n',   theta_deg_dec);
fprintf('  - 烟幕弹投放时间: %.4f s\n',    t_drop_dec);
fprintf('  - 起爆延迟      : %.4f s\n',    dt_detonate_dec);

% 根据最优参数计算投放点与起爆点
theta_rad = theta_deg_dec * pi / 180.0;
v_FY1_vec_opt = [ v_FY1_dec * cos(theta_rad), ...
                  v_FY1_dec * sin(theta_rad), ...
                  0 ];

pos_drop_opt = P_FY1_init + t_drop_dec * v_FY1_vec_opt;
t_detonate_opt = t_drop_dec + dt_detonate_dec;
pos_detonate_opt = pos_drop_opt ...
                 + dt_detonate_dec * v_FY1_vec_opt ...
                 + 0.5 * [0, 0, -g_grav] * (dt_detonate_dec^2);

fprintf('\n根据最优策略计算出的关键点坐标:\n');
fprintf('  - 投放点 (x, y, z): (%.2f, %.2f, %.2f) m\n', pos_drop_opt(1), pos_drop_opt(2), pos_drop_opt(3));
fprintf('  - 起爆点 (x, y, z): (%.2f, %.2f, %.2f) m\n', pos_detonate_opt(1), pos_detonate_opt(2), pos_detonate_opt(3));

%% 4. 子函数

function val = fitness_occlusion(params, ctx)

    P_M1_init    = ctx.P_M1_init;
    V_M1_vec     = ctx.V_M1_vec;
    P_FY1_init   = ctx.P_FY1_init;
    g_grav       = ctx.g_grav;
    R_smokeCloud = ctx.R_smokeCloud;
    v_sink_rate  = ctx.v_sink_rate;
    T_smoke_eff  = ctx.T_smoke_eff;
    tgt_sample8  = ctx.tgt_sample8;

    % 决策变量
    v_FY1_dec        = params(1);
    theta_deg_dec    = params(2);
    t_drop_dec       = params(3);
    dt_detonate_dec  = params(4);

    % 无人机水平速度向量
    theta_rad = theta_deg_dec * pi / 180.0;
    v_FY1_vec = [ v_FY1_dec * cos(theta_rad), ...
                  v_FY1_dec * sin(theta_rad), ...
                  0 ];

    % 投放与起爆时空点
    pos_drop = P_FY1_init + t_drop_dec * v_FY1_vec;
    t_detonate = t_drop_dec + dt_detonate_dec;
    pos_detonate = pos_drop ...
                 + dt_detonate_dec * v_FY1_vec ...
                 + 0.5 * [0, 0, -g_grav] * (dt_detonate_dec^2);

    % 时域积分参数
    t0 = t_detonate;
    t1 = t_detonate + T_smoke_eff;
    dt_eval = 0.1;

    eff_time = 0.0;

    % 按步长积分有效遮蔽时长
    for t = t0 : dt_eval : (t1 - 1e-12)
        % 导弹 M1 的位置
        pos_M1_t = P_M1_init + t * V_M1_vec;

        % 烟幕球心：自起爆后以固定速度下沉
        cloud_center_t = pos_detonate + [0, 0, -v_sink_rate] * (t - t_detonate);

        % 判定 8 个采样点是否全部被遮挡
        fully_blocked = true;
        for k = 1 : size(tgt_sample8, 1)
            p_tgt = tgt_sample8(k, :);
            if ~seg_sphere_intersect(pos_M1_t, p_tgt, cloud_center_t, R_smokeCloud)
                fully_blocked = false;
                break;
            end
        end

        if fully_blocked
            eff_time = eff_time + dt_eval;
        end
    end

    val = eff_time;
end

function [gbest_pos, gbest_score] = pso_optimize(fh, bounds, n_particles, max_iter, w, c1, c2)

    D = size(bounds, 1);

    lower = bounds(:, 1).';
    upper = bounds(:, 2).';
    range = upper - lower;

    % 粒子群初始化
    swarm(n_particles) = struct('pos', [], 'vel', [], 'pbest_pos', [], 'pbest_val', -inf);

    for i = 1 : n_particles
        swarm(i).pos = lower + rand(1, D) .* range;
        swarm(i).vel = 0.1 * ((rand(1, D) * 2 - 1) .* range);
        swarm(i).pbest_pos = swarm(i).pos;
        swarm(i).pbest_val = -inf;
    end

    gbest_pos   = [];
    gbest_score = -inf;

    % 主循环
    for it = 1 : max_iter
        % 评估并更新个体/全局最优
        for i = 1 : n_particles
            fit = fh(swarm(i).pos);

            if fit > swarm(i).pbest_val
                swarm(i).pbest_val = fit;
                swarm(i).pbest_pos = swarm(i).pos;
            end

            if fit > gbest_score
                gbest_score = fit;
                gbest_pos   = swarm(i).pos;
            end
        end

        % 速度与位置更新
        for i = 1 : n_particles
            r1 = rand(1, D);
            r2 = rand(1, D);

            cognitive = c1 * r1 .* (swarm(i).pbest_pos - swarm(i).pos);
            social    = c2 * r2 .* (gbest_pos - swarm(i).pos);

            swarm(i).vel = w * swarm(i).vel + cognitive + social;
            swarm(i).pos = swarm(i).pos + swarm(i).vel;

            swarm(i).pos = min(max(swarm(i).pos, lower), upper);
        end

        % 进度输出，以5为单位
        if mod(it, 5) == 0
            fprintf('迭代次数: %d/%d, 当前最优遮蔽时长: %.4f s\n', it, max_iter, gbest_score);
        end
    end
end

function P = tgt_cyl_sample8(cbot, r, h)
% 生成圆柱体 8 个代表点：底 4 + 顶 4
    cx = cbot(1);  cy = cbot(2);  cz = cbot(3);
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
    d  = p1 - p0;                 % 线段方向
    L2 = sum(d.^2);               % |d|^2

    if L2 == 0
        hit = (norm(c - p0) <= r);  % 退化为点
        return
    end

    % 球心到线段的投影比例（落在 [0,1] 则垂足在线段内）
    tau = sum((c - p0) .* d) / L2;

    if     tau < 0
        q = p0;
    elseif tau > 1
        q = p1;
    else
        q = p0 + tau * d;
    end

    hit = (norm(q - c) <= r);
end
