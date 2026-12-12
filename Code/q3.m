clc; clear; close all;

%% 1.常量
g_grav = 9.8;                                % 重力加速度 (m/s^2)

% 导弹 M1
P_M1_init   = [18000.0, -600.0, 1900.0];        % 初始位置 (m)
V_M1_speed  = 300.0;                         % 速标量 (m/s)

% 无人机 FY1
P_FY1_init  = [13000.0, -2000.0, 1300.0];        % 初始位置 (m)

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

%% 2. 优化方法（PSO + 盆地跳跃）

bounds = [ 70.0, 140.0;     % v_FY1
           0.0, 360.0;      % theta (deg)
           0.1, 30.0;       % t_drop1
           0.1, 20.0;       % dt_delay1
           1.0, 15.0;       % dt_drop2
           0.1, 20.0;       % dt_delay2
           1.0, 15.0;       % dt_drop3
           0.1, 20.0 ];     % dt_delay3

% 盆地跳跃超参数
N_HOPS            = 10;
N_PARTICLES_LOCAL = 80;
MAX_ITER_LOCAL    = 40;

% 结果记录
overall_best_params     = [];
overall_best_real_score = -inf;

% 初始点（随机在边界内）
rng('shuffle');
lowerB = bounds(:,1).'; upperB = bounds(:,2).';
rangeB = upperB - lowerB;
current_params = lowerB + rand(1, numel(lowerB)) .* rangeB;

fprintf('--- 问题三：开始执行【协同引导的盆地跳跃PSO】，共进行 %d 次跳跃 ---\n', N_HOPS);
total_tic = tic;

for hop = 1 : N_HOPS
    fprintf('\n--- 第 %d/%d 次盆地跳跃 ---\n', hop, N_HOPS);
    fprintf('正在进行协同引导的局部搜索...\n');

    % 局部搜索（动态惯性权重 PSO；20%% 粒子用 current_params 作为种子）
    [best_params_local, best_shaped_score_local] = local_search_pso(@(x) fitness_synergy_q3(x, ctx), ...
        bounds, N_PARTICLES_LOCAL, MAX_ITER_LOCAL, current_params);

    % 计算不带协同奖励的"真实总时长"
    real_score_local = fitness_real_q3(best_params_local, ctx);
    fprintf('本次局部搜索找到的最优策略：真实时长 %.4f s (引导评分 %.4f)\n', ...
        real_score_local, best_shaped_score_local);

    % 更新全局最优
    if real_score_local > overall_best_real_score
        overall_best_real_score = real_score_local;
        overall_best_params     = best_params_local;
        fprintf('*** 新的全局最优解被发现！当前最优真实时长: %.4f s ***\n', overall_best_real_score);
    end

    % 以全局最优为中心做扰动，跳往新盆地
    fprintf('正在进行扰动，跳往新的盆地...\n');
    if isempty(overall_best_params)
        base = current_params;
    else
        base = overall_best_params;
    end
    perturb_strength = 0.40;                            % 扰动强度
    noise = (2*rand(size(base)) - 1) .* rangeB * perturb_strength;
    current_params = min(max(base + noise, lowerB), upperB);
end

total_elapsed = toc(total_tic);
fprintf('\n\n盆地跳跃优化全部完成，总耗时: %.2f 秒\n', total_elapsed);

%% 3. 输出最优结果，生成 Excel 
fprintf('\n--- 问题三：最终优化结果 ---\n');
fprintf('在 %d 次跳跃中，找到的全局最大总有效遮蔽时长为: %.4f s\n', N_HOPS, overall_best_real_score);

% 解包最优参数
v_FY1_opt        = overall_best_params(1);
theta_deg_opt    = overall_best_params(2);
t_drop1_opt      = overall_best_params(3);
dt_delay1_opt    = overall_best_params(4);
dt_drop2_opt     = overall_best_params(5);
dt_delay2_opt    = overall_best_params(6);
dt_drop3_opt     = overall_best_params(7);
dt_delay3_opt    = overall_best_params(8);

% 速度向量（水平面）
theta_rad_opt  = theta_deg_opt * pi / 180.0;
v_FY1_vec_opt  = [ v_FY1_opt * cos(theta_rad_opt), ...
                   v_FY1_opt * sin(theta_rad_opt), 0 ];

% 三次投放的绝对时刻
abs_t_drops_opt = [ t_drop1_opt, ...
                    t_drop1_opt + dt_drop2_opt, ...
                    t_drop1_opt + dt_drop2_opt + dt_drop3_opt ];
dt_delays_opt   = [ dt_delay1_opt, dt_delay2_opt, dt_delay3_opt ];

% 各弹独立有效时长（用于表格）
ind_times = zeros(1, 3);
for i = 1 : 3
    ind_times(i) = indiv_time_q3(overall_best_params, i, ctx);
end

fprintf('\n各枚弹药在最优协同策略下的独立有效时长:\n');
for i = 1 : 3
    fprintf('  - 烟幕弹 %d: %.4f s\n', i, ind_times(i));
end

% 计算三枚弹的投放点与起爆点，整理写入 Excel
rows = cell(3, 10);
for i = 1 : 3
    t_drop_i   = abs_t_drops_opt(i);
    dt_delay_i = dt_delays_opt(i);

    p_drop_i = P_FY1_init + t_drop_i * v_FY1_vec_opt;
    p_det_i  = p_drop_i ...
             + dt_delay_i * v_FY1_vec_opt ...
             + 0.5 * [0, 0, -g_grav] * (dt_delay_i^2);

    rows{i,1} = theta_deg_opt;
    rows{i,2} = v_FY1_opt;
    rows{i,3} = i;
    rows{i,4} = p_drop_i(1);
    rows{i,5} = p_drop_i(2);
    rows{i,6} = p_drop_i(3);
    rows{i,7} = p_det_i(1);
    rows{i,8} = p_det_i(2);
    rows{i,9} = p_det_i(3);
    rows{i,10} = ind_times(i);
end

headers = { ...
    '无人机运动方向', ...
    '无人机运动速度(m/s)', ...
    '烟幕干扰弹编号', ...
    '烟幕干扰弹投放点的x坐标(m)', ...
    '烟幕干扰弹投放点的y坐标(m)', ...
    '烟幕干扰弹投放点的z坐标(m)', ...
    '烟幕干扰弹起爆点的x坐标(m)', ...
    '烟幕干扰弹起爆点的y坐标(m)', ...
    '烟幕干扰弹起爆点的z坐标(m)', ...
    '有效干扰时长(s)'};

xlsfile = 'result1.xlsx';
writecell([headers; rows], xlsfile);
fprintf('\n最优策略已成功保存到 %s 文件中。\n', xlsfile);

% 控制台预览
disp('最终结果预览（数值保留 4 位小数）：');
for i = 1 : 3
    fprintf('弹%d | 投放点(%.4f, %.4f, %.4f) | 起爆点(%.4f, %.4f, %.4f) | 独立时长 %.4f s\n', ...
        i, rows{i,4}, rows{i,5}, rows{i,6}, rows{i,7}, rows{i,8}, rows{i,9}, rows{i,10});
end

%% 4. 子函数

function val = fitness_real_q3(params, ctx)
% 真实总时长（无协同奖励）
    val = fitness_synergy_q3(params, ctx, 0.0);
end

function val = fitness_synergy_q3(params, ctx, synergy_bonus)
% 协同引导适应度：真实总时长 + 协同加成 * 贡献弹数
    if nargin < 3
        synergy_bonus = 1.0;
    end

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
    t_drop1          = params(3);
    dt_delay1        = params(4);
    dt_drop2         = params(5);
    dt_delay2        = params(6);
    dt_drop3         = params(7);
    dt_delay3        = params(8);

    % 无人机水平速度向量
    theta_rad = theta_deg_dec * pi / 180.0;
    v_FY1_vec = [ v_FY1_dec * cos(theta_rad), ...
                  v_FY1_dec * sin(theta_rad), 0 ];

    % 三次投放的绝对时刻及起爆
    abs_t_drops = [ t_drop1, t_drop1 + dt_drop2, t_drop1 + dt_drop2 + dt_drop3 ];
    dt_delays   = [ dt_delay1, dt_delay2, dt_delay3 ];

    % 三枚弹的起爆信息
    info = struct('t_det', cell(1,3), 'p_det', cell(1,3));
    for i = 1 : 3
        t_drop_i   = abs_t_drops(i);
        dt_delay_i = dt_delays(i);
        p_drop_i   = P_FY1_init + t_drop_i * v_FY1_vec;
        t_det_i    = t_drop_i + dt_delay_i;
        p_det_i    = p_drop_i ...
                   + dt_delay_i * v_FY1_vec ...
                   + 0.5 * [0, 0, -g_grav] * (dt_delay_i^2);
        info(i).t_det = t_det_i;
        info(i).p_det = p_det_i;
    end

    % 仿真区间与步长
    t0 = min([info.t_det]);
    t1 = max([info.t_det] + T_smoke_eff);
    dt_eval = 0.1;

    real_total = 0.0;

    for t = t0 : dt_eval : (t1 - 1e-12)
        % 导弹位置
        pos_M1_t = P_M1_init + t * V_M1_vec;

        % 是否被任意一枚有效烟幕遮蔽
        occluded = false;
        for i = 1 : 3
            if t < info(i).t_det || t > info(i).t_det + T_smoke_eff
                continue;
            end
            cloud_c = info(i).p_det + [0, 0, -v_sink_rate] * (t - info(i).t_det);

            fully_blocked = true;
            for k = 1 : size(tgt_sample8, 1)
                p_tgt = tgt_sample8(k, :);
                if ~seg_sphere_intersect(pos_M1_t, p_tgt, cloud_c, R_smokeCloud)
                    fully_blocked = false;
                    break;
                end
            end
            if fully_blocked
                occluded = true;
                break;
            end
        end

        if occluded
            real_total = real_total + dt_eval;
        end
    end

    % 协同：统计贡献弹数，各自独立有效时长 > 0.1 s 视为贡献
    contrib = 0;
    for i = 1 : 3
        if indiv_time_q3(params, i, ctx) > 0.1
            contrib = contrib + 1;
        end
    end

    val = real_total + synergy_bonus * contrib;
end

function t_eff = indiv_time_q3(params, idx, ctx)
% 计算单枚弹药的独立有效遮蔽时长（idx = 1/2/3）
    P_M1_init    = ctx.P_M1_init;
    V_M1_vec     = ctx.V_M1_vec;
    P_FY1_init   = ctx.P_FY1_init;
    g_grav       = ctx.g_grav;
    R_smokeCloud = ctx.R_smokeCloud;
    v_sink_rate  = ctx.v_sink_rate;
    T_smoke_eff  = ctx.T_smoke_eff;
    tgt_sample8  = ctx.tgt_sample8;

    % 解包参数
    v_FY1_dec       = params(1);
    theta_deg_dec   = params(2);
    t_drop1         = params(3);
    dt_delay1       = params(4);
    dt_drop2        = params(5);
    dt_delay2       = params(6);
    dt_drop3        = params(7);
    dt_delay3       = params(8);

    % 速度向量
    theta_rad = theta_deg_dec * pi / 180.0;
    v_FY1_vec = [ v_FY1_dec * cos(theta_rad), ...
                  v_FY1_dec * sin(theta_rad), 0 ];

    % 绝对投放时刻
    abs_t_drops = [ t_drop1, t_drop1 + dt_drop2, t_drop1 + dt_drop2 + dt_drop3 ];
    dt_delays   = [ dt_delay1, dt_delay2, dt_delay3 ];

    t_drop_i   = abs_t_drops(idx);
    dt_delay_i = dt_delays(idx);

    % 投放与起爆
    p_drop_i = P_FY1_init + t_drop_i * v_FY1_vec;
    t_det_i  = t_drop_i + dt_delay_i;
    p_det_i  = p_drop_i ...
             + dt_delay_i * v_FY1_vec ...
             + 0.5 * [0, 0, -g_grav] * (dt_delay_i^2);

    % 时域累计（0.1 s 步长）
    t0 = t_det_i;
    t1 = t_det_i + T_smoke_eff;
    dt_eval = 0.1;

    t_eff = 0.0;
    for t = t0 : dt_eval : (t1 - 1e-12)
        pos_M1_t = P_M1_init + t * V_M1_vec;
        cloud_c  = p_det_i + [0, 0, -v_sink_rate] * (t - t_det_i);

        fully_blocked = true;
        for k = 1 : size(tgt_sample8, 1)
            p_tgt = tgt_sample8(k, :);
            if ~seg_sphere_intersect(pos_M1_t, p_tgt, cloud_c, R_smokeCloud)
                fully_blocked = false;
                break;
            end
        end
        if fully_blocked
            t_eff = t_eff + dt_eval;
        end
    end
end

function [gbest_pos, gbest_val] = local_search_pso(fh, bounds, n_particles, max_iter, initial_guess)
% 动态惯性 PSO（20%% 粒子以 initial_guess 为种子）
    D = size(bounds, 1);
    low = bounds(:,1).'; up = bounds(:,2).'; rg = up - low;

    % 粒子结构
    part(n_particles) = struct('pos', [], 'vel', [], 'pbest_pos', [], 'pbest_val', -inf);

    % 按 20% 份额用种子
    n_seed = round(0.20 * n_particles);
    for i = 1 : n_seed
        part(i).pos = initial_guess;
        part(i).vel = 0.1 * ((2*rand(1,D)-1) .* rg);
        part(i).pbest_pos = part(i).pos;
        part(i).pbest_val = -inf;
    end
    for i = n_seed+1 : n_particles
        part(i).pos = low + rand(1,D).*rg;
        part(i).vel = 0.1 * ((2*rand(1,D)-1) .* rg);
        part(i).pbest_pos = part(i).pos;
        part(i).pbest_val = -inf;
    end

    % 全局
    gbest_pos = []; gbest_val = -inf;

    % 动态惯性
    w_max = 0.9; w_min = 0.4;
    c1 = 1.5; c2 = 1.5;

    for it = 1 : max_iter
        w = w_max - (w_max - w_min) * (it / max_iter);

        % 评估并更新
        for i = 1 : n_particles
            fit = fh(part(i).pos);

            if fit > part(i).pbest_val
                part(i).pbest_val = fit;
                part(i).pbest_pos = part(i).pos;
            end
            if fit > gbest_val
                gbest_val = fit;
                gbest_pos = part(i).pos;
            end
        end

        % 速度位置更新 + 边界裁剪
        for i = 1 : n_particles
            r1 = rand(1,D); r2 = rand(1,D);
            cog = c1 * r1 .* (part(i).pbest_pos - part(i).pos);
            soc = c2 * r2 .* (gbest_pos - part(i).pos);
            part(i).vel = w * part(i).vel + cog + soc;
            part(i).pos = part(i).pos + part(i).vel;
            part(i).pos = min(max(part(i).pos, low), up);
        end

        % 进度提示（每 5 代）
        if mod(it,5) == 0
            fprintf('迭代次数: %d/%d, 当前最优遮蔽时长: %.4f s\n', it, max_iter, gbest_val);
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
