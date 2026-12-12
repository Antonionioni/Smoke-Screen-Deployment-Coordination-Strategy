clc; clear; close all;

%% 精英解与随机数种子
user_id = 250907;
elite_solution_seed = [107.43, 5.69, 0.72, 0.33, 78.14, 243.61, 12.34, 7.25, 117.89, 103.86, 21.50, 5.49];
rng(user_id);
fprintf('--- 精英种子已定义，随机数种子已根据 user_id=%d 固定 ---\n', user_id);

%% 1. 常量
g_grav = 9.8;                                % 重力加速度 (m/s^2)

% 导弹 M1
P_M1_init   = [20000.0, 0.0, 2000.0];        % 初始位置 (m)
V_M1_speed  = 300.0;                         % 速标量 (m/s)

% 目标（真/假）
P_fake_tgt      = [0.0, 0.0, 0.0];           % 假目标 (m)
P_tgt_ctr_bot   = [0.0, 200.0, 0.0];         % 真目标底面圆心 (m)
R_tgt           = 7.0;                       % 真目标半径 (m)
H_tgt           = 10.0;                      % 真目标高度 (m)

% 烟幕
R_smokeCloud    = 10.0;                      % 烟幕球半径 (m)
v_sink_rate     = 3.0;                       % 烟幕下沉速度 (m/s)
T_smoke_eff     = 20.0;                      % 烟幕有效时长 (s)

% 三架无人机初始位置（FY1/FY2/FY3）
P_FY_mat = [ 17800.0,     0.0, 1800.0;      % FY1
             12000.0,  1400.0, 1400.0;      % FY2
              6000.0, -3000.0,  700.0 ];    % FY3
drone_ids = {'FY1','FY2','FY3'};

% 预计算：导弹飞行方向与速度向量
dir_M1   = (P_fake_tgt - P_M1_init) / norm(P_fake_tgt - P_M1_init);
V_M1_vec = V_M1_speed * dir_M1;

% 预计算：真目标 8 个采样点（底 4 + 顶 4）
tgt_sample8 = tgt_cyl_sample8(P_tgt_ctr_bot, R_tgt, H_tgt);

% 场景上下文（函数间传递）
ctx.P_M1_init    = P_M1_init;
ctx.V_M1_vec     = V_M1_vec;
ctx.g_grav       = g_grav;
ctx.R_smokeCloud = R_smokeCloud;
ctx.v_sink_rate  = v_sink_rate;
ctx.T_smoke_eff  = T_smoke_eff;
ctx.tgt_sample8  = tgt_sample8;
ctx.P_FY_mat     = P_FY_mat;
ctx.drone_ids    = drone_ids;

%% 2. 自适应边界构建（围绕精英解收缩） 
single_bounds = [ 70.0, 140.0;
                   0.0, 360.0;
                   0.1,  40.0;
                   0.1,  20.0 ];
orig_bounds = repmat(single_bounds, 3, 1);  

bound_range = orig_bounds(:,2) - orig_bounds(:,1);
shrink_factor = 0.30;

adapt_bounds = zeros(size(orig_bounds));
for i = 1:numel(elite_solution_seed)
    center     = elite_solution_seed(i);
    half_range = bound_range(i) * shrink_factor;
    bmin = max(orig_bounds(i,1), center - half_range);
    bmax = min(orig_bounds(i,2), center + half_range);
    adapt_bounds(i,:) = [bmin, bmax];
end
bounds = adapt_bounds;
fprintf('--- 已构建自适应搜索边界 ---\n');

% 将精英解裁剪到自适应边界内
elite_solution_seed = min(max(elite_solution_seed, bounds(:,1).'), bounds(:,2).');

% 评估精英种子初始得分
init_score = fitness_q4_multi(elite_solution_seed, ctx);
fprintf('精英种子的初始评分为: %.4f s\n', init_score);

%% 3. 精英引导的激进 PSO 优化
fprintf('\n--- 开始执行【自适应边界 + 激进探索 PSO】 ---\n');
tic_opt = tic;
[best_params, best_total_time] = pso_aggressive_refine(@(x)fitness_q4_multi(x,ctx), bounds, elite_solution_seed, ...
                                                       150, 200); % n_particles=150, max_iter=200
elapsed_opt = toc(tic_opt);
fprintf('\n优化完成，总耗时: %.2f 秒\n', elapsed_opt);

%% 4. 结果汇总与导出 
fprintf('\n--- 问题四：最终优化结果 ---\n');
fprintf('找到的最大总有效遮蔽时长为: %.4f s\n', best_total_time);

% 额外计算：每架无人机的独立有效时长（细步长 0.01 s）
ind_times = zeros(1,3);
for i = 1:3
    idx4 = (i-1)*4 + (1:4);
    ind_times(i) = indiv_time_single(best_params(idx4), i, ctx);
    fprintf('  - %s: %.4f s\n', ctx.drone_ids{i}, ind_times(i));
end

% 逐机计算投放点/起爆点，组织 Excel 行
headers = { ...
    '无人机编号', ...
    '无人机运动方向', ...
    '无人机运动速度(m/s)', ...
    '烟幕干扰弹投放点的x坐标(m)', ...
    '烟幕干扰弹投放点的y坐标(m)', ...
    '烟幕干扰弹投放点的z坐标(m)', ...
    '烟幕干扰弹起爆点的x坐标(m)', ...
    '烟幕干扰弹起爆点的y坐标(m)', ...
    '烟幕干扰弹起爆点的z坐标(m)', ...
    '有效干扰时长(s)'};

rows = cell(3, numel(headers));
for i = 1:3
    idx4 = (i-1)*4 + (1:4);
    v_mag     = best_params(idx4(1));
    theta_deg = best_params(idx4(2));
    t_drop    = best_params(idx4(3));
    dt_delay  = best_params(idx4(4));

    theta_rad = theta_deg * pi / 180.0;
    v_FY_vec  = [ v_mag * cos(theta_rad), v_mag * sin(theta_rad), 0 ];

    p_fy0     = ctx.P_FY_mat(i, :);
    p_drop    = p_fy0 + t_drop   * v_FY_vec;
    p_det     = p_drop + dt_delay* v_FY_vec + 0.5 * [0,0,-g_grav] * (dt_delay^2);

    rows{i,1}  = ctx.drone_ids{i};
    rows{i,2}  = theta_deg;
    rows{i,3}  = v_mag;
    rows{i,4}  = p_drop(1);
    rows{i,5}  = p_drop(2);
    rows{i,6}  = p_drop(3);
    rows{i,7}  = p_det(1);
    rows{i,8}  = p_det(2);
    rows{i,9}  = p_det(3);
    rows{i,10} = ind_times(i);     % 各自独立有效时长
end

xlsfile = 'result2.xlsx';
writecell([headers; rows], xlsfile);
fprintf('\n最优策略已成功保存到 %s 文件中。\n', xlsfile);

% 控制台预览
disp('最终结果预览（数值保留 4 位小数）：');
for i = 1:3
    fprintf('%s | 投放点(%.4f, %.4f, %.4f) | 起爆点(%.4f, %.4f, %.4f) | 独立时长 %.4f s\n', ...
        rows{i,1}, rows{i,4}, rows{i,5}, rows{i,6}, rows{i,7}, rows{i,8}, rows{i,9}, rows{i,10});
end

%% 5. 子函数 

function val = fitness_q4_multi(params, ctx)
% 联合场景：三架无人机分别释放一枚烟幕，统计"任一烟幕遮蔽即计时"的总有效时长
% params: 1×12，每 4 维一组 [v_FY, theta_deg, t_drop, dt_delay] × 3
    P_M1_init    = ctx.P_M1_init;
    V_M1_vec     = ctx.V_M1_vec;
    g_grav       = ctx.g_grav;
    R_smokeCloud = ctx.R_smokeCloud;
    v_sink_rate  = ctx.v_sink_rate;
    T_smoke_eff  = ctx.T_smoke_eff;
    tgt_sample8  = ctx.tgt_sample8;
    P_FY_mat     = ctx.P_FY_mat;

    % 三枚烟幕的起爆信息
    info = struct('t_det', cell(1,3), 'p_det', cell(1,3));
    for i = 1:3
        idx4 = (i-1)*4 + (1:4);
        v_mag     = params(idx4(1));
        theta_deg = params(idx4(2));
        t_drop    = params(idx4(3));
        dt_delay  = params(idx4(4));

        theta_rad = theta_deg * pi / 180.0;
        v_FY_vec  = [ v_mag * cos(theta_rad), v_mag * sin(theta_rad), 0 ];

        p_fy0 = P_FY_mat(i, :);
        p_drop = p_fy0 + t_drop * v_FY_vec;
        t_det  = t_drop + dt_delay;
        p_det  = p_drop + dt_delay * v_FY_vec + 0.5 * [0,0,-g_grav] * (dt_delay^2);

        info(i).t_det = t_det;
        info(i).p_det = p_det;
    end

    % 仿真区间与步长
    t0 = min([info.t_det]);
    t1 = max([info.t_det] + T_smoke_eff);
    dt_eval = 0.1;

    total_eff = 0.0;

    for t = t0 : dt_eval : (t1 - 1e-12)
        pos_M1_t = P_M1_init + t * V_M1_vec;

        occluded = false;
        for i = 1:3
            if t < info(i).t_det || t > info(i).t_det + T_smoke_eff
                continue;
            end
            cloud_c = info(i).p_det + [0,0,-v_sink_rate] * (t - info(i).t_det);

            fully_blocked = true;
            for k = 1:size(tgt_sample8,1)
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
            total_eff = total_eff + dt_eval;
        end
    end

    val = total_eff;
end

function t_eff = indiv_time_single(params4, idx_drone, ctx)
    P_M1_init    = ctx.P_M1_init;
    V_M1_vec     = ctx.V_M1_vec;
    g_grav       = ctx.g_grav;
    R_smokeCloud = ctx.R_smokeCloud;
    v_sink_rate  = ctx.v_sink_rate;
    T_smoke_eff  = ctx.T_smoke_eff;
    tgt_sample8  = ctx.tgt_sample8;
    P_FY_mat     = ctx.P_FY_mat;

    v_mag     = params4(1);
    theta_deg = params4(2);
    t_drop    = params4(3);
    dt_delay  = params4(4);

    theta_rad = theta_deg * pi / 180.0;
    v_FY_vec  = [ v_mag * cos(theta_rad), v_mag * sin(theta_rad), 0 ];
    p_fy0     = P_FY_mat(idx_drone, :);

    p_drop = p_fy0 + t_drop * v_FY_vec;
    t_det  = t_drop + dt_delay;
    p_det  = p_drop + dt_delay * v_FY_vec + 0.5 * [0,0,-g_grav] * (dt_delay^2);

    t0 = t_det;
    t1 = t_det + T_smoke_eff;
    dt_eval = 0.01;

    t_eff = 0.0;
    for t = t0 : dt_eval : (t1 - 1e-12)
        pos_M1_t = P_M1_init + t * V_M1_vec;
        cloud_c  = p_det + [0,0,-v_sink_rate] * (t - t_det);

        fully_blocked = true;
        for k = 1:size(tgt_sample8,1)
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

function [gbest_pos, gbest_val] = pso_aggressive_refine(fh, bounds, seed_vec, n_particles, max_iter)
    if nargin < 4, n_particles = 250; end
    if nargin < 5, max_iter    = 200; end

    D   = size(bounds,1);
    low = bounds(:,1).'; 
    up  = bounds(:,2).';
    rg  = up - low;

    % 初始化群体
    n_seed = round(0.50 * n_particles);
    swarm(n_particles) = struct('pos', [], 'vel', [], 'pbest_pos', [], 'pbest_val', -inf);

    for i = 1:n_seed
        noise = 0.05 * rg .* randn(1, D);
        pos0  = min(max(seed_vec + noise, low), up);
        swarm(i).pos = pos0;
        swarm(i).vel = 0.1 * ((2*rand(1,D) - 1) .* rg);
        swarm(i).pbest_pos = pos0;
        swarm(i).pbest_val = -inf;
    end

    % 随机粒子
    for i = n_seed+1 : n_particles
        pos0 = low + rand(1,D) .* rg;
        swarm(i).pos = pos0;
        swarm(i).vel = 0.1 * ((2*rand(1,D) - 1) .* rg);
        swarm(i).pbest_pos = pos0;
        swarm(i).pbest_val = -inf;
    end

    % 全局最优
    gbest_pos = seed_vec;
    gbest_val = -inf;

    % PSO 系数
    c1 = 2.5; 
    c2 = 0.8;
    w0 = 0.95; 
    w1 = 0.35;

    % 迭代
    for it = 1:max_iter
        w = w0 - (w0 - w1) * (it / max_iter);

        % 评估与更新 pbest / gbest
        for i = 1:n_particles
            fit = fh(swarm(i).pos);
            if fit > swarm(i).pbest_val
                swarm(i).pbest_val = fit;
                swarm(i).pbest_pos = swarm(i).pos;
            end
            if fit > gbest_val
                gbest_val = fit;
                gbest_pos = swarm(i).pos;
            end
        end

        % 速度/位置更新 + 边界裁剪
        for i = 1:n_particles
            r1 = rand(1, D);
            r2 = rand(1, D);
            cog = c1 * r1 .* (swarm(i).pbest_pos - swarm(i).pos);
            soc = c2 * r2 .* (gbest_pos - swarm(i).pos);
            swarm(i).vel = w * swarm(i).vel + cog + soc;
            swarm(i).pos = swarm(i).pos + swarm(i).vel;
            swarm(i).pos = min(max(swarm(i).pos, low), up);
        end

        % 进度条（每 10 代打印一次）
        if mod(it,10) == 0 || it == 1
            fprintf('精英引导的深度优化 %3d/%3d | 当前最优: %.4f s\n', it, max_iter, gbest_val);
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
        hit = (norm(c - p0) <= r);% 退化为点
        return
    end
    % 球心到线段的投影比例（落在 [0,1] 则垂足在线段内）
    tau = sum((c - p0) .* d) / L2;
    if     tau < 0, q = p0;
    elseif tau > 1, q = p1;
    else,           q = p0 + tau * d;
    end
    hit = (norm(q - c) <= r);
end
