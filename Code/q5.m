clc; clear; close all;

%% 1. 常量
g_grav = 9.8;                                % 重力加速度 (m/s^2)

% 目标（真/假）
P_fake_tgt    = [0.0, 0.0, 0.0];             % 假目标 (m)
P_tgt_ctr_bot = [0.0, 200.0, 0.0];           % 真目标底面圆心 (m)
R_tgt         = 7.0;                         % 真目标半径 (m)
H_tgt         = 10.0;                        % 真目标高度 (m)

% 烟幕
R_smokeCloud  = 10.0;                        % 烟幕球半径 (m)
v_sink_rate   = 3.0;                         % 烟幕下沉速度 (m/s)
T_smoke_eff   = 20.0;                        % 烟幕有效时长 (s)

% 无人机初始位置（FY1~FY5）
drone_ids = {'FY1','FY2','FY3','FY4','FY5'};
P_FY_mat  = [ 17800.0,     0.0, 1800.0;      % FY1
              12000.0,  1400.0, 1400.0;      % FY2
               6000.0, -3000.0,  700.0;      % FY3
              11000.0,  2000.0, 1800.0;      % FY4
              13000.0, -2000.0, 1300.0 ];    % FY5

% 导弹初始位置（M1~M3）
missile_ids = {'M1','M2','M3'};
P_M_mat     = [ 20000.0,     0.0, 2000.0;    % M1
               19000.0,   600.0, 2100.0;     % M2
               18000.0,  -600.0, 1900.0 ];   % M3
V_M_speed   = 300.0;                         % 导弹速标量 (m/s)

% 预计算：每枚导弹的速度向量（指向假目标）
V_M_vecs = zeros(size(P_M_mat));
for j = 1:size(P_M_mat,1)
    dir_j     = (P_fake_tgt - P_M_mat(j,:)) / norm(P_fake_tgt - P_M_mat(j,:));
    V_M_vecs(j,:) = V_M_speed * dir_j;
end

% 预计算：真目标 8 个采样点（底 4 + 顶 4）
tgt_sample8 = tgt_cyl_sample8(P_tgt_ctr_bot, R_tgt, H_tgt);

%% 阶段 1.1：威胁评估
fprintf('--- 阶段 1.1：威胁评估 ---\n');
TARGET_REGION_RADIUS = 5000.0; 

threat_time = zeros(1, numel(missile_ids));
for j = 1:numel(missile_ids)
    p0 = P_M_mat(j,:);
    dist_to_region = norm(p0) - TARGET_REGION_RADIUS;
    threat_time(j) = dist_to_region / V_M_speed;  
end

% 按到达时间升序排序（越短越高威胁）
[~, idx_sorted] = sort(threat_time, 'ascend');
sorted_missiles = missile_ids(idx_sorted);

fprintf('导弹威胁等级排序 (由高到低):\n');
for r = 1:numel(sorted_missiles)
    mj = sorted_missiles{r};
    j  = find(strcmp(missile_ids, mj));
    fprintf('  %d. %s (预计 %.2f s 后到达目标区域)\n', r, mj, threat_time(j));
end

%% 阶段 1.2：构建效能矩阵
fprintf('\n--- 阶段 1.2：构建效能矩阵 ---\n');
D = numel(drone_ids);
M = numel(missile_ids);
UTILITY = zeros(D, M, 3);   % 仅给 1~3 枚弹药

for i = 1:D
    for j = 1:M
        % 缺省 0
        UTILITY(i,j,1) = 0;
        UTILITY(i,j,2) = 0;
        UTILITY(i,j,3) = 0;

        if i==1 && j==1, UTILITY(i,j,3) = 6.2; end
        if i==1 && j==2, UTILITY(i,j,3) = 0.0; end
        if i==1 && j==3, UTILITY(i,j,3) = 0.0; end

        if i==2 && j==1, UTILITY(i,j,3) = 3.8; end
        if i==2 && j==2, UTILITY(i,j,3) = 3.9; end
        if i==2 && j==3, UTILITY(i,j,3) = 0.0; end

        if i==3 && j==1, UTILITY(i,j,3) = 2.9; end
        if i==3 && j==2, UTILITY(i,j,3) = 2.9; end
        if i==3 && j==3, UTILITY(i,j,3) = 2.8; end

        if i==4 && j==1, UTILITY(i,j,3) = 2.6; end
        if i==4 && j==2, UTILITY(i,j,3) = 3.4; end
        if i==4 && j==3, UTILITY(i,j,3) = 3.2; end

        if i==5 && j==1, UTILITY(i,j,3) = 0.0; end
        if i==5 && j==2, UTILITY(i,j,3) = 3.5; end
        if i==5 && j==3, UTILITY(i,j,3) = 3.5; end
    end
end

% 效能矩阵预览
disp('效能矩阵预览：');
for i = 1:D
    for j = 1:M
        fprintf('%s 对 %s -> [1枚: %.1f, 2枚: %.1f, 3枚: %.1f]\n', ...
            drone_ids{i}, missile_ids{j}, UTILITY(i,j,1), UTILITY(i,j,2), UTILITY(i,j,3));
    end
end

% 保存阶段一结果
save('stage1_results.mat', 'sorted_missiles', 'missile_ids', 'drone_ids', 'UTILITY', ...
     'P_FY_mat', 'P_M_mat', 'V_M_vecs', 'P_tgt_ctr_bot', 'R_tgt', 'H_tgt', ...
     'R_smokeCloud', 'v_sink_rate', 'T_smoke_eff', 'g_grav', 'P_fake_tgt', 'tgt_sample8');
fprintf('\n阶段一结果已保存到 stage1_results.mat。\n');

%% 阶段 2.1：加载阶段一结果
fprintf('\n--- 阶段 2.1：加载阶段一结果 ---\n');
try
    S1 = load('stage1_results.mat');
    fprintf('加载成功。导弹威胁排序：'); fprintf('%s ', S1.sorted_missiles{:}); fprintf('\n');
catch
    error('未找到 stage1_results.mat，请先运行阶段一。');
end

% 还原到局部变量
sorted_missiles = S1.sorted_missiles;
missile_ids     = S1.missile_ids;
drone_ids       = S1.drone_ids;
UTILITY         = S1.UTILITY;
P_FY_mat        = S1.P_FY_mat;
P_M_mat         = S1.P_M_mat;
V_M_vecs        = S1.V_M_vecs;
P_tgt_ctr_bot   = S1.P_tgt_ctr_bot;
R_tgt           = S1.R_tgt;
H_tgt           = S1.H_tgt;
R_smokeCloud    = S1.R_smokeCloud;
v_sink_rate     = S1.v_sink_rate;
T_smoke_eff     = S1.T_smoke_eff;
g_grav          = S1.g_grav;
P_fake_tgt      = S1.P_fake_tgt;
tgt_sample8     = S1.tgt_sample8;

%% 阶段 2.2：贪心分配算法
fprintf('\n--- 阶段 2.2：执行【修正版】贪心分配算法 ---\n');

D = numel(drone_ids);
M = numel(missile_ids);

% 每架无人机最大可用弹药数
avail_grenades = 3 * ones(1, D);

assignment = cell(1, M);
for j = 1:M
    assignment{j} = struct('d_idx', [], 'g_cnt', []);
end

% 按威胁排序分配
for ord = 1:numel(sorted_missiles)
    m_label = sorted_missiles{ord};
    m = find(strcmp(missile_ids, m_label));
    fprintf('\n正在为最高威胁目标 %s 分配资源...\n', m_label);

    while true
        best_d = 0; best_g = 0; best_val = 0;

        % 寻找当前导弹的最优 (无人机, 弹药数) 组合
        for i = 1:D
            % 若该无人机还没为此导弹分配过，且仍有余量
            already = any(assignment{m}.d_idx == i);
            if avail_grenades(i) > 0 && ~already
                for g = 1:avail_grenades(i)
                    cur = UTILITY(i, m, g);
                    if cur > best_val
                        best_val = cur;
                        best_d   = i;
                        best_g   = g;
                    end
                end
            end
        end

        if best_val > 0
            % 执行分配
            assignment{m}.d_idx(end+1) = best_d;
            assignment{m}.g_cnt(end+1) = best_g;
            avail_grenades(best_d) = avail_grenades(best_d) - best_g;

            fprintf('决策：将 %s (%d 枚) 分配给 %s (预估效用: %.2f)\n', ...
                drone_ids{best_d}, best_g, m_label, best_val);
        else
            fprintf('对 %s 的分配已达最优，转向下一个威胁目标。\n', m_label);
            break;
        end
    end
end

% 展示阶段二结果
fprintf('\n--- 阶段二完成：任务与资源分配方案 ---\n');
for j = 1:M
    if isempty(assignment{j}.d_idx)
        fprintf('对抗 %s: 未分配资源\n', missile_ids{j});
    else
        desc_parts = strings(1, numel(assignment{j}.d_idx));
        for t = 1:numel(assignment{j}.d_idx)
            di = assignment{j}.d_idx(t);
            desc_parts(t) = sprintf('%s(%d枚)', drone_ids{di}, assignment{j}.g_cnt(t));
        end
        fprintf('对抗 %s: %s\n', missile_ids{j}, strjoin(desc_parts, ', '));
    end
end

% 保存阶段二结果
save('stage2_results.mat', 'assignment', 'missile_ids', 'drone_ids', ...
     'P_FY_mat', 'P_M_mat', 'V_M_vecs', 'tgt_sample8', ...
     'P_tgt_ctr_bot', 'R_tgt', 'H_tgt', 'R_smokeCloud', 'v_sink_rate', 'T_smoke_eff', ...
     'g_grav');
fprintf('\n阶段二结果已保存到 stage2_results.mat。\n');

%% 阶段 3.0：加载分配
fprintf('\n--- 阶段 3.0：加载阶段二结果并准备环境 ---\n');
try
    S2 = load('stage2_results.mat');
    fprintf('加载阶段二分配方案成功。\n');
catch
    error('未找到 stage2_results.mat，请先完成阶段二。');
end

assignment   = S2.assignment;
missile_ids  = S2.missile_ids;
drone_ids    = S2.drone_ids;
P_FY_mat     = S2.P_FY_mat;
P_M_mat      = S2.P_M_mat;
V_M_vecs     = S2.V_M_vecs;
tgt_sample8  = S2.tgt_sample8;
g_grav       = S2.g_grav;
R_smokeCloud = S2.R_smokeCloud;
v_sink_rate  = S2.v_sink_rate;
T_smoke_eff  = S2.T_smoke_eff;

%% 阶段 3.1：定义适应度与优化器
% 子问题适应度：给定导弹 m 与其分配的无人机集合，计算总有效遮蔽时长
fitness_handle = @(x, ass_sub, m_idx) final_fitness_multi(x, ass_sub, m_idx, ...
    P_FY_mat, P_M_mat, V_M_vecs, g_grav, R_smokeCloud, v_sink_rate, T_smoke_eff, tgt_sample8);

% 盆地跳跃 PSO
%%  阶段 3.2：逐任务精细优化 
fprintf('\n--- 阶段 3.2：执行分任务精细优化 ---\n');

final_strategies = cell(1, numel(missile_ids));
tic_all = tic;

for m = 1:numel(missile_ids)
    if isempty(assignment{m}.d_idx)
        fprintf('\n跳过对 %s 的优化，因为未分配资源。\n', missile_ids{m});
        final_strategies{m} = struct('params', [], 'score', 0, 'assign', assignment{m});
        continue;
    end

    fprintf('\n--- 正在为对抗 %s 进行精细优化 ---\n', missile_ids{m});
    parts = strings(1, numel(assignment{m}.d_idx));
    for t = 1:numel(parts)
        parts(t) = sprintf('%s(%d枚)', drone_ids{assignment{m}.d_idx(t)}, assignment{m}.g_cnt(t));
    end
    fprintf('参与无人机: %s\n', strjoin(parts, ', '));

    % 构建边界
    bounds = [];
    for t = 1:numel(assignment{m}.d_idx)
        k = assignment{m}.g_cnt(t);
        bounds = [bounds; 70.0, 140.0; 0.0, 360.0];
        bounds = [bounds; 0.1, 40.0; 0.1, 20.0];
        if k > 1, bounds = [bounds; 1.0, 20.0; 0.1, 20.0]; end
        if k > 2, bounds = [bounds; 1.0, 20.0; 0.1, 20.0]; end
    end

    % 适应度函数
    fh = @(p) fitness_handle(p, assignment{m}, m);

    % 盆地跳跃 PSO
    [best_p, best_s] = basin_hopping_pso(fh, bounds, 5, 60, 30);

    final_strategies{m} = struct('params', best_p, 'score', best_s, 'assign', assignment{m});
    fprintf('对抗 %s 的最优协同策略可实现 %.4f s 的有效遮蔽。\n', missile_ids{m}, best_s);
end

elapsed_all = toc(tic_all);
fprintf('\n所有精细优化任务完成，总耗时: %.2f 秒\n', elapsed_all);

%% 阶段 3.3：结果展开与导出 Excel
Nslots = numel(drone_ids) * 3;
rows = cell(Nslots, 12);
colnames = { '无人机编号', '无人机运动方向', '无人机运动速度(m/s)', ...
             '烟幕干扰弹编号', ...
             '烟幕干扰弹投放点的x坐标(m)', '烟幕干扰弹投放点的y坐标(m)', '烟幕干扰弹投放点的z坐标(m)', ...
             '烟幕干扰弹起爆点的x坐标(m)', '烟幕干扰弹起爆点的y坐标(m)', '烟幕干扰弹起爆点的z坐标(m)', ...
             '有效干扰时长(s)', '干扰导弹编号' };

slot = 0;
for i = 1:numel(drone_ids)
    for g = 1:3
        slot = slot + 1;
        rows{slot,1}  = drone_ids{i};
        rows{slot,2}  = NaN;
        rows{slot,3}  = NaN;
        rows{slot,4}  = g;
        rows{slot,5}  = NaN; rows{slot,6}  = NaN; rows{slot,7}  = NaN;
        rows{slot,8}  = NaN; rows{slot,9}  = NaN; rows{slot,10} = NaN;
        rows{slot,11} = 0.0;
        rows{slot,12} = '';
    end
end

% 逐任务展开
fprintf('\n各任务组的总有效遮蔽时长:\n');
for m = 1:numel(missile_ids)
    fprintf('  - 对抗 %s: %.4f s\n', missile_ids{m}, final_strategies{m}.score);

    p = final_strategies{m}.params;
    asub = final_strategies{m}.assign;

    if isempty(p)
        continue;
    end

    idx = 1;
    for t = 1:numel(asub.d_idx)
        di = asub.d_idx(t);               % 无人机 index
        kg = asub.g_cnt(t);               % 枪数（弹数）

        % 解析该无人机的参数段
        v_mag     = p(idx);   theta_deg = p(idx+1); idx = idx + 2;
        t_drop1   = p(idx);   dt1      = p(idx+1);  idx = idx + 2;

        abs_t = [t_drop1];
        dts   = [dt1];
        if kg > 1, abs_t(2) = t_drop1 + p(idx); dts(2) = p(idx+1); idx = idx + 2; end
        if kg > 2, abs_t(3) = abs_t(2) + p(idx); dts(3) = p(idx+1); idx = idx + 2; end

        theta_rad = theta_deg * pi / 180.0;
        v_FY_vec  = [ v_mag * cos(theta_rad), v_mag * sin(theta_rad), 0 ];
        p_fy0     = P_FY_mat(di,:);

        for g = 1:kg
            t_drop = abs_t(g);
            dt_d   = dts(g);

            p_drop = p_fy0 + t_drop * v_FY_vec;
            t_det  = t_drop + dt_d;
            p_det  = p_drop + dt_d * v_FY_vec + 0.5 * [0,0,-g_grav] * (dt_d^2);

            % 该枚弹药的"独立有效时长"（在目标 m 上）
            t_ind = indiv_time_single_cloud(p_det, t_det, m, P_M_mat, V_M_vecs, ...
                                            g_grav, R_smokeCloud, v_sink_rate, T_smoke_eff, tgt_sample8);

            slot = (di-1)*3 + g;
            rows{slot,1}  = drone_ids{di};
            rows{slot,2}  = theta_deg;
            rows{slot,3}  = v_mag;
            rows{slot,4}  = g;
            rows{slot,5}  = p_drop(1);
            rows{slot,6}  = p_drop(2);
            rows{slot,7}  = p_drop(3);
            rows{slot,8}  = p_det(1);
            rows{slot,9}  = p_det(2);
            rows{slot,10} = p_det(3);
            rows{slot,11} = t_ind;
            rows{slot,12} = missile_ids{m};
        end
    end
end

% 导出到 Excel
xlsfile = 'result3.xlsx';
writecell([colnames; rows], xlsfile);
fprintf('\n最终策略已成功保存到 %s。\n', xlsfile);

%% 子函数

function val = final_fitness_multi(params, ass_sub, m_idx, ...
                                   P_FY_mat, P_M_mat, V_M_vecs, ...
                                   g_grav, R_smokeCloud, v_sink_rate, T_smoke_eff, tgt_sample8)
    d_idx = ass_sub.d_idx;
    g_cnt = ass_sub.g_cnt;

    grenades = struct('t_det', {}, 'p_det', {});
    ptr = 1;

    for t = 1:numel(d_idx)
        di = d_idx(t);
        kg = g_cnt(t);

        v_mag     = params(ptr);   theta_deg = params(ptr+1); ptr = ptr + 2;
        t_drop1   = params(ptr);   dt1      = params(ptr+1);  ptr = ptr + 2;

        abs_t = [t_drop1]; dts = [dt1];
        if kg > 1, abs_t(2) = t_drop1 + params(ptr); dts(2) = params(ptr+1); ptr = ptr + 2; end
        if kg > 2, abs_t(3) = abs_t(2) + params(ptr); dts(3) = params(ptr+1); ptr = ptr + 2; end

        theta_rad = theta_deg * pi / 180.0;
        v_FY_vec  = [ v_mag * cos(theta_rad), v_mag * sin(theta_rad), 0 ];
        p_fy0     = P_FY_mat(di,:);

        for g = 1:kg
            t_drop = abs_t(g); dt_d = dts(g);
            p_drop = p_fy0 + t_drop * v_FY_vec;
            t_det  = t_drop + dt_d;
            p_det  = p_drop + dt_d * v_FY_vec + 0.5 * [0,0,-g_grav] * (dt_d^2);

            grenades(end+1).t_det = t_det; 
            grenades(end).p_det   = p_det;
        end
    end

    if isempty(grenades)
        val = 0.0; return;
    end

    % 时域仿真
    p_m0 = P_M_mat(m_idx,:);  v_m = V_M_vecs(m_idx,:);
    t0   = min([grenades.t_det]);
    t1   = max([grenades.t_det]) + T_smoke_eff;

    dt_eval = 0.1;
    total_eff = 0.0;

    for t = t0 : dt_eval : (t1 - 1e-12)
        pos_M_t = p_m0 + t * v_m;

        occluded = false;
        for k = 1:numel(grenades)
            td   = grenades(k).t_det;
            if t < td || t > td + T_smoke_eff, continue; end

            cloud_c = grenades(k).p_det + [0,0,-v_sink_rate] * (t - td);

            fully_blocked = true;
            for s = 1:size(tgt_sample8,1)
                p_tgt = tgt_sample8(s,:);
                if ~seg_sphere_intersect(pos_M_t, p_tgt, cloud_c, R_smokeCloud)
                    fully_blocked = false; break;
                end
            end

            if fully_blocked
                occluded = true; break;
            end
        end

        if occluded
            total_eff = total_eff + dt_eval;
        end
    end

    val = total_eff;
end

function t_eff = indiv_time_single_cloud(p_det, t_det, m_idx, P_M_mat, V_M_vecs, ...
                                         g_grav, R_smokeCloud, v_sink_rate, T_smoke_eff, tgt_sample8)
    p_m0 = P_M_mat(m_idx,:); v_m = V_M_vecs(m_idx,:);
    t0 = t_det; t1 = t_det + T_smoke_eff;

    dt_eval = 0.1;
    t_eff = 0.0;

    for t = t0 : dt_eval : (t1 - 1e-12)
        pos_M_t = p_m0 + t * v_m;
        cloud_c = p_det + [0,0,-v_sink_rate] * (t - t_det);

        fully_blocked = true;
        for s = 1:size(tgt_sample8,1)
            p_tgt = tgt_sample8(s,:);
            if ~seg_sphere_intersect(pos_M_t, p_tgt, cloud_c, R_smokeCloud)
                fully_blocked = false; break;
            end
        end

        if fully_blocked
            t_eff = t_eff + dt_eval;
        end
    end
end

function [best_params, best_score] = basin_hopping_pso(fh, bounds, n_hops, n_particles, max_iter)
% 盆地跳跃 + 动态权重 PSO（20% 种子，线性衰减惯性）
    if nargin < 3, n_hops = 5; end
    if nargin < 4, n_particles = 60; end
    if nargin < 5, max_iter = 30; end

    D  = size(bounds,1);
    lo = bounds(:,1).'; up = bounds(:,2).'; rg = up - lo;

    % 初始点
    curr = lo + rand(1,D).*rg;
    best_params = []; best_score = -inf;

    for hop = 1:n_hops
        % --- 局部搜索 ---
        n_seed = round(0.20*n_particles);
        swarm(n_particles) = struct('pos', [], 'vel', [], 'pbest_pos', [], 'pbest_val', -inf); 

        for i = 1:n_seed
            swarm(i).pos = curr;
            swarm(i).vel = 0.1*((2*rand(1,D)-1).*rg);
            swarm(i).pbest_pos = curr; swarm(i).pbest_val = -inf;
        end
        for i = n_seed+1:n_particles
            pos0 = lo + rand(1,D).*rg;
            swarm(i).pos = pos0;
            swarm(i).vel = 0.1*((2*rand(1,D)-1).*rg);
            swarm(i).pbest_pos = pos0; swarm(i).pbest_val = -inf;
        end

        gbest_pos = []; gbest_val = -inf;
        w_max = 0.9; w_min = 0.4; c1 = 1.5; c2 = 1.5;

        for it = 1:max_iter
            w = w_max - (w_max - w_min)*(it/max_iter);
            % 评估
            for i = 1:n_particles
                fit = fh(swarm(i).pos);
                if fit > swarm(i).pbest_val
                    swarm(i).pbest_val = fit; swarm(i).pbest_pos = swarm(i).pos;
                end
                if fit > gbest_val
                    gbest_val = fit; gbest_pos = swarm(i).pos;
                end
            end
            % 更新
            for i = 1:n_particles
                r1 = rand(1,D); r2 = rand(1,D);
                cog = c1*r1.*(swarm(i).pbest_pos - swarm(i).pos);
                soc = c2*r2.*(gbest_pos - swarm(i).pos);
                swarm(i).vel = w*swarm(i).vel + cog + soc;
                swarm(i).pos = swarm(i).pos + swarm(i).vel;
                swarm(i).pos = min(max(swarm(i).pos, lo), up);
            end
            % 进度（可选显示）
            if mod(it,5)==0
                fprintf('  hop %d/%d | iter %d/%d | best=%.4f s\n', hop, n_hops, it, max_iter, gbest_val);
            end
        end

        if gbest_val > best_score
            best_score  = gbest_val;
            best_params = gbest_pos;
        end

        % --- 扰动跳跃 ---
        pert_strength = 0.40;
        noise = (2*rand(1,D)-1).*rg*pert_strength;
        curr = min(max(best_params + noise, lo), up);
    end
end

function P = tgt_cyl_sample8(cbot, r, h)
% 生成圆柱体 8 个代表点：底 4 + 顶 4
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

    % 球心到线段的投影比例（落在 [0,1] 则垂足在线段内）
    tau = sum((c - p0).*d) / L2;

    if     tau < 0
        q = p0;
    elseif tau > 1
        q = p1;
    else
        q = p0 + tau * d;
    end

    hit = (norm(q - c) <= r);
end
