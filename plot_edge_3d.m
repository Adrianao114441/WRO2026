%% plot_edge_3d.m
% 3D graph of the inner edge: temperature (height + colour) over
%   - distance along the edge (ALL measured points, a continuous curve), and
%   - time.
% Each second is one curve along the whole edge; together they form a surface.
% From edge_profiles.csv (+ edge_log.csv for the length) made by edge_logger.py.
% Other versions: plot_edge_log.m (edge mean), plot_edge_points.m (a few points).
%
% How to use (MATLAB Online):
%   1. Upload edge_profiles.csv and edge_log.csv next to this file.
%   2. Press Run (F5).  Drag in the figure to rotate the 3D view.
%   3. Saved as edge_3d.png.

clear; clc; close all;

%% ===================== SETTINGS (change these) =====================
profFile  = 'edge_profiles.csv';
logFile   = 'edge_log.csv';      % for the edge length (axis in px or mm)

style     = 'surface';  % 'surface' = smooth surface
                        % 'lines'   = one curve along the edge every lineStepS seconds
                        % 'both'    = surface with the curves drawn on it
lineStepS = 10;         % seconds between curves for 'lines' / 'both'
showMean  = true;       % also draw the edge mean over time (black line on the surface)

minData   = 0.5;        % keep edge positions that have data in this share of seconds
smoothPts = 3;          % smoothing along the edge [profile points] (0 = none)
smoothS   = 3;          % smoothing over time [s] (0 = none)
tStart    = 0;          % from this time [s]
tEnd      = inf;        % ... to this time [s]; inf = to the end
gapFactor = 1.5;        % time jump > this x the normal step = gap (left empty)
cmap      = 'turbo';    % colour map: 'turbo', 'hot', 'parula', 'jet'
viewAngle = [-40 30];   % [azimuth elevation] of the 3D view
savePNG   = true;
pngFile   = 'edge_3d.png';
pngDPI    = 200;

%% ===================== LOAD =====================
P = readmatrix(profFile, 'NumHeaderLines', 1);
P = P(P(:,1) >= tStart & P(:,1) <= tEnd, :);
if isempty(P), error('No rows in %s for that time range.', profFile); end
t    = P(:, 1);
prof = P(:, 2:end);                     % column k = position (k-1)/(N-1) along the edge
N    = size(prof, 2);
frac = (0:N-1) / (N - 1);

% distance axis
unit = '% of edge';  dist = 100 * frac;
if isfile(logFile)
    T = readtable(logFile);
    Lpx  = median(T.edge_length_px, 'omitnan');
    mmpp = median(T.mm_per_px, 'omitnan');
    if isfinite(mmpp),    dist = frac * Lpx * mmpp; unit = 'mm';
    elseif isfinite(Lpx), dist = frac * Lpx;        unit = 'px';
    end
end

% only the measured part of the edge (corner zone and image border are empty)
keep = mean(~isnan(prof), 1) >= minData;
if ~any(keep), error('No part of the edge has enough data (try a lower minData).'); end
k1 = find(keep, 1);  k2 = find(keep, 1, 'last');
prof = prof(:, k1:k2);  dist = dist(k1:k2);

% smoothing
if smoothPts > 0, prof = movmean(prof, 2 * smoothPts + 1, 2, 'omitnan'); end
if smoothS > 0 && numel(t) > 2
    prof = movmean(prof, smoothS, 1, 'omitnan', 'SamplePoints', t);
end

% regular time grid: seconds without an edge stay empty (NaN = hole in the surface)
if numel(t) > 1, dtStep = median(diff(t)); else, dtStep = 1; end
% (grid size comes from the row numbers themselves, so timing jitter of a few
%  ms - e.g. a recording from 0.001 s to 299.000 s - can't add an extra row)
row   = round((t - t(1)) / dtStep) + 1;
tGrid = t(1) + (0:max(row) - 1).' * dtStep;
Z = nan(numel(tGrid), size(prof, 2));
Z(row, :) = prof;
[D, TT] = meshgrid(dist, tGrid);

%% ===================== 3D GRAPH =====================
fig = figure('Name', 'Inner edge - 3D', 'Position', [100 100 1100 650]);
try, theme(fig, 'light'); catch, end
hold on; grid on; box on;

if any(strcmp(style, {'surface', 'both'}))
    surf(D, TT, Z, Z, 'EdgeColor', 'none', 'FaceColor', 'interp', 'FaceAlpha', 0.95);
end
if any(strcmp(style, {'lines', 'both'}))
    rows = 1:max(1, round(lineStepS / dtStep)):numel(tGrid);
    lw = 1.2 + strcmp(style, 'lines');
    for r = rows
        if all(isnan(Z(r, :))), continue; end
        if strcmp(style, 'both')
            plot3(dist, TT(r, :), Z(r, :) + 0.02, 'k-', 'LineWidth', 0.8);
        else
            % colour each curve by time
            c = interp1([tGrid(1) max(tGrid(end), tGrid(1) + 1)], [0 1], tGrid(r));
            cm = feval(cmap, 256);
            plot3(dist, TT(r, :), Z(r, :), '-', 'Color', cm(1 + round(c * 255), :), 'LineWidth', lw);
        end
    end
end
if showMean
    zMean = mean(Z, 2, 'omitnan');
    hMean = plot3(repmat(dist(end), numel(tGrid), 1), tGrid, zMean, 'k-', 'LineWidth', 2.5);
end

colormap(fig, cmap);
cb = colorbar; cb.Label.String = 'Temperature (\circC)';
xlabel(['Distance along the edge from the inner corner (' unit ')']);
ylabel('Time (s)');
zlabel('Temperature (\circC)');
title('Inner edge temperature: along the edge x time');
if showMean
    legend(hMean, 'Edge mean (drawn at the far end)', 'Location', 'northeast');
end
view(viewAngle);
rotate3d(fig, 'on');                    % drag with the mouse to turn the graph

if savePNG, exportgraphics(fig, pngFile, 'Resolution', pngDPI); end

%% ===================== SUMMARY =====================
fprintf('%s: %d rows, %.0f - %.0f s, edge %.0f - %.0f %s used\n', ...
    profFile, numel(t), t(1), t(end), dist(1), dist(end), unit);
fprintf('Temperature on the edge: %.2f .. %.2f C\n', min(Z(:)), max(Z(:)));
[mx, im] = max(Z(:));  [ri, ci] = ind2sub(size(Z), im);
fprintf('Hottest: %.2f C at %.0f %s from the corner, t = %.0f s\n', mx, dist(ci), unit, tGrid(ri));
