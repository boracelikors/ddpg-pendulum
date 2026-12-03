% Runs the original parat.m unchanged and saves its trajectory to CSV,
% so the Python port (manipulator/pd_tester.py) can be checked against it.
% Usage (from this folder): matlab -batch export_reference
set(0, 'DefaultFigureVisible', 'off');
evalc('parat');   % parat prints simu_cycle every step; evalc swallows that
ref = [time_list q1_list q2_list x_list y_list Fx_list Fy_list];
fid = fopen('parat_reference.csv', 'w');
fprintf(fid, 'time,q1,q2,x,y,Fx,Fy\n');
fclose(fid);
writematrix(ref, 'parat_reference.csv', 'WriteMode', 'append');
fprintf('saved %d rows, final q = [%.6f %.6f]\n', size(ref, 1), q(1), q(2));
