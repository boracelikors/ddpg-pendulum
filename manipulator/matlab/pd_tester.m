





    %arrays
    time_list=zeros(no_of_iterations,1);
    q1_list=zeros(no_of_iterations,1);
    q2_list=zeros(no_of_iterations,1);
    x_list=zeros(no_of_iterations,1);
    y_list=zeros(no_of_iterations,1);
    Fx_list=zeros(no_of_iterations,1);
    Fy_list=zeros(no_of_iterations,1);
    x_list=zeros(no_of_iterations,1);
    y_list=zeros(no_of_iterations,1);

   


%simulation loop
for simu_cycle = 1:1:no_of_iterations
    time = (simu_cycle-1) * step_time;
    
simu_cycle

    D = d_computation_fnc(q);
    inv_D = inv(D);
    C = c_computation_fnc(q,q_dot);
    g = g_computation_fnc(q);
    J = j_computation_fnc(q);


    p_tool=forward_kinematics_fnc(q);
    v_tool=J*q_dot;
    F_E=external_force_computation_fnc(p_tool,v_tool); % 13 jul 2025
    
   
    

    error = q_ref - q;
    error_dot = ((q_ref - q_ref_old) / step_time)-q_dot;
    tau = Kp*error + Kd*error_dot; % 13 jul 2025

    q_dotdot = inv_D * (tau - C*q_dot- B*q_dot - g - J'*F_E );
    q_dot = q_dot + step_time*q_dotdot;
    q = q + step_time*q_dot;

    time_list(simu_cycle) = time;
    q1_list(simu_cycle) = q(1);
    q2_list(simu_cycle) = q(2);
    x_list(simu_cycle) = p_tool(1);
    y_list(simu_cycle) = p_tool(2);
    Fx_list(simu_cycle) = F_E(1);
    Fy_list(simu_cycle) = F_E(2);
    x_list(simu_cycle) = p_tool(1);
    y_list(simu_cycle) = p_tool(2);



    q_ref_old = q_ref;

end % end of simulation for















