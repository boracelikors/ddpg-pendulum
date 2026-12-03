function result= external_force_computation_fnc(tool_cartesian_pos, tool_cartesian_vel)

global x_wall b_wall k_wall







    p_tool_x=tool_cartesian_pos(1);
    p_tool_y=tool_cartesian_pos(2);
    v_tool_x=tool_cartesian_vel(1);

    f_tool_vector =zeros(2,1);
   

    if p_tool_x > x_wall
        f_spring = k_wall*(p_tool_x - x_wall);
    else
        f_spring = 0;
    end

    if p_tool_x > x_wall && v_tool_x > 0
        f_damper=b_wall*v_tool_x;
    else
         f_damper=0;
    end

    f_tool_vector(1) = f_spring + f_damper;
    f_tool_vector(2) = 0;


   
    
    
    result=f_tool_vector;



